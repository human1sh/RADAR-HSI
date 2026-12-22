"""Compact (< 5 KB), calibrated, time-decayed target tasking packet schema & helpers.

Designed for narrow-band satcom handoff from wide-area Space SAR / AIS anomaly
fusion to generic Air Scout (MPA) and Sea Surface (OPV / fast interceptor) assets.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any

MAX_PACKET_BYTES = 5120
KTS_TO_KMH = 1.852
VALID_PROVENANCES = ("REAL_GFW_AIS", "REAL_XVIEW3_SAR", "SIM_SCENARIO")
VALID_PRIORITIES = ("P1_INTERDICT", "P2_SCOUT", "P3_MONITOR")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def compute_drift_ellipse(
    lat: float,
    lon: float,
    dt_hours: float,
    max_speed_kts: float = 14.0,
    heading_deg: float | None = None,
    heading_sigma_deg: float = 30.0,
) -> dict[str, Any]:
    """Compute time-decayed kinematic drift uncertainty ellipse for a dark contact.

    - If ``heading_deg`` is ``None``: isotropic circle of radius ``dt_hours * max_speed_kts * 1.852`` km.
    - If ``heading_deg`` is known: elongated ellipse along heading where semi-major reflects
      speed uncertainty and semi-minor reflects lateral turn/drift uncertainty.
    """
    dt_h = max(0.0, float(dt_hours))
    spd = max(0.5, float(max_speed_kts))
    r_max_km = dt_h * spd * KTS_TO_KMH

    if dt_h == 0.0:
        return {
            "center_lat": round(float(lat), 5),
            "center_lon": round(float(lon), 5),
            "dt_hours": 0.0,
            "assumed_max_speed_kts": round(spd, 1),
            "semi_major_km": 0.0,
            "semi_minor_km": 0.0,
            "heading_deg": None if heading_deg is None else round(float(heading_deg) % 360.0, 1),
            "search_area_km2": 0.0,
            "note": "Zero elapsed time; uncertainty collapses to sensor localization error.",
        }

    if heading_deg is None:
        area = math.pi * r_max_km * r_max_km
        return {
            "center_lat": round(float(lat), 5),
            "center_lon": round(float(lon), 5),
            "dt_hours": round(dt_h, 2),
            "assumed_max_speed_kts": round(spd, 1),
            "semi_major_km": round(r_max_km, 2),
            "semi_minor_km": round(r_max_km, 2),
            "heading_deg": None,
            "search_area_km2": round(area, 1),
            "note": "Isotropic bound when heading unknown; narrows along heading if AIS track prior exists.",
        }

    hdg = float(heading_deg) % 360.0
    sigma_rad = math.radians(max(5.0, min(85.0, float(heading_sigma_deg))))
    # Advance center modestly along expected cruise (55% of max speed) while keeping uncertainty bound
    expected_travel_km = 0.55 * r_max_km
    hdg_rad = math.radians(hdg)
    dlat = (expected_travel_km * math.cos(hdg_rad)) / 110.574
    dlon = (expected_travel_km * math.sin(hdg_rad)) / max(1e-3, 111.32 * math.cos(math.radians(lat)))

    semi_major = r_max_km
    semi_minor = max(1.0, r_max_km * math.sin(sigma_rad))
    area = math.pi * semi_major * semi_minor
    return {
        "center_lat": round(float(lat) + dlat, 5),
        "center_lon": round(float(lon) + dlon, 5),
        "dt_hours": round(dt_h, 2),
        "assumed_max_speed_kts": round(spd, 1),
        "semi_major_km": round(semi_major, 2),
        "semi_minor_km": round(semi_minor, 2),
        "heading_deg": round(hdg, 1),
        "search_area_km2": round(area, 1),
        "note": (
            f"Heading-constrained ellipse (sigma={heading_sigma_deg:.0f} deg); "
            f"reduces search area vs isotropic bound."
        ),
    }


def _widen_ci_for_degraded_sensors(
    p_vessel: float,
    ci95: tuple[float, float] | list[float],
    sensor_status: dict[str, str],
) -> tuple[list[float], list[str]]:
    lo, hi = float(ci95[0]), float(ci95[1])
    notes: list[str] = []
    extra = 0.0
    for sensor, status in sensor_status.items():
        if status in ("CLOUD_BLOCKED", "MISSING", "DEGRADED", "UNAVAILABLE"):
            extra += 0.06
            label = sensor.replace("_", " ").title()
            notes.append(f"{label} status={status} — uncertainty widened")
    if extra > 0.0:
        lo = max(0.0, min(p_vessel, lo - extra))
        hi = min(1.0, max(p_vessel, hi + extra))
    return [round(lo, 3), round(hi, 3)], notes


def _derive_priority(voi_score: float) -> tuple[str, str]:
    if voi_score >= 0.78:
        return "P1_INTERDICT", "CUE_MPA_SCOUT_AND_PREP_OPV"
    if voi_score >= 0.50:
        return "P2_SCOUT", "CUE_MPA_SCOUT"
    return "P3_MONITOR", "MONITOR_NEXT_PASS"


def serialize_packet_bytes(packet: dict[str, Any]) -> bytes:
    """Compact deterministic UTF-8 JSON serialization."""
    return json.dumps(packet, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def build_tasking_packet(
    *,
    packet_id: str,
    lat: float,
    lon: float,
    t_obs_utc: str,
    p_vessel: float,
    p_vessel_ci95: tuple[float, float] | list[float],
    voi_score: float,
    provenance: str,
    ais_status: str = "NO_AIS_CORRELATED",
    estimated_length_m: float | None = None,
    sensor_status: dict[str, str] | None = None,
    dt_hours: float = 3.0,
    max_speed_kts: float = 14.0,
    heading_deg: float | None = None,
    heading_sigma_deg: float = 30.0,
    corridor_flags: list[str] | None = None,
    evidence: list[str] | None = None,
    recommended_action: str | None = None,
    priority_tier: str | None = None,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Build a schema-v1.0 tasking packet and enforce the strict < 5,120-byte budget."""
    if provenance not in VALID_PROVENANCES:
        raise ValueError(f"Invalid provenance {provenance!r}; expected one of {VALID_PROVENANCES}")

    p_clamped = max(0.0, min(1.0, float(p_vessel)))
    voi_clamped = max(0.0, min(1.0, float(voi_score)))
    sensors = dict(sensor_status or {"sar": "OK", "optical_liss4": "MISSING", "ais": "OK"})
    adj_ci, sensor_notes = _widen_ci_for_degraded_sensors(p_clamped, p_vessel_ci95, sensors)

    ev_list = [str(x).strip() for x in (evidence or []) if str(x).strip()]
    for note in sensor_notes:
        if note not in ev_list:
            ev_list.append(note)
    # Keep evidence compact for narrow-band satcom
    ev_list = ev_list[:6]

    default_tier, default_action = _derive_priority(voi_clamped)
    tier = priority_tier or default_tier
    if tier not in VALID_PRIORITIES:
        raise ValueError(f"Invalid priority_tier {tier!r}; expected one of {VALID_PRIORITIES}")

    packet: dict[str, Any] = {
        "schema_version": "1.0",
        "packet_id": str(packet_id),
        "created_utc": created_utc or _utc_now_iso(),
        "provenance": provenance,
        "priority_tier": tier,
        "voi_score": round(voi_clamped, 3),
        "contact": {
            "lat": round(float(lat), 5),
            "lon": round(float(lon), 5),
            "t_obs_utc": str(t_obs_utc),
            "p_vessel": round(p_clamped, 3),
            "p_vessel_ci95": adj_ci,
            "estimated_length_m": None if estimated_length_m is None else round(float(estimated_length_m), 1),
            "ais_status": str(ais_status),
            "sensor_status": sensors,
        },
        "drift_ellipse": compute_drift_ellipse(
            lat=lat,
            lon=lon,
            dt_hours=dt_hours,
            max_speed_kts=max_speed_kts,
            heading_deg=heading_deg,
            heading_sigma_deg=heading_sigma_deg,
        ),
        "corridor_flags": list(corridor_flags or [])[:8],
        "evidence": ev_list,
        "recommended_action": recommended_action or default_action,
        "packet_size_bytes": 0,
    }

    # Fixed-point byte-size calculation including the integer field itself
    for _ in range(3):
        sz = len(serialize_packet_bytes(packet))
        if packet["packet_size_bytes"] == sz:
            break
        packet["packet_size_bytes"] = sz
    packet["packet_size_bytes"] = len(serialize_packet_bytes(packet))

    if packet["packet_size_bytes"] >= MAX_PACKET_BYTES:
        raise ValueError(
            f"Tasking packet {packet_id} exceeds {MAX_PACKET_BYTES} bytes "
            f"(got {packet['packet_size_bytes']} bytes)"
        )
    return packet


def to_cot_xml(packet: dict[str, Any], stale_hours: float = 3.0) -> str:
    """Export a tasking packet as minimal Cursor-on-Target (CoT) XML for interoperability demos."""
    contact = packet["contact"]
    drift = packet["drift_ellipse"]
    t_obs_str = str(contact["t_obs_utc"])
    try:
        t_obs = datetime.fromisoformat(t_obs_str.replace("Z", "+00:00"))
    except ValueError:
        t_obs = datetime.now(timezone.utc)
    t_stale = t_obs + timedelta(hours=max(0.25, float(stale_hours)))

    ce_m = max(100.0, float(drift.get("semi_minor_km", 1.0)) * 1000.0)
    le_m = max(100.0, float(drift.get("semi_major_km", 1.0)) * 1000.0)

    ev_type = {
        "P1_INTERDICT": "a-u-S-X-M",
        "P2_SCOUT": "a-u-S",
        "P3_MONITOR": "a-n-S",
    }.get(packet.get("priority_tier", "P3_MONITOR"), "a-u-S")

    event = ET.Element(
        "event",
        {
            "version": "2.0",
            "uid": str(packet["packet_id"]),
            "type": ev_type,
            "time": t_obs.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "start": t_obs.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "stale": t_stale.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "how": "m-g",
        },
    )
    ET.SubElement(
        event,
        "point",
        {
            "lat": f"{float(contact['lat']):.5f}",
            "lon": f"{float(contact['lon']):.5f}",
            "hae": "0.0",
            "ce": f"{ce_m:.1f}",
            "le": f"{le_m:.1f}",
        },
    )
    detail = ET.SubElement(event, "detail")
    ET.SubElement(detail, "contact", {"callsign": str(packet["packet_id"])})
    ET.SubElement(
        detail,
        "remarks",
        {
            "source": str(packet["provenance"]),
            "voi": str(packet["voi_score"]),
            "p_vessel": str(contact["p_vessel"]),
            "action": str(packet["recommended_action"]),
        },
    ).text = " | ".join(packet.get("evidence", []))
    return ET.tostring(event, encoding="unicode", xml_declaration=True)
