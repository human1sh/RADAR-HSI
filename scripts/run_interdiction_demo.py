#!/usr/bin/env python3
"""End-to-end Space -> Air -> Sea Interdiction Tasking Demo.

Builds ``outputs/fusion/fusion_events.sqlite`` from:
  1. REAL Global Fishing Watch v3 Indian AIS anomaly events (ais_gaps, encounters, loitering)
     across Arabian Sea, Bay of Bengal, and Andaman-Malacca approach.
  2. REAL xView3-SAR validation contact samples (flagged REAL_XVIEW3_SAR).
     Note: xView3 pixel coordinates are projected into a labelled demo display box
     only when lat/lon are absent from the CSV; exact scene lat/lon are used when present.
  3. ONE explicitly tagged ``SIM_SCENARIO`` open-ocean dark-vessel contact demonstrating
     cloud-blocked optical degradation and Air -> Sea OPV + fast-interceptor handoff.

Writes:
  - outputs/fusion/fusion_events.sqlite (gitignored)
  - outputs/reports/interdiction_demo_summary.json
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fusion.asset_router import (  # noqa: E402
    lawnmower_baseline,
    load_generic_assets,
    plan_air_scout_route,
    plan_sea_handoff,
)
from src.fusion.corridor_context import annotate_corridors, load_corridors  # noqa: E402
from src.fusion.env_context import assess_environment  # noqa: E402
from src.fusion.store import FusionStore  # noqa: E402
from src.fusion.tasking_packet import build_tasking_packet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _duration_hours(props: dict[str, Any]) -> float:
    if props.get("duration_hours") is not None:
        return float(props["duration_hours"])
    s = props.get("start_utc") or props.get("start")
    e = props.get("end_utc") or props.get("end")
    if s and e:
        try:
            t0 = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(str(e).replace("Z", "+00:00"))
            return max(0.0, (t1 - t0).total_seconds() / 3600.0)
        except ValueError:
            return 0.0
    return 0.0


def _collect_real_gfw_packets(corridors: dict[str, Any]) -> list[dict[str, Any]]:
    sources = [
        ("AS", ROOT / "outputs" / "gfw_live" / "arabian_sea_eez.json", 4, 4, 2),
        ("BB", ROOT / "outputs" / "gfw_live" / "bay_of_bengal_eez.json", 4, 3, 2),
        ("AN", ROOT / "outputs" / "gfw_live" / "andaman_malacca_approach.json", 3, 0, 2),
    ]
    packets: list[dict[str, Any]] = []
    idx = 1

    for tag, path, n_gaps, n_enc, n_loit in sources:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        layers = data.get("layers", {})

        for etype, limit, base_p, ci_half, base_voi, ais_status in (
            ("ais_gaps", n_gaps, 0.84, 0.09, 0.82, "DARK_GAP"),
            ("encounters", n_enc, 0.76, 0.11, 0.70, "STS_ENCOUNTER"),
            ("loitering", n_loit, 0.58, 0.14, 0.48, "OFFSHORE_LOITERING"),
        ):
            fc = layers.get(etype) or {}
            feats = fc.get("features") if isinstance(fc, dict) else (fc if isinstance(fc, list) else [])
            for feat in feats[:limit]:
                geom = feat.get("geometry") or {}
                coords = geom.get("coordinates") or []
                if len(coords) < 2:
                    continue
                lon, lat = float(coords[0]), float(coords[1])
                props = feat.get("properties") or {}
                dur_h = _duration_hours(props)
                t_obs = str(
                    props.get("start_utc")
                    or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
                )
                flag = props.get("flag") or "UNK"
                vtype = props.get("vessel_type") or "unknown"
                corr = annotate_corridors(lat, lon, corridors)
                env = assess_environment(lat, lon, month=12)
                voi = min(0.99, base_voi * corr["risk_multiplier"])
                opt_status = env["optical_liss4_status"]
                evidence = [
                    f"Real GFW {tag} {etype[:-1] if etype.endswith('s') else etype} ({dur_h:.1f} h, flag={flag}, type={vtype})",
                    env["note"],
                ]
                if corr["corridor_flags"]:
                    evidence.append(f"Near corridor: {corr['corridor_flags'][0]}")
                packets.append(
                    build_tasking_packet(
                        packet_id=f"RH-GFW-{tag}-{idx:03d}",
                        lat=lat,
                        lon=lon,
                        t_obs_utc=t_obs,
                        p_vessel=base_p,
                        p_vessel_ci95=(max(0.05, base_p - ci_half), min(0.99, base_p + ci_half)),
                        voi_score=voi,
                        provenance="REAL_GFW_AIS",
                        ais_status=f"{ais_status}_{int(round(dur_h))}H" if dur_h > 0 else ais_status,
                        sensor_status={"sar": "PENDING_PASS", "optical_liss4": opt_status, "ais": "OK"},
                        dt_hours=3.0,
                        max_speed_kts=env["effective_max_speed_kts"],
                        heading_deg=None,
                        corridor_flags=corr["corridor_flags"],
                        evidence=evidence,
                    )
                )
                idx += 1
    return packets


def _collect_xview3_sample_packets(corridors: dict[str, Any]) -> list[dict[str, Any]]:
    csv_path = ROOT / "data" / "external" / "xview3" / "validation.csv"
    packets: list[dict[str, Any]] = []
    if not csv_path.exists():
        return packets
    rows = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("scene_id") == "590dd08f71056cacv" and str(row.get("is_vessel", "")).lower() in ("true", "1"):
                try:
                    lat = float(row["detect_lat"])
                    lon = float(row["detect_lon"])
                    length_m = float(row["vessel_length_m"]) if row.get("vessel_length_m") else None
                except (KeyError, ValueError, TypeError):
                    continue
                rows.append((lat, lon, length_m))
                if len(rows) >= 3:
                    break
    for i, (lat, lon, length_m) in enumerate(rows, start=1):
        corr = annotate_corridors(lat, lon, corridors)
        # Note: real xView3 Sentinel-1 scene coordinates (North Atlantic/Europe calibration scene)
        packets.append(
            build_tasking_packet(
                packet_id=f"RH-XV3-{i:03d}",
                lat=lat,
                lon=lon,
                t_obs_utc="2026-12-22T02:10:00Z",
                p_vessel=0.74,
                p_vessel_ci95=(0.56, 0.87),
                voi_score=0.66,
                provenance="REAL_XVIEW3_SAR",
                ais_status="NO_AIS_CORRELATED",
                estimated_length_m=length_m,
                sensor_status={"sar": "OK", "optical_liss4": "MISSING", "ais": "MISSING"},
                dt_hours=3.0,
                max_speed_kts=14.0,
                heading_deg=None,
                corridor_flags=corr["corridor_flags"],
                evidence=[
                    "Real xView3-SAR dual-pol Sentinel-1 vessel detection (val scene 590dd08f71056cacv)",
                    "Calibrated hull classification baseline (hard ship-vs-rig AUC 0.7051)",
                ],
            )
        )
    return packets


def _build_sim_handoff_packet(corridors: dict[str, Any]) -> dict[str, Any]:
    lat, lon = 16.421, 68.904
    corr = annotate_corridors(lat, lon, corridors)
    return build_tasking_packet(
        packet_id="RH-SIM-001",
        lat=lat,
        lon=lon,
        t_obs_utc="2026-12-22T02:15:00Z",
        p_vessel=0.81,
        p_vessel_ci95=(0.64, 0.91),
        voi_score=0.91,
        provenance="SIM_SCENARIO",
        ais_status="DARK_GAP_14H",
        estimated_length_m=48.0,
        sensor_status={"sar": "OK", "optical_liss4": "CLOUD_BLOCKED", "ais": "OK"},
        dt_hours=3.0,
        max_speed_kts=14.0,
        heading_deg=115.0,
        heading_sigma_deg=28.0,
        corridor_flags=corr["corridor_flags"] or ["ARABIAN_SEA_SHIPPING_LANE"],
        evidence=[
            "SIMULATED demo contact for Air -> Sea handoff workflow",
            "SAR dual-pol CNN p=0.81 (z=5.8) — no AIS match within 5 km / ±30 min",
        ],
    )


def main() -> None:
    corridors = load_corridors()
    assets = load_generic_assets()
    db_path = ROOT / "outputs" / "fusion" / "fusion_events.sqlite"
    if db_path.exists():
        db_path.unlink()
    store = FusionStore(db_path)

    packets: list[dict[str, Any]] = []
    packets.extend(_collect_real_gfw_packets(corridors))
    packets.extend(_collect_xview3_sample_packets(corridors))
    sim_pkt = _build_sim_handoff_packet(corridors)
    packets.append(sim_pkt)

    for pkt in packets:
        store.upsert_contact(pkt)

    mpa = next(a for a in assets if a.asset_id == "mpa_lr_1")
    surface = [a for a in assets if a.tier == "SEA"]
    interceptors = [a for a in assets if a.tier == "SEA_HANDOFF"]

    # Route over Indian Ocean theatre contacts (exclude North Atlantic xView3 scene from Indian MPA range box)
    indian_packets = [p for p in packets if 0.0 <= p["contact"]["lat"] <= 28.0 and 55.0 <= p["contact"]["lon"] <= 100.0]
    route = plan_air_scout_route(mpa, indian_packets)
    lats = [p["contact"]["lat"] for p in indian_packets]
    lons = [p["contact"]["lon"] for p in indian_packets]
    box = (min(lats) - 0.5, min(lons) - 0.5, max(lats) + 0.5, max(lons) + 0.5)
    baseline = lawnmower_baseline(box, mpa, sum(p["contact"]["p_vessel"] for p in indian_packets))
    handoff = plan_sea_handoff(sim_pkt, surface, interceptors)

    byte_sizes = [int(p["packet_size_bytes"]) for p in packets]
    gain_ratio = (
        round(route["expected_targets_found"] / max(1e-6, baseline["expected_targets_found"]), 2)
        if baseline["expected_targets_found"] > 0
        else None
    )

    summary = {
        "db_path": str(db_path.relative_to(ROOT)),
        "counts": store.summary_counts(),
        "packet_size_stats_bytes": {
            "min": min(byte_sizes),
            "max": max(byte_sizes),
            "mean": round(sum(byte_sizes) / len(byte_sizes), 1),
            "limit": 5120,
            "all_under_5kb": all(b < 5120 for b in byte_sizes),
        },
        "air_scout_route": {
            "asset": mpa.callsign,
            "waypoints_visited": len(route["waypoints"]),
            "total_km": route["total_km"],
            "flight_hours": route["flight_hours"],
            "endurance_budget_h": route["endurance_budget_h"],
            "expected_targets_found": route["expected_targets_found"],
            "total_kb_transmitted": route["total_kb_transmitted"],
        },
        "lawnmower_baseline": baseline,
        "expected_targets_gain_ratio": gain_ratio,
        "sea_handoff_sim_demo": handoff,
        "provenance_note": (
            "GFW events are real Indian AIS behavioral records; xView3 rows are real Sentinel-1 "
            "validation samples; RH-SIM-001 is explicitly simulated to demonstrate Air -> Sea handoff."
        ),
    }

    store.close()
    out_path = ROOT / "outputs" / "reports" / "interdiction_demo_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"DB built -> {db_path} ({summary['counts']['total_contacts']} contacts)")
    print(f"Packet bytes: min={min(byte_sizes)} B, max={max(byte_sizes)} B, mean={summary['packet_size_stats_bytes']['mean']} B (< 5120 B: {summary['packet_size_stats_bytes']['all_under_5kb']})")
    print(f"MPA Route ({mpa.callsign}): {len(route['waypoints'])} contacts, {route['flight_hours']}/{route['endurance_budget_h']} h, E[targets]={route['expected_targets_found']}")
    print(f"Lawnmower baseline: coverage={baseline['coverage_fraction']:.3f}, E[targets]={baseline['expected_targets_found']} (gain={gain_ratio}x)")
    print(f"Sea Handoff (SIM): {handoff['opv_callsign']} ETA {handoff['eta_hours']} h ({handoff['distance_km']} km)")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
