"""4-state, uncertainty-aware SAR <-> AIS association engine.

Avoids binary "unmatched SAR = suspicious dark vessel" overclaiming. Explicitly
classifies every SAR contact and AIS report into four operational states:
  - MATCHED_AIS          : unique plausible AIS match inside uncertainty gate
  - UNMATCHED_SAR_NO_AIS : SAR detection with no plausible AIS report (may be benign
                           coverage gap, timing mismatch, or dark vessel)
  - AIS_ONLY_NO_SAR      : valid AIS report with no corresponding SAR detection
  - AMBIGUOUS_REVIEW     : multiple plausible AIS candidates inside gate; requires analyst

Handles duplicate/stale AIS filtering and linear temporal interpolation to SAR
acquisition time before gating on geodesic distance vs. combined uncertainty.
"""
from __future__ import annotations

import math
from typing import Any

STATE_MATCHED = "MATCHED_AIS"
STATE_UNMATCHED_SAR = "UNMATCHED_SAR_NO_AIS"
STATE_AIS_ONLY = "AIS_ONLY_NO_SAR"
STATE_AMBIGUOUS = "AMBIGUOUS_REVIEW"

ALL_ASSOCIATION_STATES = (
    STATE_MATCHED,
    STATE_UNMATCHED_SAR,
    STATE_AIS_ONLY,
    STATE_AMBIGUOUS,
)

KTS_TO_MPS = 0.514444


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _propagate_ais(report: dict[str, Any], t_sar_s: float) -> tuple[float, float, float]:
    """Propagate an AIS report linearly to ``t_sar_s`` and return (lat, lon, dt_s)."""
    dt_s = float(t_sar_s) - float(report["t_s"])
    lat = float(report["lat"])
    lon = float(report["lon"])
    sog_kts = float(report.get("sog_kts", 0.0) or 0.0)
    cog_deg = report.get("cog_deg")
    if cog_deg is not None and sog_kts > 0.0 and abs(dt_s) > 0.0:
        dist_m = sog_kts * KTS_TO_MPS * dt_s
        rad = math.radians(float(cog_deg) % 360.0)
        lat += (dist_m * math.cos(rad)) / 110574.0
        lon += (dist_m * math.sin(rad)) / max(1.0, 111320.0 * math.cos(math.radians(lat)))
    return lat, lon, dt_s


def filter_ais_reports(
    ais_reports: list[dict[str, Any]],
    t_sar_s: float,
    *,
    max_stale_s: float = 1800.0,
) -> tuple[list[dict[str, Any]], int, int]:
    """Keep the freshest valid AIS report per MMSI within ``max_stale_s`` of SAR time.

    Returns ``(clean_reports, n_stale_dropped, n_duplicate_dropped)``.
    """
    best_by_mmsi: dict[str, dict[str, Any]] = {}
    n_stale = 0
    n_dup = 0
    for rep in ais_reports:
        dt = abs(float(t_sar_s) - float(rep["t_s"]))
        if dt > max_stale_s:
            n_stale += 1
            continue
        mmsi = str(rep["mmsi"])
        if mmsi not in best_by_mmsi:
            best_by_mmsi[mmsi] = rep
        else:
            n_dup += 1
            prev_dt = abs(float(t_sar_s) - float(best_by_mmsi[mmsi]["t_s"]))
            if dt < prev_dt:
                best_by_mmsi[mmsi] = rep
    return list(best_by_mmsi.values()), n_stale, n_dup


def associate_sar_and_ais(
    sar_detections: list[dict[str, Any]],
    ais_reports: list[dict[str, Any]],
    t_sar_s: float,
    *,
    base_gate_m: float = 1500.0,
    max_stale_s: float = 1800.0,
    drift_unc_mps: float = 1.5,
) -> dict[str, Any]:
    """Associate SAR detections with AIS reports using an uncertainty-aware 4-state taxonomy.

    Each SAR detection dict expects: ``id``, ``lat``, ``lon`` (optional: ``pos_sigma_m``).
    Each AIS report dict expects: ``mmsi``, ``lat``, ``lon``, ``t_s`` (optional: ``sog_kts``, ``cog_deg``).
    """
    clean_ais, n_stale, n_dup = filter_ais_reports(ais_reports, t_sar_s, max_stale_s=max_stale_s)
    propagated = []
    for rep in clean_ais:
        p_lat, p_lon, dt_s = _propagate_ais(rep, t_sar_s)
        ais_sigma = abs(dt_s) * drift_unc_mps
        propagated.append({"mmsi": str(rep["mmsi"]), "lat": p_lat, "lon": p_lon, "dt_s": dt_s, "ais_sigma_m": ais_sigma})

    sar_results: list[dict[str, Any]] = []
    matched_mmsis: set[str] = set()
    ambiguous_mmsis: set[str] = set()

    for det in sar_detections:
        sar_sigma = float(det.get("pos_sigma_m", 100.0) or 100.0)
        cands = []
        for ais in propagated:
            dist_m = haversine_m(float(det["lat"]), float(det["lon"]), ais["lat"], ais["lon"])
            gate_m = max(base_gate_m, 3.0 * math.hypot(sar_sigma, ais["ais_sigma_m"]))
            if dist_m <= gate_m:
                # Gaussian likelihood proxy for candidate ranking
                sigma_tot = max(100.0, math.hypot(sar_sigma, ais["ais_sigma_m"]))
                weight = math.exp(-0.5 * (dist_m / sigma_tot) ** 2)
                cands.append({"mmsi": ais["mmsi"], "dist_m": round(dist_m, 1), "gate_m": round(gate_m, 1), "weight": weight})

        cands.sort(key=lambda c: c["dist_m"])
        if len(cands) == 0:
            state = STATE_UNMATCHED_SAR
            reason = "No plausible AIS report inside uncertainty gate (could be gap, timing mismatch, or dark vessel)."
        elif len(cands) == 1:
            state = STATE_MATCHED
            matched_mmsis.add(cands[0]["mmsi"])
            reason = f"Unique AIS match {cands[0]['mmsi']} at {cands[0]['dist_m']:.0f} m."
        else:
            state = STATE_AMBIGUOUS
            for c in cands:
                ambiguous_mmsis.add(c["mmsi"])
            reason = f"{len(cands)} plausible AIS candidates inside gate — requires analyst review."

        w_sum = sum(c["weight"] for c in cands)
        if w_sum > 0.0:
            for c in cands:
                c["prob"] = round(c["weight"] / w_sum, 4)
                del c["weight"]

        sar_results.append(
            {
                "sar_id": det["id"],
                "state": state,
                "candidates": cands,
                "reason": reason,
            }
        )

    ais_only = [
        {"mmsi": a["mmsi"], "state": STATE_AIS_ONLY, "pred_lat": round(a["lat"], 5), "pred_lon": round(a["lon"], 5)}
        for a in propagated
        if a["mmsi"] not in matched_mmsis and a["mmsi"] not in ambiguous_mmsis
    ]

    counts = {
        STATE_MATCHED: sum(1 for r in sar_results if r["state"] == STATE_MATCHED),
        STATE_UNMATCHED_SAR: sum(1 for r in sar_results if r["state"] == STATE_UNMATCHED_SAR),
        STATE_AMBIGUOUS: sum(1 for r in sar_results if r["state"] == STATE_AMBIGUOUS),
        STATE_AIS_ONLY: len(ais_only),
    }
    return {
        "counts": counts,
        "qa": {"ais_stale_dropped": n_stale, "ais_duplicates_dropped": n_dup, "ais_clean_used": len(propagated)},
        "sar_associations": sar_results,
        "ais_only_contacts": ais_only,
    }
