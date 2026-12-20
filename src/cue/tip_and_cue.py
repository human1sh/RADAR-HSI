from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from pyproj import Transformer


def generate_liss4_cues(
    dark_vessels: List[Dict[str, Any]],
    sts_clusters: List[Dict[str, Any]],
    verified_slicks: List[Dict[str, Any]],
    ocean_area_km2: float,
    utm_epsg: int,
    chip_size_m: float = 2500.0,
    max_cues: int = 10,
    w_dark: float = 3.0,
    w_sts: float = 4.5,
    w_slick: float = 2.5,
    liss4_catalog: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Rank dual-use maritime SAR/OCM-3 anomalies (dark vessels, offshore STS pairs,
    verified oil slicks) and emit prioritized 5.8 m ISRO ResourceSat-2A LISS-4
    optical tip-and-cue tasking chips with area-savings audit.
    """
    raw_events: List[Dict[str, Any]] = []

    for sts in sts_clusters:
        snr = max(0.0, float(sts.get("peak_snr_db", 6.0)))
        score = w_sts + (w_dark if sts.get("dark_count", 0) > 0 else 0.0) + math.log1p(snr)
        raw_events.append(
            {
                "kind": "sts_transfer",
                "x_m": float(sts["x_m"]),
                "y_m": float(sts["y_m"]),
                "score": score,
                "reason": f"Offshore STS pair ({sts.get('separation_m', 0):.0f} m sep, {sts.get('dark_count', 0)} dark)",
            }
        )

    for dv in dark_vessels:
        snr = max(0.0, float(dv.get("peak_snr_db", dv.get("snr_db", 5.0))))
        score = w_dark + math.log1p(snr)
        raw_events.append(
            {
                "kind": "dark_vessel",
                "x_m": float(dv["x_m"]),
                "y_m": float(dv["y_m"]),
                "score": score,
                "reason": f"Unmatched dark vessel hull (SNR {snr:.1f} dB)",
            }
        )

    for sl in verified_slicks:
        if "x_m" not in sl or "y_m" not in sl:
            continue
        area_km2 = float(sl.get("area_km2", 0.1))
        score = w_slick + math.log1p(area_km2 * 10.0)
        raw_events.append(
            {
                "kind": "oil_slick",
                "x_m": float(sl["x_m"]),
                "y_m": float(sl["y_m"]),
                "score": score,
                "reason": f"Verified pollution slick ({area_km2:.2f} km²)",
            }
        )

    raw_events.sort(key=lambda e: e["score"], reverse=True)

    # Greedy non-overlapping chip merger (merge events within chip_size_m)
    merged: List[Dict[str, Any]] = []
    half = 0.5 * float(chip_size_m)
    for ev in raw_events:
        matched_cluster = None
        for m in merged:
            if math.hypot(ev["x_m"] - m["x_m"], ev["y_m"] - m["y_m"]) <= chip_size_m:
                matched_cluster = m
                break
        if matched_cluster is not None:
            matched_cluster["events"].append(ev)
            matched_cluster["score"] = max(matched_cluster["score"], ev["score"]) + 0.5
        else:
            merged.append(
                {
                    "x_m": ev["x_m"],
                    "y_m": ev["y_m"],
                    "score": ev["score"],
                    "primary_kind": ev["kind"],
                    "events": [ev],
                }
            )

    merged.sort(key=lambda m: m["score"], reverse=True)
    selected = merged[:max_cues]

    to_wgs = Transformer.from_crs(f"EPSG:{utm_epsg}", "EPSG:4326", always_xy=True)
    cues: List[Dict[str, Any]] = []
    for idx, m in enumerate(selected, start=1):
        cx, cy = m["x_m"], m["y_m"]
        x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
        lon0, lat0 = to_wgs.transform(x0, y0)
        lon1, lat1 = to_wgs.transform(x1, y1)
        clon, clat = to_wgs.transform(cx, cy)

        matched_scenes = []
        if liss4_catalog:
            for sc in liss4_catalog:
                bb = sc.get("bbox")
                if bb and (bb[0] <= clon <= bb[2]) and (bb[1] <= clat <= bb[3]):
                    matched_scenes.append(sc["id"])

        cues.append(
            {
                "rank": idx,
                "primary_kind": m["primary_kind"],
                "priority_score": round(float(m["score"]), 3),
                "n_alerts": len(m["events"]),
                "reasons": [e["reason"] for e in m["events"][:3]],
                "center_utm": [round(cx, 1), round(cy, 1)],
                "center_wgs84": [round(clon, 5), round(clat, 5)],
                "bbox_utm": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                "bbox_wgs84": [round(lon0, 5), round(lat0, 5), round(lon1, 5), round(lat1, 5)],
                "chip_area_km2": round((chip_size_m / 1000.0) ** 2, 3),
                "matching_liss4_scenes": matched_scenes,
            }
        )

    total_cue_area_km2 = sum(c["chip_area_km2"] for c in cues)
    top1_area_km2 = cues[0]["chip_area_km2"] if cues else 0.0
    ocean_km2 = max(1e-6, float(ocean_area_km2))
    area_savings_all = max(0.0, 1.0 - total_cue_area_km2 / ocean_km2)
    area_savings_top1 = max(0.0, 1.0 - top1_area_km2 / ocean_km2) if cues else 0.0

    return {
        "sensor": "ISRO ResourceSat-2A LISS-4 (5.8 m VNIR)",
        "chip_size_m": float(chip_size_m),
        "n_cues": len(cues),
        "total_cue_area_km2": round(total_cue_area_km2, 3),
        "ocean_area_km2": round(ocean_km2, 2),
        "area_savings_all_pct": round(100.0 * area_savings_all, 2),
        "area_savings_top1_pct": round(100.0 * area_savings_top1, 2),
        "cues": cues,
    }
