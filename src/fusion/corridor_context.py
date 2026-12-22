"""Public maritime corridor, chokepoint, and subsea-cable context annotation.

All corridor polygons and cable landing zones are APPROXIMATE public reference
geometries loaded from ``configs/public_corridors.json`` — NOT official
hydrographic charts or classified operational zones.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

DEFAULT_CORRIDORS_PATH = Path(__file__).resolve().parents[2] / "configs" / "public_corridors.json"
EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _point_to_segment_km(
    lat: float, lon: float, lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Approximate shortest distance (km) from point to polyline segment using equirectangular projection."""
    ref_lat = math.radians(0.5 * (lat1 + lat2))
    kx = math.cos(ref_lat) * 111.32
    ky = 110.574
    px, py = (lon - lon1) * kx, (lat - lat1) * ky
    bx, by = (lon2 - lon1) * kx, (lat2 - lat1) * ky
    seg2 = bx * bx + by * by
    if seg2 <= 1e-12:
        return haversine_km(lat, lon, lat1, lon1)
    t = max(0.0, min(1.0, (px * bx + py * by) / seg2))
    proj_lat = lat1 + t * (lat2 - lat1)
    proj_lon = lon1 + t * (lon2 - lon1)
    return haversine_km(lat, lon, proj_lat, proj_lon)


def _point_to_polyline_km(lat: float, lon: float, coords: list[list[float]]) -> float:
    if not coords:
        return float("inf")
    if len(coords) == 1:
        return haversine_km(lat, lon, coords[0][0], coords[0][1])
    best = float("inf")
    for i in range(len(coords) - 1):
        d = _point_to_segment_km(
            lat, lon, coords[i][0], coords[i][1], coords[i + 1][0], coords[i + 1][1]
        )
        if d < best:
            best = d
    return best


def load_corridors(path: str | Path | None = None) -> dict[str, Any]:
    """Load public approximate maritime corridor configuration."""
    p = Path(path) if path else DEFAULT_CORRIDORS_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def annotate_corridors(
    lat: float,
    lon: float,
    corridors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Annotate a contact coordinate with public corridor flags and a risk multiplier [1.0, 1.5].

    Returns:
        dict with keys:
          - corridor_flags: list[str]
          - min_distance_km: float | None
          - risk_multiplier: float (clamped to [1.0, 1.5])
          - beyond_eez_12nm: bool (approx distance > 22.224 km from reference coast pts)
          - international_waters_flag: bool (approx distance > 22.224 km from reference coast pts)
          - approx_coast_dist_km: float | None
          - provenance: "APPROXIMATE_PUBLIC_CORRIDOR"
    """
    cfg = corridors if corridors is not None else load_corridors()
    flags: list[str] = []
    min_dist: float | None = None
    risk_mult = 1.0

    for corr in cfg.get("corridors", []):
        coords = corr.get("coordinates") or []
        d = _point_to_polyline_km(lat, lon, coords)
        if min_dist is None or d < min_dist:
            min_dist = d
        prox = float(corr.get("proximity_km", 40.0))
        if d <= prox:
            flags.append(str(corr["id"]))
            risk_mult = max(risk_mult, float(corr.get("risk_multiplier", 1.15)))

    for cz in cfg.get("cable_landing_zones", []):
        d = haversine_km(lat, lon, float(cz["lat"]), float(cz["lon"]))
        if min_dist is None or d < min_dist:
            min_dist = d
        if d <= float(cz.get("radius_km", 25.0)):
            flags.append(str(cz["id"]))
            risk_mult = max(risk_mult, float(cz.get("risk_multiplier", 1.25)))

    # 12 nm territorial sea ≈ 22.224 km from public reference coastline points
    coast_pts = cfg.get("reference_coast_points", [])
    coast_dist: float | None = None
    if coast_pts:
        coast_dist = min(haversine_km(lat, lon, float(pt[0]), float(pt[1])) for pt in coast_pts)
    beyond_12nm = bool(coast_dist is not None and coast_dist > 22.224)
    # 200 nm EEZ proxy ≈ 370.4 km (explicitly approximate)
    intl_flag = bool(coast_dist is not None and coast_dist > 22.224)

    return {
        "corridor_flags": flags,
        "min_distance_km": round(min_dist, 2) if min_dist is not None and math.isfinite(min_dist) else None,
        "risk_multiplier": round(max(1.0, min(1.5, risk_mult)), 3),
        "beyond_eez_12nm": beyond_12nm,
        "international_waters_flag": intl_flag,
        "approx_coast_dist_km": round(coast_dist, 2) if coast_dist is not None else None,
        "provenance": "APPROXIMATE_PUBLIC_CORRIDOR",
    }
