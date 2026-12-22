"""Generic 3-tier Space -> Air -> Sea tasking & routing optimizer.

Uses ONLY unclassified generic platform envelopes from ``configs/generic_assets.yaml``
and compares endurance-constrained VOI routing honestly against a blind uniform
lawnmower baseline over the exact same flight-hour budget.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .corridor_context import haversine_km

DEFAULT_ASSETS_PATH = Path(__file__).resolve().parents[2] / "configs" / "generic_assets.yaml"
KTS_TO_KMH = 1.852


@dataclass(frozen=True)
class AssetProfile:
    asset_id: str
    callsign: str
    platform_class: str
    tier: str
    cruise_kts: float
    endurance_h: float
    sweep_width_km: float
    fuel_cost_per_h: float
    home_lat: float = 0.0
    home_lon: float = 0.0
    home_name: str = ""
    reserve_h: float = 0.5
    max_range_km: float | None = None
    parent_asset_id: str | None = None

    @property
    def cruise_kmh(self) -> float:
        return self.cruise_kts * KTS_TO_KMH

    @property
    def usable_endurance_h(self) -> float:
        return max(0.25, self.endurance_h - self.reserve_h)


def load_generic_assets(path: str | Path | None = None) -> list[AssetProfile]:
    """Load unclassified generic asset profiles from YAML."""
    p = Path(path) if path else DEFAULT_ASSETS_PATH
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    out: list[AssetProfile] = []
    for row in data.get("assets", []):
        out.append(
            AssetProfile(
                asset_id=str(row["asset_id"]),
                callsign=str(row.get("callsign", row["asset_id"])),
                platform_class=str(row["platform_class"]),
                tier=str(row.get("tier", "AIR")),
                cruise_kts=float(row["cruise_kts"]),
                endurance_h=float(row["endurance_h"]),
                sweep_width_km=float(row.get("sweep_width_km", 20.0)),
                fuel_cost_per_h=float(row.get("fuel_cost_per_h", 1.0)),
                home_lat=float(row.get("home_lat", 0.0)),
                home_lon=float(row.get("home_lon", 0.0)),
                home_name=str(row.get("home_name", "")),
                reserve_h=float(row.get("reserve_h", 0.5)),
                max_range_km=None if row.get("max_range_km") is None else float(row["max_range_km"]),
                parent_asset_id=row.get("parent_asset_id"),
            )
        )
    return out


def _initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def score_voi(
    packet: dict[str, Any],
    asset: AssetProfile,
    false_alarm_cost: float = 0.25,
    value_target: float = 1.0,
    risk_mult: float = 1.0,
    from_lat: float | None = None,
    from_lon: float | None = None,
) -> float:
    """Expected net interdiction value normalized by transit hours from current position."""
    contact = packet["contact"]
    p_vessel = max(0.0, min(1.0, float(contact["p_vessel"])))
    lat, lon = float(contact["lat"]), float(contact["lon"])
    origin_lat = asset.home_lat if from_lat is None else from_lat
    origin_lon = asset.home_lon if from_lon is None else from_lon
    dist_km = haversine_km(origin_lat, origin_lon, lat, lon)
    transit_h = max(0.15, dist_km / max(1.0, asset.cruise_kmh))
    expected_value = (p_vessel * max(1.0, risk_mult) * value_target) - ((1.0 - p_vessel) * false_alarm_cost)
    return round(expected_value / transit_h, 4)


def _route_length_km(waypoints: list[dict[str, Any]], home_lat: float, home_lon: float) -> float:
    if not waypoints:
        return 0.0
    total = haversine_km(home_lat, home_lon, waypoints[0]["lat"], waypoints[0]["lon"])
    for i in range(len(waypoints) - 1):
        total += haversine_km(
            waypoints[i]["lat"], waypoints[i]["lon"], waypoints[i + 1]["lat"], waypoints[i + 1]["lon"]
        )
    total += haversine_km(waypoints[-1]["lat"], waypoints[-1]["lon"], home_lat, home_lon)
    return total


def _two_opt_improve(waypoints: list[dict[str, Any]], home_lat: float, home_lon: float) -> list[dict[str, Any]]:
    """Bounded 2-opt tour improvement keeping the home depot fixed."""
    n = len(waypoints)
    if n < 3:
        return waypoints
    best = list(waypoints)
    best_dist = _route_length_km(best, home_lat, home_lon)
    improved = True
    passes = 0
    while improved and passes < 10:
        improved = False
        passes += 1
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand = best[:i] + list(reversed(best[i : j + 1])) + best[j + 1 :]
                cand_dist = _route_length_km(cand, home_lat, home_lon)
                if cand_dist + 1e-6 < best_dist:
                    best = cand
                    best_dist = cand_dist
                    improved = True
    return best


def plan_air_scout_route(
    asset: AssetProfile,
    packets: list[dict[str, Any]],
    home_lat: float | None = None,
    home_lon: float | None = None,
    false_alarm_cost: float = 0.25,
    loiter_h_per_contact: float = 0.15,
) -> dict[str, Any]:
    """Greedy + 2-opt endurance-constrained MPA scout route maximizing VOI per flight hour."""
    h_lat = asset.home_lat if home_lat is None else float(home_lat)
    h_lon = asset.home_lon if home_lon is None else float(home_lon)
    budget_h = asset.usable_endurance_h
    remaining = [p for p in packets if float(p["contact"]["p_vessel"]) > 0.0]

    selected: list[dict[str, Any]] = []
    cur_lat, cur_lon = h_lat, h_lon
    elapsed_h = 0.0
    total_bytes = 0

    while remaining:
        best_idx = -1
        best_score = -1e9
        best_leg_h = 0.0

        for idx, pkt in enumerate(remaining):
            c = pkt["contact"]
            t_lat, t_lon = float(c["lat"]), float(c["lon"])
            leg_h = haversine_km(cur_lat, cur_lon, t_lat, t_lon) / max(1.0, asset.cruise_kmh)
            ret_h = haversine_km(t_lat, t_lon, h_lat, h_lon) / max(1.0, asset.cruise_kmh)
            if elapsed_h + leg_h + loiter_h_per_contact + ret_h > budget_h:
                continue
            risk_mult = 1.0 + 0.1 * min(3, len(pkt.get("corridor_flags", [])))
            sc = score_voi(
                pkt,
                asset,
                false_alarm_cost=false_alarm_cost,
                risk_mult=risk_mult,
                from_lat=cur_lat,
                from_lon=cur_lon,
            )
            if sc > best_score:
                best_score = sc
                best_idx = idx
                best_leg_h = leg_h

        if best_idx < 0:
            break

        pkt = remaining.pop(best_idx)
        c = pkt["contact"]
        selected.append(
            {
                "packet_id": pkt["packet_id"],
                "lat": float(c["lat"]),
                "lon": float(c["lon"]),
                "p_vessel": float(c["p_vessel"]),
                "voi_score": float(pkt["voi_score"]),
                "priority_tier": pkt["priority_tier"],
                "provenance": pkt["provenance"],
                "leg_voi_per_h": best_score,
                "packet_size_bytes": int(pkt.get("packet_size_bytes", 0)),
            }
        )
        cur_lat, cur_lon = float(c["lat"]), float(c["lon"])
        elapsed_h += best_leg_h + loiter_h_per_contact
        total_bytes += int(pkt.get("packet_size_bytes", 0))

    optimized = _two_opt_improve(selected, h_lat, h_lon)
    total_km = _route_length_km(optimized, h_lat, h_lon)
    flight_h = (total_km / max(1.0, asset.cruise_kmh)) + len(optimized) * loiter_h_per_contact
    expected_targets = sum(wp["p_vessel"] for wp in optimized)

    # Full closed loop for Leaflet polyline rendering
    path_coords = [[h_lat, h_lon]] + [[wp["lat"], wp["lon"]] for wp in optimized]
    if optimized:
        path_coords.append([h_lat, h_lon])

    return {
        "asset_id": asset.asset_id,
        "callsign": asset.callsign,
        "platform_class": asset.platform_class,
        "home": {"lat": round(h_lat, 5), "lon": round(h_lon, 5), "name": asset.home_name},
        "endurance_budget_h": round(budget_h, 2),
        "waypoints": optimized,
        "path_coords": path_coords,
        "total_km": round(total_km, 2),
        "flight_hours": round(flight_h, 2),
        "within_endurance": flight_h <= budget_h + 1e-6,
        "fuel_cost_index": round(flight_h * asset.fuel_cost_per_h, 2),
        "expected_targets_found": round(expected_targets, 3),
        "packets_sent": len(optimized),
        "total_kb_transmitted": round(total_bytes / 1024.0, 2),
    }


def plan_sea_handoff(
    confirmed_packet: dict[str, Any],
    surface_assets: list[AssetProfile],
    interceptor_assets: list[AssetProfile] | None = None,
) -> dict[str, Any]:
    """Assign closest feasible OPV (+ optional fast interceptor) with simple target-drift intercept."""
    opvs = [a for a in surface_assets if a.tier == "SEA"]
    if not opvs:
        raise ValueError("No surface OPV assets available for sea handoff")

    c = confirmed_packet["contact"]
    t_lat, t_lon = float(c["lat"]), float(c["lon"])
    drift = confirmed_packet.get("drift_ellipse", {})
    hdg = drift.get("heading_deg")
    max_tgt_kts = float(drift.get("assumed_max_speed_kts", 14.0))

    # Pick closest OPV by transit time
    opv_ranked = sorted(
        opvs,
        key=lambda a: haversine_km(a.home_lat, a.home_lon, t_lat, t_lon) / max(1.0, a.cruise_kmh),
    )
    opv = opv_ranked[0]
    dist_km = haversine_km(opv.home_lat, opv.home_lon, t_lat, t_lon)
    eta_h = dist_km / max(1.0, opv.cruise_kmh)

    # First-order intercept lead along target heading if known (capped at half-speed drift)
    int_lat, int_lon = t_lat, t_lon
    if hdg is not None:
        lead_km = min(dist_km * 0.35, eta_h * max_tgt_kts * KTS_TO_KMH * 0.45)
        hr = math.radians(float(hdg))
        int_lat += (lead_km * math.cos(hr)) / 110.574
        int_lon += (lead_km * math.sin(hr)) / max(1e-3, 111.32 * math.cos(math.radians(t_lat)))
        dist_km = haversine_km(opv.home_lat, opv.home_lon, int_lat, int_lon)
        eta_h = dist_km / max(1.0, opv.cruise_kmh)

    bearing = _initial_bearing_deg(opv.home_lat, opv.home_lon, int_lat, int_lon)

    handoff_interceptor: dict[str, Any] | None = None
    if interceptor_assets:
        cand = [a for a in interceptor_assets if a.parent_asset_id == opv.asset_id]
        if not cand:
            cand = [a for a in interceptor_assets if a.tier == "SEA_HANDOFF"]
        if cand:
            ic = max(cand, key=lambda a: a.max_range_km or 0.0)
            launch_dist = min(dist_km, ic.max_range_km or 40.0)
            opv_approach_h = max(0.0, (dist_km - launch_dist) / max(1.0, opv.cruise_kmh))
            dash_h = launch_dist / max(1.0, ic.cruise_kmh)
            handoff_interceptor = {
                "asset_id": ic.asset_id,
                "callsign": ic.callsign,
                "max_range_km": ic.max_range_km,
                "launch_distance_km": round(launch_dist, 1),
                "combined_eta_h": round(opv_approach_h + dash_h, 2),
                "time_saved_h": round(max(0.0, eta_h - (opv_approach_h + dash_h)), 2),
            }

    return {
        "packet_id": confirmed_packet["packet_id"],
        "opv_asset_id": opv.asset_id,
        "opv_callsign": opv.callsign,
        "opv_origin": {"lat": opv.home_lat, "lon": opv.home_lon, "name": opv.home_name},
        "intercept_point": {"lat": round(int_lat, 5), "lon": round(int_lon, 5)},
        "distance_km": round(dist_km, 2),
        "bearing_deg": round(bearing, 1),
        "eta_hours": round(eta_h, 2),
        "within_endurance": eta_h <= opv.usable_endurance_h,
        "fast_interceptor": handoff_interceptor,
        "vector_coords": [[opv.home_lat, opv.home_lon], [round(int_lat, 5), round(int_lon, 5)]],
    }


def lawnmower_baseline(
    search_box: tuple[float, float, float, float],
    asset: AssetProfile,
    expected_targets_in_box: float,
) -> dict[str, Any]:
    """Blind uniform lawnmower sweep over the same endurance budget for honest comparison.

    Args:
        search_box: ``(lat_min, lon_min, lat_max, lon_max)``
        asset: patrol asset profile
        expected_targets_in_box: sum of p_vessel across contacts inside the box
    """
    lat_min, lon_min, lat_max, lon_max = search_box
    mid_lat = 0.5 * (lat_min + lat_max)
    height_km = max(1.0, haversine_km(lat_min, lon_min, lat_max, lon_min))
    width_km = max(1.0, haversine_km(mid_lat, lon_min, mid_lat, lon_max))
    box_area_km2 = max(1.0, height_km * width_km)

    budget_h = asset.usable_endurance_h
    track_km = budget_h * asset.cruise_kmh
    swept_area_km2 = min(box_area_km2, track_km * asset.sweep_width_km)
    coverage_fraction = swept_area_km2 / box_area_km2
    expected_found = expected_targets_in_box * coverage_fraction

    return {
        "asset_id": asset.asset_id,
        "endurance_budget_h": round(budget_h, 2),
        "box_area_km2": round(box_area_km2, 1),
        "track_length_km": round(track_km, 1),
        "swept_area_km2": round(swept_area_km2, 1),
        "coverage_fraction": round(coverage_fraction, 4),
        "expected_targets_found": round(expected_found, 3),
        "fuel_cost_index": round(budget_h * asset.fuel_cost_per_h, 2),
    }
