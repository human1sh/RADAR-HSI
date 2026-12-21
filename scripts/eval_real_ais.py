#!/usr/bin/env python3
"""Evaluate RADAR-HSI v3.0 VOI & anomaly rules on real public AIS CSV files.

Supports NOAA MarineCadastre (MMSI, BaseDateTime, LAT, LON, SOG, COG),
Danish Maritime Authority (MMSI, # Timestamp, Latitude, Longitude, SOG, COG),
or generic (mmsi, timestamp, lat, lon, sog, cog) CSVs.

Usage:
    python3 scripts/eval_real_ais.py --csv path/to/ais_day.csv --out outputs/reports/real_ais_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.radar.voi_engine import (
    MaritimeTrackStore,
    TrackPoint,
    VesselRecord,
    rank_vessels_of_interest,
)


def _parse_ts(raw: str) -> float:
    s = raw.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        pass
    for fmt in (
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
    ):
        try:
            dt = datetime.strptime(s[:19], fmt).replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _pick(row: Dict[str, str], keys: Sequence[str]) -> Optional[str]:
    low = {k.strip().lstrip("#").strip().lower(): v for k, v in row.items() if k is not None}
    for k in keys:
        if k in low and low[k] not in (None, ""):
            return low[k]
    return None


def load_ais_csv(path: Path, max_rows: int = 350_000) -> Tuple[Dict[str, List[TrackPoint]], int]:
    """Load real AIS pings grouped by MMSI."""
    grouped: Dict[str, List[TrackPoint]] = defaultdict(list)
    n_rows = 0
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if max_rows > 0 and n_rows >= max_rows:
                break
            mmsi = _pick(row, ("mmsi", "vessel_id", "ssvid"))
            lat_s = _pick(row, ("lat", "latitude"))
            lon_s = _pick(row, ("lon", "longitude"))
            ts_s = _pick(row, ("basedatetime", "timestamp", "ts_utc", "t_sec", "time"))
            if not (mmsi and lat_s and lon_s and ts_s):
                continue
            try:
                lat, lon = float(lat_s), float(lon_s)
                if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                    continue
                sog = float(_pick(row, ("sog", "speed_kn", "speed")) or 0.0)
                cog = float(_pick(row, ("cog", "heading_deg", "heading")) or 0.0)
                ts = _parse_ts(ts_s)
            except ValueError:
                continue
            grouped[mmsi.strip()].append(TrackPoint(t_sec=ts, lat=lat, lon=lon, speed_kn=sog, heading_deg=cog))
            n_rows += 1
    return grouped, n_rows


def evaluate_ais_csv(
    csv_path: Path,
    max_rows: int = 350_000,
    gap_threshold_min: float = 30.0,
    zone_polygon: Optional[Sequence[Tuple[float, float]]] = None,
    zone_name: str = "configured_buffer",
    db_path: str | Path = ":memory:",
) -> Dict[str, Any]:
    """Run real AIS gap, loitering, boundary-crossing, and VOI ranking analysis."""
    t0 = time.perf_counter()
    grouped, n_rows = load_ais_csv(csv_path, max_rows=max_rows)
    vessels: List[VesselRecord] = []
    gap_count = 0

    for mmsi, pts in grouped.items():
        pts.sort(key=lambda p: p.t_sec)
        max_gap_min = 0.0
        for i in range(1, len(pts)):
            dt_min = (pts[i].t_sec - pts[i - 1].t_sec) / 60.0
            if dt_min > max_gap_min:
                max_gap_min = dt_min
        is_dark = max_gap_min >= gap_threshold_min
        if is_dark:
            gap_count += 1
        vessels.append(
            VesselRecord(
                vessel_id=mmsi,
                points=pts,
                is_dark=is_dark,
                dark_duration_min=max_gap_min if is_dark else 0.0,
                source="real_ais_csv",
            )
        )

    zones = {zone_name: zone_polygon} if zone_polygon else None
    ranked = rank_vessels_of_interest(vessels, restricted_zones=zones)

    store = MaritimeTrackStore(db_path)
    risk_by_id = {a.vessel_id: a for a in ranked}

    def _rows():
        for v in vessels:
            a = risk_by_id[v.vessel_id]
            anom_j = json.dumps(a.anomalies)
            for p in v.points:
                yield (v.vessel_id, p.t_sec, p.lat, p.lon, p.speed_kn, a.risk_score, int(v.is_dark), anom_j)

    inserted = store.bulk_insert(_rows())
    tq = time.perf_counter()
    top_voi = store.query_top_voi(min_risk=45.0, limit=50)
    query_ms = (time.perf_counter() - tq) * 1000.0
    store.close()

    severity_counts: Dict[str, int] = defaultdict(int)
    anomaly_counts: Dict[str, int] = defaultdict(int)
    for a in ranked:
        severity_counts[a.severity] += 1
        for an in a.anomalies:
            anomaly_counts[an] += 1

    return {
        "input_csv": str(csv_path),
        "rows_parsed": n_rows,
        "unique_vessels": len(vessels),
        "vessels_with_ais_gap": gap_count,
        "gap_threshold_min": gap_threshold_min,
        "severity_counts": dict(severity_counts),
        "anomaly_counts": dict(anomaly_counts),
        "sqlite_rows_inserted": inserted,
        "top_voi_query_ms": round(query_ms, 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "top_10_voi": [a.to_dict() for a in ranked[:10]],
        "top_50_store_sample_count": len(top_voi),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate RADAR-HSI v3.0 VOI on real AIS CSV.")
    ap.add_argument("--csv", type=Path, required=True, help="Path to NOAA/DMA/generic AIS CSV")
    ap.add_argument("--max-rows", type=int, default=350_000, help="Max CSV rows to ingest")
    ap.add_argument("--gap-min", type=float, default=30.0, help="AIS gap threshold (minutes)")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    res = evaluate_ais_csv(args.csv, max_rows=args.max_rows, gap_threshold_min=args.gap_min)
    text = json.dumps(res, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote real AIS evaluation report to {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
