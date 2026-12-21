#!/usr/bin/env python3
"""Ingest and evaluate real Global Fishing Watch (GFW) v3 maritime events.

Reads cached GFW v3 JSON snapshots from ``--input-dir`` (or fetches live when
``--fetch`` is passed and ``GFW_API_TOKEN`` is set in ``.env``/environment),
scores vessels with the RADAR-HSI v3.0 VOI queue, persists rows into the
indexed SQLite WAL ``MaritimeTrackStore``, and writes an auditable JSON report.

Note:
    GFW v3 events represent *real AIS behavioral detections* (port visits,
    loitering, STS encounters, AIS gaps). They validate the AIS/VOI/track-store
    pipeline on real maritime traffic, **not** pixel-level SAR hull ground truth.

Usage:
    python3 scripts/eval_gfw_live.py \\
        --input-dir outputs/gfw_live \\
        --out outputs/reports/gfw_live_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.radar.gfw_client import fetch_gfw_port_activity, resolve_gfw_token
from src.radar.voi_engine import MaritimeTrackStore, TrackPoint, VOIAlert, _severity_label


DEFAULT_THEATRES: Dict[str, Tuple[float, float, float, float]] = {
    "bay_of_bengal_eez": (80.0, 10.0, 94.0, 21.5),
    "arabian_sea_eez": (67.0, 8.0, 77.0, 23.0),
    "andaman_malacca_approach": (91.5, 5.5, 97.5, 14.5),
}

EVENT_RISK_WEIGHTS: Dict[str, float] = {
    "gfw_ais_gaps": 35.0,
    "gfw_encounters": 25.0,
    "gfw_loitering": 15.0,
    "gfw_port_visits": 0.0,
}


def _parse_iso_ts(raw: str) -> float:
    if not raw:
        return 0.0
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _duration_min(start_utc: str, end_utc: str) -> float:
    t0, t1 = _parse_iso_ts(start_utc), _parse_iso_ts(end_utc)
    if t0 > 0 and t1 > t0:
        return round((t1 - t0) / 60.0, 1)
    return 0.0


def evaluate_gfw_snapshots(
    snapshots: Dict[str, Dict[str, Any]],
    db_path: str | Path = ":memory:",
) -> Dict[str, Any]:
    """Score and store real GFW v3 events across one or more maritime theatres."""
    t0 = time.perf_counter()
    theatre_summaries: Dict[str, Dict[str, Any]] = {}
    api_totals: Counter[str] = Counter()
    flag_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    vessel_events: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "vessel_name": "",
            "flag": "",
            "vessel_type": "",
            "theatres": set(),
            "events": Counter(),
            "max_gap_min": 0.0,
            "evidence": [],
            "last_ts": 0.0,
            "last_lat": 0.0,
            "last_lon": 0.0,
        }
    )

    store_rows: List[Tuple[str, float, float, float, float, float, int, str]] = []
    windows: List[Dict[str, Any]] = []

    for theatre, data in sorted(snapshots.items()):
        totals = data.get("totals") or {}
        returned = data.get("returned") or {}
        errors = data.get("errors") or {}
        window = data.get("window") or {}
        if window:
            windows.append(window)
        for k, v in totals.items():
            api_totals[k] += int(v)
        theatre_summaries[theatre] = {
            "window": window,
            "totals": {k: int(v) for k, v in totals.items()},
            "returned": {k: int(v) for k, v in returned.items()},
            "errors": errors,
        }

        layers = data.get("layers") or {}
        for layer_name, fc in layers.items():
            for feat in (fc or {}).get("features") or []:
                props = feat.get("properties") or {}
                coords = (feat.get("geometry") or {}).get("coordinates") or [0.0, 0.0]
                lon, lat = float(coords[0]), float(coords[1])
                kind = str(props.get("layer_kind") or f"gfw_{layer_name}")
                mmsi = str(props.get("mmsi") or "").strip()
                vname = str(props.get("vessel_name") or mmsi or "UNKNOWN").strip()
                vid = mmsi if mmsi else f"{theatre}:{vname}"
                flag = str(props.get("flag") or "UNK").strip() or "UNK"
                vtype = str(props.get("vessel_type") or "unknown").strip() or "unknown"
                start_utc = str(props.get("start_utc") or "")
                end_utc = str(props.get("end_utc") or "")
                ts = _parse_iso_ts(end_utc) or _parse_iso_ts(start_utc)
                dur_min = _duration_min(start_utc, end_utc)

                flag_counts[flag] += 1
                type_counts[vtype] += 1

                rec = vessel_events[vid]
                rec["vessel_name"] = vname
                rec["flag"] = flag
                rec["vessel_type"] = vtype
                rec["theatres"].add(theatre)
                rec["events"][kind] += 1
                if ts >= rec["last_ts"]:
                    rec["last_ts"] = ts
                    rec["last_lat"] = lat
                    rec["last_lon"] = lon

                ev_score = EVENT_RISK_WEIGHTS.get(kind, 0.0)
                is_dark = 1 if kind == "gfw_ais_gaps" else 0
                if kind == "gfw_ais_gaps":
                    rec["max_gap_min"] = max(rec["max_gap_min"], dur_min)
                    if len(rec["evidence"]) < 4:
                        rec["evidence"].append(
                            f"GFW AIS gap ({dur_min:.0f} min) in {theatre} at ({lat:.2f}, {lon:.2f})"
                        )
                elif kind == "gfw_encounters":
                    if len(rec["evidence"]) < 4:
                        rec["evidence"].append(
                            f"GFW STS encounter ({dur_min:.0f} min) in {theatre} at ({lat:.2f}, {lon:.2f})"
                        )
                elif kind == "gfw_loitering":
                    if len(rec["evidence"]) < 4:
                        rec["evidence"].append(
                            f"GFW loitering ({dur_min:.0f} min) in {theatre} at ({lat:.2f}, {lon:.2f})"
                        )

                store_rows.append(
                    (
                        vid,
                        ts,
                        lat,
                        lon,
                        0.0,
                        ev_score,
                        is_dark,
                        json.dumps([kind]),
                    )
                )

    alerts: List[VOIAlert] = []
    severity_counts: Counter[str] = Counter()
    for vid, rec in vessel_events.items():
        score = 0.0
        anomalies: List[str] = []
        ev = rec["events"]
        if ev["gfw_ais_gaps"] > 0:
            score += 35.0 + min(15.0, 5.0 * (ev["gfw_ais_gaps"] - 1))
            anomalies.append("ais_gap")
        if ev["gfw_encounters"] > 0:
            score += 25.0 + min(15.0, 5.0 * (ev["gfw_encounters"] - 1))
            anomalies.append("sts_encounter")
        if ev["gfw_loitering"] > 0:
            score += 15.0 + min(15.0, 3.0 * (ev["gfw_loitering"] - 1))
            anomalies.append("loitering")
        if len(rec["theatres"]) > 1 and score > 0:
            score += 10.0
            anomalies.append("multi_theatre_track")
        score = min(100.0, round(score, 2))
        sev = _severity_label(score)
        severity_counts[sev] += 1
        alerts.append(
            VOIAlert(
                vessel_id=f"{vid} ({rec['vessel_name']})" if rec["vessel_name"] != vid else vid,
                risk_score=score,
                severity=sev,
                anomalies=anomalies,
                evidence=rec["evidence"] or [f"Nominal port visit(s): {ev['gfw_port_visits']}"],
                source="gfw_v3_live",
            )
        )

    alerts.sort(key=lambda a: (-a.risk_score, a.vessel_id))

    store = MaritimeTrackStore(db_path)
    t_ing = time.perf_counter()
    inserted = store.bulk_insert(store_rows, batch_size=5_000)
    ingest_ms = (time.perf_counter() - t_ing) * 1000.0
    t_q = time.perf_counter()
    top_store_rows = store.query_top_voi(min_risk=15.0, limit=25)
    query_ms = (time.perf_counter() - t_q) * 1000.0
    store.close()

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "source": "Global Fishing Watch API v3 (Real AIS Behavioral Events)",
        "honesty_note": (
            "Real AIS behavioral events validate VOI ranking, anomaly evidence, and SQLite WAL "
            "storage on live Indian maritime traffic. They do NOT substitute for pixel-level "
            "SAR hull labels (e.g., xView3-SAR / SSDD / hand-labelled EOS-04)."
        ),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window": windows[0] if windows else {},
        "theatres": theatre_summaries,
        "api_totals_across_theatres": dict(api_totals),
        "ingested_event_rows": inserted,
        "unique_vessels": len(vessel_events),
        "severity_counts": dict(severity_counts),
        "top_flags": dict(flag_counts.most_common(10)),
        "top_vessel_types": dict(type_counts.most_common(10)),
        "store_metrics": {
            "ingest_ms": round(ingest_ms, 2),
            "top_voi_query_ms": round(query_ms, 3),
            "top_voi_rows_returned": len(top_store_rows),
            "total_pipeline_ms": round(total_ms, 2),
        },
        "top_voi_alerts": [a.to_dict() for a in alerts[:15]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate real GFW v3 events with RADAR-HSI v3.0 VOI engine.")
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/gfw_live"))
    parser.add_argument("--fetch", action="store_true", help="Fetch fresh snapshots using GFW_API_TOKEN.")
    parser.add_argument("--days-back", type=int, default=180)
    parser.add_argument("--limit-per-layer", type=int, default=200)
    parser.add_argument("--db", type=str, default=":memory:")
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/gfw_live_eval.json"))
    args = parser.parse_args()

    snapshots: Dict[str, Dict[str, Any]] = {}
    if args.fetch:
        token = resolve_gfw_token(Path.cwd())
        if not token:
            raise SystemExit("GFW_API_TOKEN not found in environment or .env")
        args.input_dir.mkdir(parents=True, exist_ok=True)
        for name, bbox in DEFAULT_THEATRES.items():
            snap = fetch_gfw_port_activity(
                bbox,
                token,
                days_back=args.days_back,
                limit_per_layer=args.limit_per_layer,
                timeout_sec=35,
            )
            (args.input_dir / f"{name}.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")
            snapshots[name] = snap
    else:
        for path in sorted(args.input_dir.glob("*.json")):
            snapshots[path.stem] = json.loads(path.read_text(encoding="utf-8"))

    if not snapshots:
        raise SystemExit(f"No GFW snapshots found in {args.input_dir}. Run with --fetch first.")

    report = evaluate_gfw_snapshots(snapshots, db_path=args.db)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "ingested_event_rows": report["ingested_event_rows"],
        "unique_vessels": report["unique_vessels"],
        "api_totals_across_theatres": report["api_totals_across_theatres"],
        "severity_counts": report["severity_counts"],
        "store_metrics": report["store_metrics"],
        "out": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
