"""Schema and logic tests for real-data evaluation adapters (v4.0 readiness).

Uses minimal synthetic test fixtures strictly to verify CSV parsing, metric
calculation, and failure-case reporting — NOT reported as real benchmarks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.eval_external_sar import evaluate_manifest_csv, evaluate_predictions
from scripts.eval_real_ais import evaluate_ais_csv


def test_eval_real_ais_csv_adapter(tmp_path: Path):
    csv_p = tmp_path / "ais_sample.csv"
    csv_p.write_text(
        "MMSI,BaseDateTime,LAT,LON,SOG,COG\n"
        "419000111,2026-01-10T00:00:00,18.9000,72.7000,0.4,120.0\n"
        "419000111,2026-01-10T00:20:00,18.9002,72.7002,0.5,122.0\n"
        "419000111,2026-01-10T01:10:00,18.9004,72.7003,0.4,118.0\n"
        "419000222,2026-01-10T00:00:00,18.5000,72.2000,12.0,90.0\n"
        "419000222,2026-01-10T00:10:00,18.5000,72.2300,12.0,90.0\n",
        encoding="utf-8",
    )
    zone = [(18.85, 72.65), (18.85, 72.75), (18.95, 72.75), (18.95, 72.65)]
    res = evaluate_ais_csv(csv_p, gap_threshold_min=30.0, zone_polygon=zone, zone_name="Test Buffer")

    assert res["rows_parsed"] == 5
    assert res["unique_vessels"] == 2
    assert res["vessels_with_ais_gap"] == 1
    assert res["sqlite_rows_inserted"] == 5
    top = res["top_10_voi"][0]
    assert top["vessel_id"] == "419000111"
    assert "dark_vessel" in top["anomalies"]
    assert "loitering" in top["anomalies"]
    assert "boundary_crossing" in top["anomalies"]


def test_eval_external_sar_manifest_and_failures(tmp_path: Path):
    res = evaluate_predictions(
        labels=np.array([1, 1, 0, 0, 1, 0]),
        scores=np.array([0.92, 0.31, 0.78, 0.12, 0.85, 0.08]),
        ids=["c1", "c2", "c3", "c4", "c5", "c6"],
        threshold=0.5,
    )
    assert res["n_samples"] == 6
    assert res["fp_count"] == 1 and res["top_false_positives"][0]["id"] == "c3"
    assert res["fn_count"] == 1 and res["top_false_negatives"][0]["id"] == "c2"
    assert res["roc_auc"] is not None

    m_csv = tmp_path / "ext_sar.csv"
    m_csv.write_text(
        "id,label,score\nchip_1,1,0.95\nchip_2,0,0.10\nchip_3,0,0.70\n",
        encoding="utf-8",
    )
    m_res = evaluate_manifest_csv(m_csv, threshold=0.5)
    assert m_res["fp_count"] == 1
    assert m_res["fn_count"] == 0
