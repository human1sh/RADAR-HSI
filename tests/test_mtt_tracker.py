"""Tests for RADAR-HSI Kalman + Hungarian multi-target maritime vessel tracker."""

from __future__ import annotations

import numpy as np

from src.radar.mtt_tracker import MaritimeMTTTracker, simulate_maritime_mtt_benchmark


def test_mtt_benchmark_high_mota_and_idf1() -> None:
    metrics = simulate_maritime_mtt_benchmark(n_vessels=8, n_frames=24, dt=60.0, seed=42)
    assert metrics["mota"] >= 0.85, f"MOTA too low: {metrics}"
    assert metrics["idf1"] >= 0.88, f"IDF1 too low: {metrics}"
    assert metrics["id_switches"] <= 2, f"Too many ID switches: {metrics}"


def test_mtt_coasts_through_missed_detection() -> None:
    tr = MaritimeMTTTracker(dt=60.0, gate_dist_m=1200.0, meas_std_m=30.0, max_misses=3, min_hits=2)
    tr.update(0, np.array([[0.0, 0.0]]))
    out1 = tr.update(1, np.array([[300.0, 0.0]]))
    assert len(out1) == 1
    tid = out1[0]["track_id"]
    # Miss frame 2 -> must coast and preserve track ID
    out2 = tr.update(2, np.empty((0, 2)))
    assert len(out2) == 1 and out2[0]["track_id"] == tid and out2[0]["coasting"] is True
    # Re-acquire frame 3
    out3 = tr.update(3, np.array([[900.0, 0.0]]))
    assert len(out3) == 1 and out3[0]["track_id"] == tid and out3[0]["coasting"] is False
