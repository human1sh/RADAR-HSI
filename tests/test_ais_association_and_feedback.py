"""Unit tests for 4-state AIS association, block-local CFAR, CoT XML, and DISMISS_FA loop."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.fusion.store import FusionStore
from src.fusion.tasking_packet import MAX_PACKET_BYTES, build_tasking_packet, to_cot_xml
from src.radar.ais_association import (
    STATE_AIS_ONLY,
    STATE_AMBIGUOUS,
    STATE_MATCHED,
    STATE_UNMATCHED_SAR,
    associate_sar_and_ais,
)
from src.radar.cfar import block_local_trimmed_mad_cfar


def test_four_state_ais_association_and_qa() -> None:
    t_sar = 1000.0
    sar_dets = [
        {"id": "S1", "lat": 18.000, "lon": 72.000, "pos_sigma_m": 80.0},   # unique match
        {"id": "S2", "lat": 18.200, "lon": 72.200, "pos_sigma_m": 80.0},   # unmatched SAR
        {"id": "S3", "lat": 18.400, "lon": 72.400, "pos_sigma_m": 80.0},   # ambiguous (2 AIS)
    ]
    ais_reps = [
        # Unique match + stale + duplicate for same MMSI
        {"mmsi": "111", "lat": 18.001, "lon": 72.000, "t_s": 980.0, "sog_kts": 0.0},
        {"mmsi": "111", "lat": 18.050, "lon": 72.050, "t_s": 500.0, "sog_kts": 0.0},  # duplicate (older)
        {"mmsi": "999", "lat": 18.000, "lon": 72.000, "t_s": -5000.0},                # stale -> dropped
        # Ambiguous pair near S3
        {"mmsi": "222", "lat": 18.402, "lon": 72.400, "t_s": 990.0, "sog_kts": 0.0},
        {"mmsi": "333", "lat": 18.398, "lon": 72.400, "t_s": 995.0, "sog_kts": 0.0},
        # AIS-only contact far away
        {"mmsi": "444", "lat": 19.000, "lon": 73.000, "t_s": 990.0, "sog_kts": 0.0},
    ]
    res = associate_sar_and_ais(sar_dets, ais_reps, t_sar)
    assert res["counts"] == {
        STATE_MATCHED: 1,
        STATE_UNMATCHED_SAR: 1,
        STATE_AMBIGUOUS: 1,
        STATE_AIS_ONLY: 1,
    }
    assert res["qa"]["ais_stale_dropped"] == 1
    assert res["qa"]["ais_duplicates_dropped"] == 1
    s3 = next(r for r in res["sar_associations"] if r["sar_id"] == "S3")
    assert abs(sum(c["prob"] for c in s3["candidates"]) - 1.0) < 1e-3


def test_block_local_trimmed_mad_rescues_coastal_hull() -> None:
    rng = np.random.default_rng(42)
    tile = rng.normal(-24.0, 1.0, (256, 256)).astype(np.float32)
    # Bright land block occupying ~45% of tile inflates naive tile-wide MAD
    tile[:, :115] = rng.normal(-8.0, 2.0, (256, 115)).astype(np.float32)
    # Moderate vessel hull in open ocean (z > 5.5 locally, hidden under land-inflated global MAD)
    tile[180, 180] = -14.0
    peaks, _z = block_local_trimmed_mad_cfar(tile, block_size=64, cfar_z=5.5, nms_size=15)
    assert any(abs(int(r) - 180) <= 1 and abs(int(c) - 180) <= 1 for r, c in peaks)


def test_packet_cot_and_dismiss_fa_feedback_loop(tmp_path: Path) -> None:
    pkt = build_tasking_packet(
        packet_id="RHSI-TEST-001",
        lat=18.52,
        lon=72.14,
        t_obs_utc="2026-12-22T06:00:00Z",
        p_vessel=0.82,
        p_vessel_ci95=(0.71, 0.90),
        voi_score=0.84,
        ais_status="DARK_NO_AIS",
        provenance="REAL_XVIEW3_SAR",
        evidence=["Bright dual-pol hull", "No AIS inside uncertainty gate"],
    )
    assert len(json.dumps(pkt).encode("utf-8")) < MAX_PACKET_BYTES
    cot = to_cot_xml(pkt)
    assert "<event" in cot and "RHSI-TEST-001" in cot

    store = FusionStore(tmp_path / "fusion.db")
    store.upsert_contact(pkt)
    store.record_feedback("RHSI-TEST-001", "DISMISS_FA", "Fixed buoy / clutter")
    out_csv = tmp_path / "hard_negs.csv"
    n_exp = store.export_hard_negatives(out_csv)
    assert n_exp == 1
    with out_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1 and rows[0]["packet_id"] == "RHSI-TEST-001"
    store.close()
