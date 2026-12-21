"""Tests for RADAR-HSI v3.0 VOI triage, behaviour anomalies, and track store."""

from __future__ import annotations

from src.radar.voi_engine import (
    MaritimeTrackStore,
    TrackPoint,
    VesselRecord,
    benchmark_track_store,
    detect_boundary_crossings,
    detect_loitering,
    rank_vessels_of_interest,
)


def test_loitering_detection():
    # Slow vessel loitering within ~150 m for 45 minutes
    pts = [
        TrackPoint(t_sec=0.0, lat=18.9000, lon=72.7000, speed_kn=0.4),
        TrackPoint(t_sec=900.0, lat=18.9005, lon=72.7003, speed_kn=0.8),
        TrackPoint(t_sec=1800.0, lat=18.9002, lon=72.7006, speed_kn=0.6),
        TrackPoint(t_sec=2700.0, lat=18.9004, lon=72.7001, speed_kn=0.5),
    ]
    flagged, msg = detect_loitering(pts)
    assert flagged is True
    assert msg is not None and "Loitering" in msg

    # Fast transiting vessel should NOT trigger loitering
    fast = [
        TrackPoint(t_sec=0.0, lat=18.90, lon=72.70, speed_kn=12.0),
        TrackPoint(t_sec=3600.0, lat=19.10, lon=72.70, speed_kn=13.0),
    ]
    flagged_fast, _ = detect_loitering(fast)
    assert flagged_fast is False


def test_boundary_crossing_and_voi_ranking():
    zone = [(18.80, 72.60), (18.80, 72.80), (19.00, 72.80), (19.00, 72.60)]
    entering = [
        TrackPoint(t_sec=0.0, lat=18.75, lon=72.70, speed_kn=1.0),
        TrackPoint(t_sec=1200.0, lat=18.85, lon=72.70, speed_kn=0.9),
        TrackPoint(t_sec=2400.0, lat=18.8502, lon=72.7002, speed_kn=0.6),
    ]
    crossed, c_msg = detect_boundary_crossings(entering, zone, zone_name="IMBL 12 nm buffer")
    assert crossed is True
    assert c_msg is not None and "entry event" in c_msg

    vessels = [
        VesselRecord(vessel_id="NOMINAL-1", points=[TrackPoint(t_sec=0.0, lat=18.2, lon=71.9, speed_kn=11.0)]),
        VesselRecord(
            vessel_id="VOI-ALPHA",
            points=entering,
            is_dark=True,
            dark_duration_min=42.0,
            ais_spoof_flag=True,
            sts_partner_id="VOI-BETA",
            sar_length_m=145.0,
        ),
        VesselRecord(vessel_id="VOI-BETA", points=[TrackPoint(t_sec=0.0, lat=18.85, lon=72.70, speed_kn=0.5)], is_dark=True),
    ]

    ranked = rank_vessels_of_interest(vessels, restricted_zones={"IMBL 12 nm buffer": zone})
    assert ranked[0].vessel_id == "VOI-ALPHA"
    assert ranked[0].severity == "CRITICAL"
    assert ranked[0].risk_score >= 70.0
    assert "dark_vessel" in ranked[0].anomalies
    assert "ais_spoof" in ranked[0].anomalies
    assert "boundary_crossing" in ranked[0].anomalies
    assert len(ranked[0].evidence) >= 4
    assert ranked[-1].vessel_id == "NOMINAL-1"
    assert ranked[-1].severity == "LOW"


def test_sqlite_track_store_and_scale():
    stats = benchmark_track_store(n_tracks=20_000)
    assert stats["n_tracks"] == 20_000
    assert stats["top_voi_returned"] == 40
    assert stats["top_voi_query_ms"] < 250.0

    store = MaritimeTrackStore()
    store.bulk_insert([("TEST-1", 100.0, 18.9, 72.7, 0.5, 90.0, 1, '["dark_vessel"]')])
    rows = store.query_top_voi(min_risk=80.0, limit=5)
    assert len(rows) == 1 and rows[0]["vessel_id"] == "TEST-1"
    store.close()
