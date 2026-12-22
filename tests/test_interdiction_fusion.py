"""Unit and API tests for the Space -> Air -> Sea Interdiction Fusion package."""
from __future__ import annotations

import math
from pathlib import Path

from fastapi.testclient import TestClient

from src.fusion.asset_router import (
    lawnmower_baseline,
    load_generic_assets,
    plan_air_scout_route,
    plan_sea_handoff,
)
from src.fusion.corridor_context import annotate_corridors, load_corridors
from src.fusion.dashboard import create_app
from src.fusion.env_context import assess_environment
from src.fusion.store import FusionStore
from src.fusion.tasking_packet import (
    MAX_PACKET_BYTES,
    build_tasking_packet,
    compute_drift_ellipse,
    to_cot_xml,
)


def _sample_packet(
    pid: str = "RH-TEST-001",
    lat: float = 16.4,
    lon: float = 69.0,
    p_vessel: float = 0.80,
    voi: float = 0.85,
    optical: str = "CLOUD_BLOCKED",
    heading_deg: float | None = None,
) -> dict:
    return build_tasking_packet(
        packet_id=pid,
        lat=lat,
        lon=lon,
        t_obs_utc="2026-12-22T02:15:00Z",
        p_vessel=p_vessel,
        p_vessel_ci95=(max(0.0, p_vessel - 0.12), min(1.0, p_vessel + 0.10)),
        voi_score=voi,
        provenance="SIM_SCENARIO",
        ais_status="DARK_GAP_10H",
        sensor_status={"sar": "OK", "optical_liss4": optical, "ais": "OK"},
        dt_hours=3.0,
        heading_deg=heading_deg,
        corridor_flags=["ARABIAN_SEA_SHIPPING_LANE"],
        evidence=["SAR dual-pol CNN p=0.80 (z=5.8)"],
    )


def test_tasking_packet_under_5kb_and_cloud_degradation():
    ok_pkt = _sample_packet(optical="OK")
    cloud_pkt = _sample_packet(optical="CLOUD_BLOCKED")
    assert ok_pkt["packet_size_bytes"] < MAX_PACKET_BYTES
    assert cloud_pkt["packet_size_bytes"] < MAX_PACKET_BYTES
    assert cloud_pkt["schema_version"] == "1.0"
    # Degraded optical widens confidence interval and appends explicit evidence
    ok_width = ok_pkt["contact"]["p_vessel_ci95"][1] - ok_pkt["contact"]["p_vessel_ci95"][0]
    cloud_width = cloud_pkt["contact"]["p_vessel_ci95"][1] - cloud_pkt["contact"]["p_vessel_ci95"][0]
    assert cloud_width > ok_width
    assert any("CLOUD_BLOCKED" in e for e in cloud_pkt["evidence"])
    cot = to_cot_xml(cloud_pkt)
    assert "<event" in cot and "RH-TEST-001" in cot


def test_drift_ellipse_monotonic_and_heading_narrowing():
    d0 = compute_drift_ellipse(16.0, 69.0, dt_hours=0.0, max_speed_kts=14.0)
    d2 = compute_drift_ellipse(16.0, 69.0, dt_hours=2.0, max_speed_kts=14.0)
    d6 = compute_drift_ellipse(16.0, 69.0, dt_hours=6.0, max_speed_kts=14.0)
    assert d0["search_area_km2"] == 0.0
    assert d2["search_area_km2"] < d6["search_area_km2"]
    assert math.isclose(d2["semi_major_km"], d2["semi_minor_km"], rel_tol=1e-4)

    d6_hdg = compute_drift_ellipse(16.0, 69.0, dt_hours=6.0, max_speed_kts=14.0, heading_deg=115.0)
    assert d6_hdg["semi_minor_km"] < d6["semi_minor_km"]
    assert d6_hdg["search_area_km2"] < d6["search_area_km2"]


def test_corridor_context_annotation():
    cfg = load_corridors()
    near_mumbai = annotate_corridors(19.07, 72.80, cfg)
    assert "SUBSEA_CABLE_MUMBAI" in near_mumbai["corridor_flags"]
    assert 1.0 <= near_mumbai["risk_multiplier"] <= 1.5
    offshore = annotate_corridors(16.4, 68.9, cfg)
    assert offshore["beyond_eez_12nm"] is True


def test_air_router_respects_endurance_and_beats_lawnmower():
    assets = load_generic_assets()
    mpa = next(a for a in assets if a.asset_id == "mpa_lr_1")
    surface = [a for a in assets if a.tier == "SEA"]
    interceptors = [a for a in assets if a.tier == "SEA_HANDOFF"]

    packets = [
        _sample_packet(f"RH-T-{i}", lat=13.0 + i * 0.6, lon=68.5 + (i % 3) * 1.1, p_vessel=0.82, voi=0.85)
        for i in range(6)
    ]
    route = plan_air_scout_route(mpa, packets)
    assert route["within_endurance"] is True
    assert route["flight_hours"] <= mpa.usable_endurance_h + 1e-6
    assert len(route["waypoints"]) >= 1

    baseline = lawnmower_baseline((10.0, 63.0, 20.0, 75.0), mpa, sum(p["contact"]["p_vessel"] for p in packets))
    assert route["expected_targets_found"] > baseline["expected_targets_found"]

    handoff = plan_sea_handoff(packets[0], surface, interceptors)
    assert handoff["opv_asset_id"].startswith("opv_")
    assert handoff["eta_hours"] > 0


def test_sqlite_store_roundtrip_and_export(tmp_path: Path):
    db = tmp_path / "fusion.sqlite"
    store = FusionStore(db)
    pkt = _sample_packet("RH-DB-1")
    store.upsert_contact(pkt)
    assert store.get_packet("RH-DB-1") is not None
    store.add_asset_task(task_id="T-1", packet_id="RH-DB-1", asset_id="mpa_lr_1", tier="AIR", packet_bytes=pkt["packet_size_bytes"])
    assert len(store.list_asset_tasks("RH-DB-1")) == 1
    store.record_feedback("RH-DB-1", "DISMISS_FA", "Fixed buoy clutter")
    out_csv = tmp_path / "hard_neg.csv"
    exported = store.export_hard_negatives(out_csv)
    assert exported == 1
    assert "RH-DB-1" in out_csv.read_text(encoding="utf-8")
    store.close()


def test_fastapi_dashboard_endpoints(tmp_path: Path):
    db = tmp_path / "api.sqlite"
    store = FusionStore(db)
    store.upsert_contact(_sample_packet("RH-API-1", heading_deg=110.0))
    store.close()

    client = TestClient(create_app(db_path=db))
    assert client.get("/").status_code == 200
    assert client.get("/api/corridors").status_code == 200
    assert client.get("/api/offline-coastline").status_code == 200
    r_contacts = client.get("/api/contacts?dt_hours=4.0")
    assert r_contacts.status_code == 200
    assert r_contacts.json()["count"] == 1
    r_pkt = client.get("/api/packets/RH-API-1")
    assert r_pkt.status_code == 200
    assert r_pkt.json()["packet_size_bytes"] < MAX_PACKET_BYTES
    assert "<event" in r_pkt.json()["cot_xml"]
    assert client.get("/api/routes?asset_id=mpa_lr_1").status_code == 200
    assert client.post("/api/feedback", json={"packet_id": "RH-API-1", "decision": "ACCEPT_CUE", "note": "ok"}).status_code == 200
    assert client.post("/api/handoff/RH-API-1").status_code == 200
    r_metrics = client.get("/api/metrics")
    assert r_metrics.status_code == 200
    assert r_metrics.json()["feedback_count"] >= 2


def test_env_context_monsoon_and_override():
    monsoon = assess_environment(15.0, 70.0, month=7)
    assert monsoon["optical_liss4_status"] == "CLOUD_BLOCKED"
    assert monsoon["suggested_cfar_z"] > 5.5

    clear = assess_environment(15.0, 70.0, month=12, cloud_cover_override=0.10, wind_kts_override=8.0, wave_height_m_override=0.8)
    assert clear["source"] == "LIVE_OVERRIDE"
    assert clear["optical_liss4_status"] == "OK"
    assert clear["suggested_cfar_z"] == 5.5
