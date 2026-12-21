from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.cue.tip_and_cue import generate_liss4_cues
from src.data.bhoonidhi import select_best_granule_pair
from src.data.port_resolver import (
    build_seaward_bbox,
    classify_indian_coast,
    compute_utm_epsg,
    list_registered_ports,
    resolve_port_aoi,
)
from src.deploy.cpp_bridge import benchmark_cpp_vs_python, run_cpp_onnx
from src.models.spectral_transformer import (
    MaritimeSpectralTransformer,
    SpectralTransformerTrainer,
    derive_maritime_regime_labels,
    extract_ocm_patches,
    normalize_rrs_physics_invariant,
)
from src.radar.tracking import (
    associate_multi_epoch_vessels,
    detect_ais_spoofing,
    detect_sts_transfers,
    load_ais_tracks,
)
from src.viz.tactical_map import export_port_tactical_outputs
from src.models.calibration import BiomeAdaptiveNormalizer, TemperatureScaler, compute_ece


def test_port_resolver_east_west_civil_military():
    ports = list_registered_ports()
    coasts = {p.coast for p in ports}
    types = {p.port_type for p in ports}
    assert {"west", "east", "island"}.issubset(coasts)
    assert {"civil", "military", "civil_military"}.issubset(types)

    vizag = resolve_port_aoi("Vizag", allow_nominatim=False)
    assert vizag.slug == "visakhapatnam"
    assert vizag.coast == "east"
    assert vizag.utm_epsg == 32644

    karwar = resolve_port_aoi("INS Kadamba", allow_nominatim=False)
    assert karwar.slug == "karwar"
    assert karwar.coast == "west"
    assert karwar.port_type == "military"

    # Verify seaward shift pushes West Coast westward and East Coast eastward
    wb = build_seaward_bbox(72.83, 18.95, coast="west")
    eb = build_seaward_bbox(83.30, 17.69, coast="east")
    assert (wb[0] + wb[2]) / 2.0 < 72.83
    assert (eb[0] + eb[2]) / 2.0 > 83.30
    assert compute_utm_epsg(83.30, 17.69) == 32644

    # Inland city (Nagpur) must be rejected cleanly
    with pytest.raises(ValueError, match="maritime/coastal"):
        classify_indian_coast(79.088, 21.145)


def test_bhoonidhi_granule_pair_ranker_and_graceful_fallback():
    bbox = (83.05, 17.20, 84.00, 18.10)
    sar = [
        {"id": "SAR_OLD", "collection": "EOS-04_SAR-MRS_L2B", "bbox": list(bbox), "properties": {"datetime": "2025-01-01T00:00:00Z"}},
        {"id": "SAR_CLOSE", "collection": "EOS-04_SAR-MRS_L2B", "bbox": list(bbox), "properties": {"datetime": "2025-04-10T00:00:00Z"}},
    ]
    rrs = [
        {"id": "E06_OCM_LAC_12APR2025_RRS", "collection": "EOS-06_OCM-LAC_L2C-RRS", "bbox": list(bbox), "properties": {"datetime": "2025-04-12T00:00:00Z"}},
    ]
    chl = [
        {"id": "E06_OCM_LAC_12APR2025_CHL", "collection": "EOS-06_OCM-LAC_L2C-CHL", "bbox": list(bbox), "properties": {"datetime": "2025-04-12T00:00:00Z"}},
    ]
    tsm = [
        {"id": "E06_OCM_LAC_12APR2025_TSM", "collection": "EOS-06_OCM-LAC_L2C-TSM", "bbox": list(bbox), "properties": {"datetime": "2025-04-12T00:00:00Z"}},
    ]
    res = select_best_granule_pair(sar, rrs, chl, tsm, target_bbox=bbox)
    assert res["mode"] == "dual_sensor"
    assert res["granules"]["sar"]["id"] == "SAR_CLOSE"
    assert res["temporal_gap_days"] == 2.0

    # Graceful SAR-only fallback
    sar_only = select_best_granule_pair(sar, [], [], [], target_bbox=bbox)
    assert sar_only["mode"] == "sar_only"


def test_joseph_kalman_spoofing_sts_and_multi_epoch(tmp_path: Path):
    # Write a real CSV AIS track with 1 normal vessel and 1 teleporting spoof vessel
    ais_csv = tmp_path / "ais.csv"
    ais_csv.write_text(
        "mmsi,timestamp_s,x_m,y_m,sog_knots,cog_deg\n"
        "419000001,0,300000,2000000,10,90\n"
        "419000001,120,300617,2000000,10,90\n"
        "419000001,240,301234,2000000,10,90\n"
        "419999999,0,310000,2010000,10,0\n"
        "419999999,120,325000,2010000,10,0\n",
        encoding="utf-8",
    )
    pings = load_ais_tracks(ais_csv, utm_epsg=32643)
    res = detect_ais_spoofing(pings)
    assert res["psd_failures"] == 0
    assert res["n_spoof_alerts"] == 1
    assert res["spoof_alerts"][0]["mmsi"] == "419999999"

    # STS offshore transfer detection: 2 hulls 180 m apart, > 3 km offshore, 1 dark
    vessels = [
        {"x_m": 300000.0, "y_m": 2000000.0, "is_dark": True, "sog_knots": 1.0, "offshore_m": 8000.0, "peak_snr_db": 9.0},
        {"x_m": 300180.0, "y_m": 2000000.0, "is_dark": False, "sog_knots": 1.2, "offshore_m": 8100.0, "peak_snr_db": 8.0},
        {"x_m": 305000.0, "y_m": 2005000.0, "is_dark": False, "sog_knots": 14.0, "offshore_m": 9000.0, "peak_snr_db": 7.0},
    ]
    sts = detect_sts_transfers(vessels)
    assert len(sts) == 1
    assert sts[0]["separation_m"] == 180.0
    assert sts[0]["dark_count"] == 1

    # Multi-epoch Kalman + Hungarian association
    ep2 = [
        {"x_m": 300020.0, "y_m": 2000010.0},
        {"x_m": 305010.0, "y_m": 2005010.0},
    ]
    assoc = associate_multi_epoch_vessels(vessels[:1] + vessels[2:], ep2, dt_sec=60.0)
    assert assoc["n_matched"] == 2


def test_cross_biome_physics_invariant_spectral_normalization():
    # Two scenes with identical physical pixel at (10,10) but wildly different scene backgrounds
    rng = np.random.default_rng(7)
    cube_case2 = rng.uniform(0.010, 0.025, size=(10, 20, 20)).astype(np.float32)  # turbid shelf
    cube_case1 = rng.uniform(0.0005, 0.002, size=(10, 20, 20)).astype(np.float32)  # clear oligotrophic
    target_spec = np.linspace(0.008, 0.002, 10, dtype=np.float32)
    cube_case2[:, 10, 10] = target_spec
    cube_case1[:, 10, 10] = target_spec

    n2 = normalize_rrs_physics_invariant(cube_case2)
    n1 = normalize_rrs_physics_invariant(cube_case1)
    # Identical physical reflectance MUST map to identical normalized vector across biomes
    assert np.allclose(n2[:, 10, 10], n1[:, 10, 10], atol=1e-6)


def test_cpp17_cfar_hungarian_and_onnx_parity(tmp_path: Path):
    bin_path = Path(__file__).resolve().parents[1] / "cpp" / "build" / "radar_hsi_engine"
    if not bin_path.exists():
        pytest.skip("C++17 binary not built")

    rng = np.random.default_rng(42)
    img = rng.normal(-20.0, 1.0, size=(256, 256)).astype(np.float32)
    img[128, 128] = -2.0
    mask = np.ones((256, 256), dtype=bool)
    cost = rng.uniform(10.0, 2000.0, size=(40, 40))

    bench = benchmark_cpp_vs_python(img, mask, cost, guard_px=4, bg_px=12, pfa_sigma=4.5, binary_path=bin_path)
    assert bench["cfar_interior_max_z_diff"] < 1e-4
    assert bench["cfar_interior_trigger_match_pct"] == 100.0
    assert bench["hungarian_cost_diff"] < 1e-9

    # Native C++17 ONNX parity against PyTorch (skip cleanly if C++ binary built without ORT headers)
    import json as _json, subprocess as _sp
    st = _sp.run([str(bin_path), "--self-test"], capture_output=True, text=True, check=True)
    if not _json.loads(st.stdout.strip()).get("ort_enabled", False):
        pytest.skip("CFAR + Hungarian C++17 parity passed; C++ binary built without ONNX Runtime headers")
    model = MaritimeSpectralTransformer(n_bands=10, patch_size=5, num_classes=4, d_model=48, nhead=4).eval()
    x = rng.standard_normal((4, 10, 5, 5)).astype(np.float32)
    onnx_p = tmp_path / "spec.onnx"
    torch.onnx.export(
        model,
        torch.from_numpy(x),
        str(onnx_p),
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )
    with torch.no_grad():
        y_pt = model(torch.from_numpy(x)).numpy()
    y_cpp, meta = run_cpp_onnx(onnx_p, x, runs=3, binary_path=bin_path)
    assert np.max(np.abs(y_pt - y_cpp)) < 1e-4
    assert meta["fps"] > 0


def test_liss4_tip_and_cue_and_tactical_map_export(tmp_path: Path):
    dark = [{"x_m": 300000.0, "y_m": 2000000.0, "peak_snr_db": 10.5}]
    sts = [{"x_m": 310000.0, "y_m": 2010000.0, "separation_m": 160.0, "dark_count": 1, "peak_snr_db": 9.0}]
    slicks = [{"x_m": 320000.0, "y_m": 2020000.0, "area_km2": 0.45}]

    cue_res = generate_liss4_cues(dark, sts, slicks, ocean_area_km2=2500.0, utm_epsg=32643)
    assert cue_res["n_cues"] == 3
    assert cue_res["area_savings_all_pct"] > 95.0
    assert cue_res["cues"][0]["primary_kind"] == "sts_transfer"

    port = resolve_port_aoi("Visakhapatnam", allow_nominatim=False)
    paths = export_port_tactical_outputs(
        port_meta=port.to_dict(),
        utm_epsg=port.utm_epsg,
        verified_vessels=dark,
        dark_vessels=dark,
        spoof_alerts=[],
        sts_clusters=sts,
        verified_slicks=slicks,
        cue_res=cue_res,
        metrics={"sensor_mode": "dual_sensor", "kalman_psd_failures": 0},
        out_dir=tmp_path / "vizag",
    )
    assert paths["tactical_map"].exists()
    assert "RADAR-HSI v2.0" in paths["tactical_map"].read_text(encoding="utf-8")
    assert paths["maritime_brief"].exists()
    assert paths["geojson_liss4_cues"].exists()


def test_dashboard_command_center_api():
    from fastapi.testclient import TestClient
    from src.viz.dashboard import create_dashboard_app

    app = create_dashboard_app("configs/default.yaml")
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "RADAR-HSI v2.0" in r_home.text

    r_ports = client.get("/api/ports")
    assert r_ports.status_code == 200
    ports = r_ports.json()["ports"]
    assert len(ports) == 8
    assert any(p["slug"] == "visakhapatnam" for p in ports)

    # Verify dry-run execution over API for an East Coast port
    r_run = client.post("/api/run", json={"city": "Visakhapatnam", "dry_run": True, "allow_nominatim": False})
    assert r_run.status_code == 200
    body = r_run.json()
    assert body["slug"] == "visakhapatnam"
    assert "metrics" in body and "layers" in body

    r_ais = client.get("/api/live-ais")
    assert r_ais.status_code == 200
    assert "layers" in r_ais.json()


def test_live_ais_stream_manager_kalman_spoof_sts_and_sqlite(tmp_path: Path):
    from src.radar.live_ais import LiveAISStreamManager

    mgr = LiveAISStreamManager(api_key=None, db_path=tmp_path / "ais.sqlite")
    t0 = 1700000000.0
    # Vessel A: normal motion
    mgr.ingest_message(
        {"MessageType": "PositionReport", "MetaData": {"MMSI": 419001, "ShipName": "MV_VIZAG"},
         "Message": {"PositionReport": {"Latitude": 17.65, "Longitude": 83.40, "Sog": 1.2, "Cog": 90.0}}},
        now_ts=t0,
    )
    # Vessel B: 120 m away, loitering -> triggers live STS proximity alert
    mgr.ingest_message(
        {"MessageType": "PositionReport", "MetaData": {"MMSI": 419002, "ShipName": "MT_SHADOW"},
         "Message": {"PositionReport": {"Latitude": 17.651, "Longitude": 83.40, "Sog": 0.5, "Cog": 90.0}}},
        now_ts=t0 + 10.0,
    )
    # Vessel B teleports 30 km in 60s -> triggers live Joseph-form Kalman spoof alert
    mgr.ingest_message(
        {"MessageType": "PositionReport", "MetaData": {"MMSI": 419002, "ShipName": "MT_SHADOW"},
         "Message": {"PositionReport": {"Latitude": 17.95, "Longitude": 83.40, "Sog": 10.0, "Cog": 0.0}}},
        now_ts=t0 + 70.0,
    )

    snap = mgr.get_snapshot(max_age_sec=1e12)
    assert snap["active_vessels"] == 2
    assert snap["live_spoof_count"] == 1
    assert snap["kalman_psd_failures"] == 0

    # Verify UTC overpass ring-buffer query
    hits = mgr.query_ais_at_utc((83.0, 17.0, 84.0, 18.5), target_utc_ts=t0 + 5.0, window_sec=120.0)
    assert len(hits) == 2


def test_production_health_metrics_async_jobs_and_eviction(tmp_path: Path):
    import time
    from fastapi.testclient import TestClient
    from src.deploy.production import evict_raw_port_scratch
    from src.viz.dashboard import create_dashboard_app

    app = create_dashboard_app("configs/default.yaml")
    client = TestClient(app)

    assert client.get("/healthz").json()["status"] == "ok"
    r_ready = client.get("/readyz")
    assert r_ready.status_code == 200 and r_ready.json()["ready"] is True

    r_met = client.get("/metrics")
    assert r_met.status_code == 200
    assert "radar_hsi_ports_cached" in r_met.text

    # Async non-blocking job submission + completion polling
    r_job = client.post("/api/jobs/run", json={"city": "Paradip", "dry_run": True, "allow_nominatim": False})
    assert r_job.status_code == 200
    job_id = r_job.json()["job_id"]

    status = "queued"
    for _ in range(40):
        st = client.get(f"/api/jobs/{job_id}").json()
        status = st["status"]
        if status in ("succeeded", "failed"):
            break
        time.sleep(0.25)
    assert status == "succeeded"

    # Stateless crop-and-evict storage cleanup test
    fake_cfg = {
        "_project_root": str(tmp_path),
        "paths": {"data_raw": "data/raw", "data_processed": "data/processed"},
    }
    raw_p = tmp_path / "data" / "raw" / "test_port"
    raw_p.mkdir(parents=True)
    (raw_p / "big.zip").write_bytes(b"0" * 1024 * 1024)
    ev = evict_raw_port_scratch(fake_cfg, "test_port")
    assert ev["freed_mb"] >= 0.99
    assert not raw_p.exists()


def test_calibration_ece_and_biome_adaptation():
    rng = np.random.default_rng(42)
    # Overconfident logits on 400 samples
    labels = rng.integers(0, 2, size=400)
    raw_logits = np.zeros((400, 2), dtype=np.float32)
    for i, y in enumerate(labels):
        flip = rng.random() < 0.12
        pred = 1 - y if flip else y
        raw_logits[i, pred] = 3.8
        raw_logits[i, 1 - pred] = -3.8

    probs_before = torch.softmax(torch.tensor(raw_logits), dim=1).numpy()
    rep_before = compute_ece(probs_before, labels)

    scaler = TemperatureScaler(init_temp=1.0)
    temp = scaler.fit(raw_logits[:200], labels[:200])
    assert temp > 1.0
    probs_after = torch.softmax(scaler(torch.tensor(raw_logits[200:])), dim=1).detach().numpy()
    rep_after = compute_ece(probs_after, labels[200:])
    assert rep_after.ece < rep_before.ece
    assert abs(rep_after.accuracy - rep_before.accuracy) < 0.05

    # Cross-biome spectral alignment (turbid -> oligotrophic shift)
    x_src = rng.normal(loc=0.5, scale=0.2, size=(120, 10, 5, 5)).astype(np.float32)
    x_tgt = (x_src * 0.65 + 1.8).astype(np.float32)
    norm = BiomeAdaptiveNormalizer().fit_source(x_src)
    x_aligned = norm.adapt_target(x_tgt)
    assert np.allclose(np.median(x_aligned, axis=(0, 2, 3)), np.median(x_src, axis=(0, 2, 3)), atol=0.05)
