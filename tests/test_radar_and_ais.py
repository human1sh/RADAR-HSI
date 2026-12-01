from __future__ import annotations

import numpy as np

from src.config import set_seed
from src.data.synthetic import make_synthetic_maritime_scene
from src.radar.ais_fusion import (
    correlate_sar_with_ais,
    run_dark_vessel_benchmark,
    sar_azimuth_doppler_shift_m,
)
from src.radar.cfar import detect_sar_dark_spots, dual_pol_cfar_detect
from src.radar.vessel_cnn import DualPolVesselCNN, VesselCNNTrainer, build_vessel_chip_dataset


def test_dual_pol_ca_and_os_cfar_detect_vessels():
    scene = make_synthetic_maritime_scene(h_ocm=40, w_ocm=40, scale_factor=6, seed=42)
    ca_dets, _ = dual_pol_cfar_detect(
        scene.sar_hh_db,
        scene.sar_hv_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=scene.sar_gsd_m,
        mode="ca_cfar",
        split_map=scene.split_map_sar,
    )
    os_dets, _ = dual_pol_cfar_detect(
        scene.sar_hh_db,
        scene.sar_hv_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=scene.sar_gsd_m,
        mode="os_cfar",
        split_map=scene.split_map_sar,
    )
    assert len(ca_dets) >= 8
    assert len(os_dets) >= 8
    assert all("lon" in d and "lat" in d and d["length_m"] > 0 for d in os_dets)


def test_bragg_wind_calm_gate_separates_slick_from_calm():
    scene = make_synthetic_maritime_scene(h_ocm=40, w_ocm=40, scale_factor=6, seed=42)
    slicks, _ = detect_sar_dark_spots(
        scene.sar_hh_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=scene.sar_gsd_m,
        drop_db=2.5,
        min_area_km2=0.04,
        bragg_wind_calm_db=-17.5,
    )
    assert len(slicks) >= 1
    statuses = {s["wind_gate_status"] for s in slicks}
    assert statuses.issubset({"SLICK_CANDIDATE", "LOW_WIND_LOOKALIKE"})


def test_vessel_cnn_fit_eval_save_load(tmp_path):
    set_seed(42)
    scene = make_synthetic_maritime_scene(h_ocm=40, w_ocm=40, scale_factor=6, seed=42)
    os_dets, _ = dual_pol_cfar_detect(
        scene.sar_hh_db,
        scene.sar_hv_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=scene.sar_gsd_m,
        mode="os_cfar",
        split_map=scene.split_map_sar,
    )
    chips = build_vessel_chip_dataset(
        scene.sar_hh_db, scene.sar_hv_db, scene.ocean_mask_sar, scene.split_map_sar, os_dets, chip_size=21
    )
    X_tr, y_tr = chips["train"]
    X_te, y_te = chips["test"]
    assert X_tr.shape[1:] == (2, 21, 21)
    assert len(X_tr) > 0 and len(X_te) > 0

    trainer = VesselCNNTrainer(DualPolVesselCNN(in_channels=2, chip_size=21), lr=2e-3)
    trainer.fit(X_tr, y_tr, epochs=12, batch_size=16)
    metrics = trainer.evaluate(X_te, y_te)
    assert metrics["f1"] > 0.70

    ckpt = trainer.save(tmp_path / "vessel_cnn.pt")
    loaded = VesselCNNTrainer.load(ckpt)
    assert np.allclose(trainer.predict_proba(X_te), loaded.predict_proba(X_te))


def test_doppler_ais_matching_beats_uncompensated():
    shift = sar_azimuth_doppler_shift_m(10.0, slant_range_m=630_000.0, sat_speed_ms=7_550.0)
    assert 700.0 < shift < 950.0

    scene = make_synthetic_maritime_scene(h_ocm=40, w_ocm=40, scale_factor=6, seed=42)
    os_dets, _ = dual_pol_cfar_detect(
        scene.sar_hh_db,
        scene.sar_hv_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=scene.sar_gsd_m,
        mode="os_cfar",
        split_map=scene.split_map_sar,
    )
    res = run_dark_vessel_benchmark(os_dets, max_match_dist_m=1500.0, seed=42)
    assert res["doppler_hungarian"]["dark_f1"] >= res["naive_uncompensated"]["dark_f1"]
    assert res["doppler_hungarian"]["false_dark_rate"] <= res["naive_uncompensated"]["false_dark_rate"]
