from __future__ import annotations

import numpy as np

from src.data.synthetic import make_synthetic_maritime_scene
from src.radar.cfar import detect_sar_dark_spots
from src.spectral.anomaly import (
    ace_target_detector,
    evaluate_anomaly_roc,
    fuse_sar_spectral_alerts,
    rx_anomaly_detector,
    spectral_reconstruction_anomaly,
)
from src.spectral.spectroscopy import (
    adaptive_local_destripe,
    compute_continuum_removed_cube,
    compute_marine_spectral_indices,
    continuum_removal_1d,
)
from src.spectral.unmixing import fcls_unmix, train_and_evaluate_unmixing, vca_endmembers


def test_adaptive_destriping_and_continuum_removal():
    scene = make_synthetic_maritime_scene(h_ocm=30, w_ocm=30, scale_factor=4, n_bands=13, seed=42)
    striped = scene.ocm_rrs.copy()
    striped[:, :, 10] *= 1.15  # Inject 15% pushbroom column stripe
    destriped = adaptive_local_destripe(striped, window=11, stripe_threshold=0.02)
    assert destriped.shape == striped.shape

    spec = np.array([0.01, 0.008, 0.004, 0.009, 0.012], dtype=np.float32)
    wl = np.array([412.0, 443.0, 490.0, 555.0, 620.0], dtype=np.float32)
    cr = continuum_removal_1d(spec, wl)
    assert cr[0] == 1.0 and cr[-1] == 1.0
    assert cr[2] < 0.6  # Deep absorption dip at 490 nm

    cr_cube, max_depth, center_nm = compute_continuum_removed_cube(destriped, scene.ocm_wavelengths_nm, scene.ocean_mask_ocm)
    assert cr_cube.shape == destriped.shape
    assert np.nanmax(max_depth) > 0.0
    assert np.nanmin(center_nm) >= 412.0

    indices = compute_marine_spectral_indices(destriped, scene.ocm_wavelengths_nm, scene.ocean_mask_ocm)
    assert set(indices.keys()) == {"flh", "trichodesmium_idx", "turbidity_ratio", "oc4_log_ratio"}


def test_vca_fcls_and_physics_unmixing_ae_constraints():
    scene = make_synthetic_maritime_scene(h_ocm=32, w_ocm=32, scale_factor=4, n_bands=13, seed=42)
    valid = scene.ocean_mask_ocm & np.all(np.isfinite(scene.ocm_rrs), axis=0)
    Y = scene.ocm_rrs[:, valid]
    E, _ = vca_endmembers(Y, p=4, seed=42)
    A = fcls_unmix(Y, E)
    assert A.shape == (4, Y.shape[1])
    assert np.all(A >= -1e-6)
    assert np.allclose(np.sum(A, axis=0), 1.0, atol=1e-4)

    res = train_and_evaluate_unmixing(
        scene.ocm_rrs,
        scene.ocean_mask_ocm,
        scene.split_map_ocm,
        scene.ocm_chl,
        scene.ocm_tsm,
        n_endmembers=4,
        epochs=15,
        seed=42,
    )
    abund_ae = res["abund_map_ae"][:, valid]
    assert np.all(abund_ae >= 0.0)
    assert np.allclose(np.sum(abund_ae, axis=0), 1.0, atol=1e-4)
    # Positive correlation with CHL/TSM ground truth
    assert abs(res["physics_ae_metrics"]["chl_corr"]["pearson_r"]) > 0.3
    assert abs(res["physics_ae_metrics"]["tsm_corr"]["pearson_r"]) > 0.4


def test_rx_ace_and_multimodal_slick_gate():
    scene = make_synthetic_maritime_scene(h_ocm=36, w_ocm=36, scale_factor=6, n_bands=13, seed=42)
    rx_map = rx_anomaly_detector(scene.ocm_rrs, scene.ocean_mask_ocm)
    valid = scene.ocean_mask_ocm & np.isfinite(rx_map)
    assert np.nanmin(rx_map[valid]) >= 0.0

    # Target spectrum from slick center
    sr, sc = scene.metadata["slick_rc"]
    target_spec = scene.ocm_rrs[:, sr // 6, sc // 6]
    ace_map = ace_target_detector(scene.ocm_rrs, target_spec, scene.ocean_mask_ocm)
    assert 0.0 <= float(np.nanmin(ace_map[valid])) <= float(np.nanmax(ace_map[valid])) <= 1.0

    unmix_res = train_and_evaluate_unmixing(
        scene.ocm_rrs, scene.ocean_mask_ocm, scene.split_map_ocm, scene.ocm_chl, scene.ocm_tsm, epochs=10, seed=42
    )
    recon_anom = spectral_reconstruction_anomaly(scene.ocm_rrs, unmix_res["recon_map_ae"], scene.ocean_mask_ocm)
    roc_metrics = evaluate_anomaly_roc(rx_map, recon_anom, ace_map, scene.ocean_mask_ocm)
    assert roc_metrics["rx_auc"] > 0.8

    slicks, _ = detect_sar_dark_spots(
        scene.sar_hh_db, scene.ocean_mask_sar, scene.sar_transform, scene.utm_epsg, gsd_m=scene.sar_gsd_m, drop_db=2.5, min_area_km2=0.04
    )
    indices = compute_marine_spectral_indices(scene.ocm_rrs, scene.ocm_wavelengths_nm, scene.ocean_mask_ocm)
    fused, counts = fuse_sar_spectral_alerts(
        slicks, scene.ocm_transform, indices["flh"], scene.ocm_chl, rx_map, scene.ocean_mask_ocm
    )
    assert len(fused) == len(slicks)
    assert sum(v for k, v in counts.items() if k != "total_sar_dark_spots") == len(slicks)
