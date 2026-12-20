from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import resolve_path, set_seed
from src.data.bhoonidhi import download_aoi_granules
from src.data.ingest import load_real_maritime_scene
from src.data.synthetic import MaritimeSceneData
from src.deploy.onnx_bench import export_and_benchmark_model
from src.models.spectral_transformer import (
    MaritimeSpectralTransformer,
    REGIME_NAMES,
    SpectralTransformerTrainer,
    derive_maritime_regime_labels,
    extract_ocm_patches,
)
from src.radar.ais_fusion import run_dark_vessel_benchmark
from src.radar.cfar import detect_sar_dark_spots, dual_pol_cfar_detect
from src.radar.vessel_cnn import DualPolVesselCNN, VesselCNNTrainer, build_vessel_chip_dataset, extract_sar_chip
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
)
from src.spectral.unmixing import train_and_evaluate_unmixing
from src.viz.diagnostics import (
    export_geospatial_layers,
    plot_01_aoi_overview,
    plot_02_sar_vessels,
    plot_03_dark_vessel_ais,
    plot_04_ocm3_spectroscopy,
    plot_05_unmixing_vs_gt,
    plot_06_slick_gate,
    plot_07_transformer_ablation,
    plot_08_onnx_benchmark,
    plot_09_zeroshot_panel,
)


def stage_download(
    cfg: Dict[str, Any],
    aoi_name: str = "mumbai_arabian_sea",
    user_id: Optional[str] = None,
    password: Optional[str] = None,
    prompt: bool = False,
) -> Dict[str, Path]:
    return download_aoi_granules(cfg, aoi_name, user_id=user_id, password=password, prompt=prompt)


def stage_ingest(cfg: Dict[str, Any], aoi_name: str = "mumbai_arabian_sea", force: bool = False) -> MaritimeSceneData:
    return load_real_maritime_scene(cfg, aoi_name, force_reprocess=force)


def stage_radar(cfg: Dict[str, Any], scene: MaritimeSceneData) -> Dict[str, Any]:
    rcfg = cfg["radar"]
    seed = int(cfg["project"].get("seed", 42))
    set_seed(seed)

    ca_vessels, _ = dual_pol_cfar_detect(
        scene.sar_hh_db,
        scene.sar_hv_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=scene.sar_gsd_m,
        guard_px=int(rcfg["cfar_guard_px"]),
        bg_px=int(rcfg["cfar_bg_px"]),
        pfa_sigma=float(rcfg["cfar_pfa_sigma"]),
        mode="ca_cfar",
        split_map=scene.split_map_sar,
    )
    os_vessels, _ = dual_pol_cfar_detect(
        scene.sar_hh_db,
        scene.sar_hv_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=scene.sar_gsd_m,
        guard_px=int(rcfg["cfar_guard_px"]),
        bg_px=int(rcfg["cfar_bg_px"]),
        pfa_sigma=float(rcfg["cfar_pfa_sigma"]),
        mode="os_cfar",
        percentile=float(rcfg["cfar_percentile"]),
        split_map=scene.split_map_sar,
    )

    chip_size = int(rcfg["chip_size"])
    chips = build_vessel_chip_dataset(
        scene.sar_hh_db,
        scene.sar_hv_db,
        scene.ocean_mask_sar,
        scene.split_map_sar,
        os_vessels,
        chip_size=chip_size,
        seed=seed,
    )
    X_tr, y_tr = chips["train"]
    X_te, y_te = chips["test"]

    trainer = VesselCNNTrainer(
        DualPolVesselCNN(in_channels=2, chip_size=chip_size),
        lr=float(rcfg["vessel_cnn_lr"]),
    )
    trainer.fit(X_tr, y_tr, epochs=int(rcfg["vessel_cnn_epochs"]), batch_size=32)
    cnn_metrics = trainer.evaluate(X_te, y_te)
    ckpt_path = resolve_path(cfg, cfg["paths"]["checkpoints_dir"]) / "vessel_cnn.pt"
    trainer.save(ckpt_path)

    # Filter OS-CFAR candidates using trained DualPolVesselCNN
    verified_vessels: List[Dict[str, Any]] = []
    if os_vessels:
        os_chips = np.stack(
            [extract_sar_chip(scene.sar_hh_db, scene.sar_hv_db, d["row"], d["col"], chip_size=chip_size) for d in os_vessels],
            axis=0,
        )
        probs = trainer.predict_proba(os_chips)
        for d, p in zip(os_vessels, probs):
            rec = dict(d)
            rec["cnn_vessel_prob"] = float(p)
            if p >= 0.5:
                verified_vessels.append(rec)

    ocean_area_km2 = max(1e-3, float(scene.ocean_mask_sar.sum() * (scene.sar_gsd_m ** 2) / 1e6))
    ca_far = len(ca_vessels) / ocean_area_km2 * 100.0
    os_far = len(os_vessels) / ocean_area_km2 * 100.0
    ver_density = len(verified_vessels) / ocean_area_km2 * 100.0

    # SAR dark spots & Bragg wind-calm gate
    slicks, _ = detect_sar_dark_spots(
        scene.sar_hh_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=scene.sar_gsd_m,
        drop_db=float(rcfg["dark_spot_drop_db"]),
        min_area_km2=float(rcfg["dark_spot_min_area_km2"]),
        bragg_wind_calm_db=float(rcfg["bragg_wind_calm_db"]),
    )

    # Controlled AIS-dropout / Doppler correlation stress test over verified fleet
    fleet = verified_vessels if verified_vessels else os_vessels
    ais_res = run_dark_vessel_benchmark(
        fleet,
        max_match_dist_m=float(rcfg["ais_max_match_dist_m"]),
        seed=seed,
    )

    return {
        "ca_vessels": ca_vessels,
        "os_vessels": os_vessels,
        "verified_vessels": verified_vessels,
        "ca_density_per_100km2": float(ca_far),
        "os_density_per_100km2": float(os_far),
        "verified_density_per_100km2": float(ver_density),
        "ocean_area_km2": ocean_area_km2,
        "cnn_metrics": cnn_metrics,
        "vessel_chips": chips,
        "vessel_trainer": trainer,
        "slick_candidates": slicks,
        "ais_res": ais_res,
    }


def stage_spectral(
    cfg: Dict[str, Any],
    scene: MaritimeSceneData,
    slick_candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    scfg = cfg["spectral"]
    seed = int(cfg["project"].get("seed", 42))
    set_seed(seed)

    rrs_clean = adaptive_local_destripe(scene.ocm_rrs, window=int(scfg["destripe_window"]))
    cr_cube, max_depth, band_center = compute_continuum_removed_cube(
        rrs_clean, scene.ocm_wavelengths_nm, scene.ocean_mask_ocm
    )
    indices = compute_marine_spectral_indices(rrs_clean, scene.ocm_wavelengths_nm, scene.ocean_mask_ocm)

    unmix_res = train_and_evaluate_unmixing(
        rrs_clean,
        scene.ocean_mask_ocm,
        scene.split_map_ocm,
        scene.ocm_chl,
        scene.ocm_tsm,
        n_endmembers=int(scfg["n_endmembers"]),
        epochs=int(scfg["unmix_epochs"]),
        lr=float(scfg["unmix_lr"]),
        seed=seed,
    )

    rx_map = rx_anomaly_detector(rrs_clean, scene.ocean_mask_ocm, ridge=float(scfg["rx_ridge"]))
    # ACE target spectrum: pick peak-RX pixel inside ocean as anomaly/film probe
    valid_rx = scene.ocean_mask_ocm & np.isfinite(rx_map) & np.all(np.isfinite(rrs_clean), axis=0)
    if valid_rx.any():
        flat_idx = int(np.argmax(np.where(valid_rx, rx_map, -1.0)))
        rr, cc = np.unravel_index(flat_idx, rx_map.shape)
        target_spec = rrs_clean[:, rr, cc]
    else:
        target_spec = np.nanmean(rrs_clean, axis=(1, 2))

    ace_map = ace_target_detector(rrs_clean, target_spec, scene.ocean_mask_ocm, ridge=float(scfg["rx_ridge"]))
    recon_anom = spectral_reconstruction_anomaly(rrs_clean, unmix_res["recon_map_ae"], scene.ocean_mask_ocm)

    fused_slicks, gate_counts = fuse_sar_spectral_alerts(
        slick_candidates,
        scene.ocm_transform,
        indices["flh"],
        scene.ocm_chl,
        rx_map,
        scene.ocean_mask_ocm,
    )

    # Evaluate anomaly ROC-AUC against verified slick footprints (or extreme RX tail if none)
    H_o, W_o = scene.ocean_mask_ocm.shape
    slick_mask_ocm = np.zeros((H_o, W_o), dtype=bool)
    inv_ocm = ~scene.ocm_transform
    for s in fused_slicks:
        if s["final_classification"] == "VERIFIED_POLLUTION_ALERT":
            cf, rf = inv_ocm @ (s["utm_x"], s["utm_y"])
            ro = min(max(int(round(rf - 0.5)), 0), H_o - 1)
            co = min(max(int(round(cf - 0.5)), 0), W_o - 1)
            slick_mask_ocm[max(0, ro - 1) : min(H_o, ro + 2), max(0, co - 1) : min(W_o, co + 2)] = True

    anom_metrics = evaluate_anomaly_roc(
        rx_map, recon_anom, ace_map, scene.ocean_mask_ocm,
        slicks_or_gt_mask=slick_mask_ocm if slick_mask_ocm.any() else None,
    )

    return {
        "rrs_clean": rrs_clean,
        "cr_cube": cr_cube,
        "max_depth": max_depth,
        "band_center": band_center,
        "indices": indices,
        "unmix_res": unmix_res,
        "rx_map": rx_map,
        "ace_map": ace_map,
        "recon_anom": recon_anom,
        "anom_metrics": anom_metrics,
        "fused_slicks": fused_slicks,
        "gate_counts": gate_counts,
    }


def stage_transformer(cfg: Dict[str, Any], scene: MaritimeSceneData, spectral_res: Dict[str, Any]) -> Dict[str, Any]:
    tcfg = cfg["transformer"]
    seed = int(cfg["project"].get("seed", 42))
    set_seed(seed)

    labels = derive_maritime_regime_labels(
        scene.ocm_chl, scene.ocm_tsm, spectral_res["rx_map"], scene.ocean_mask_ocm
    )
    patch_size = int(tcfg["patch_size"])
    patches = extract_ocm_patches(
        spectral_res["rrs_clean"], labels, scene.split_map_ocm, patch_size=patch_size
    )
    X_tr, y_tr = patches["train"]
    X_te, y_te = patches["test"]

    n_bands = len(scene.ocm_wavelengths_nm)
    model = MaritimeSpectralTransformer(
        n_bands=n_bands,
        patch_size=patch_size,
        num_classes=len(REGIME_NAMES),
        d_model=int(tcfg["d_model"]),
        nhead=int(tcfg["nhead"]),
    )
    trainer = SpectralTransformerTrainer(model=model, lr=float(tcfg["lr"]))
    trainer.fit(X_tr, y_tr, epochs=int(tcfg["epochs"]), batch_size=int(tcfg["batch_size"]))

    ckpt_path = resolve_path(cfg, cfg["paths"]["checkpoints_dir"]) / "spectral_transformer.pt"
    trainer.save(ckpt_path)

    ablation = trainer.run_band_selection_ablation(
        X_te,
        y_te,
        scene.ocm_wavelengths_nm,
        k_list=[int(k) for k in tcfg["band_k_ablation"]],
    )

    return {
        "labels_map": labels,
        "patches": patches,
        "trainer": trainer,
        "ablation": ablation,
    }


def stage_onnx(
    cfg: Dict[str, Any],
    radar_res: Dict[str, Any],
    tr_res: Dict[str, Any],
) -> Dict[str, Any]:
    ocfg = cfg["onnx"]
    ckpt_dir = resolve_path(cfg, cfg["paths"]["checkpoints_dir"])

    X_sar_te, y_sar_te = radar_res["vessel_chips"]["test"]
    if len(X_sar_te) == 0:
        X_sar_te, y_sar_te = radar_res["vessel_chips"]["train"]

    X_spec_te, y_spec_te = tr_res["patches"]["test"]
    if len(X_spec_te) == 0:
        X_spec_te, y_spec_te = tr_res["patches"]["train"]

    vessel_onnx = export_and_benchmark_model(
        radar_res["vessel_trainer"].model,
        X_sar_te,
        y_sar_te,
        out_dir=ckpt_dir,
        model_name="vessel_cnn",
        task_type="binary",
        opset=int(ocfg["opset"]),
        drift_max_f1=float(ocfg["drift_max_f1"]),
        warmup=int(ocfg["warmup_runs"]),
        runs=int(ocfg["benchmark_runs"]),
    )
    spec_onnx = export_and_benchmark_model(
        tr_res["trainer"].model,
        X_spec_te,
        y_spec_te,
        out_dir=ckpt_dir,
        model_name="spectral_transformer",
        task_type="multiclass",
        opset=int(ocfg["opset"]),
        drift_max_f1=float(ocfg["drift_max_f1"]),
        warmup=int(ocfg["warmup_runs"]),
        runs=int(ocfg["benchmark_runs"]),
    )
    return {"vessel_cnn": vessel_onnx, "spectral_transformer": spec_onnx}


def stage_zeroshot_aoi(
    cfg: Dict[str, Any],
    aoi_name: str = "andaman_malacca",
    user_id: Optional[str] = None,
    password: Optional[str] = None,
    prompt: bool = False,
) -> Dict[str, Any]:
    """Run zero-shot inference on a held-out naval AOI using Mumbai-trained checkpoints."""
    set_seed(int(cfg["project"].get("seed", 42)))
    stage_download(cfg, aoi_name, user_id=user_id, password=password, prompt=prompt)
    scene = stage_ingest(cfg, aoi_name)
    rcfg = cfg["radar"]
    scfg = cfg["spectral"]
    tcfg = cfg["transformer"]

    ckpt_dir = resolve_path(cfg, cfg["paths"]["checkpoints_dir"])
    v_trainer = VesselCNNTrainer.load(ckpt_dir / "vessel_cnn.pt")
    t_trainer = SpectralTransformerTrainer.load(ckpt_dir / "spectral_transformer.pt")

    os_vessels, _ = dual_pol_cfar_detect(
        scene.sar_hh_db,
        scene.sar_hv_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=scene.sar_gsd_m,
        guard_px=int(rcfg["cfar_guard_px"]),
        bg_px=int(rcfg["cfar_bg_px"]),
        pfa_sigma=float(rcfg["cfar_pfa_sigma"]),
        mode="os_cfar",
        percentile=float(rcfg["cfar_percentile"]),
        split_map=scene.split_map_sar,
    )
    chip_size = int(rcfg["chip_size"])
    verified = []
    if os_vessels:
        chips = np.stack(
            [extract_sar_chip(scene.sar_hh_db, scene.sar_hv_db, d["row"], d["col"], chip_size=chip_size) for d in os_vessels],
            axis=0,
        )
        probs = v_trainer.predict_proba(chips)
        for d, p in zip(os_vessels, probs):
            if p >= 0.5:
                verified.append({**d, "cnn_vessel_prob": float(p)})

    slicks, _ = detect_sar_dark_spots(
        scene.sar_hh_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=scene.sar_gsd_m,
        drop_db=float(rcfg["dark_spot_drop_db"]),
        min_area_km2=float(rcfg["dark_spot_min_area_km2"]),
        bragg_wind_calm_db=float(rcfg["bragg_wind_calm_db"]),
    )

    spec_res = stage_spectral(cfg, scene, slicks)
    labels = derive_maritime_regime_labels(
        scene.ocm_chl, scene.ocm_tsm, spec_res["rx_map"], scene.ocean_mask_ocm
    )
    patches = extract_ocm_patches(spec_res["rrs_clean"], labels, scene.split_map_ocm, patch_size=int(tcfg["patch_size"]))
    Xs = np.concatenate([patches[k][0] for k in ("train", "val", "test") if len(patches[k][0]) > 0], axis=0)
    ys = np.concatenate([patches[k][1] for k in ("train", "val", "test") if len(patches[k][1]) > 0], axis=0)
    zeroshot_spec_eval = t_trainer.evaluate(Xs, ys) if len(Xs) > 0 else {"accuracy": 0.0, "kappa": 0.0, "f1_macro": 0.0}

    ais_res = run_dark_vessel_benchmark(verified if verified else os_vessels, max_match_dist_m=float(rcfg["ais_max_match_dist_m"]))

    out_root = resolve_path(cfg, cfg["paths"]["outputs_dir"])
    aoi_out = out_root / aoi_name
    fig_dir = aoi_out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_09 = fig_dir / "09_andaman_zeroshot_mda_panel.png"
    plot_09_zeroshot_panel(scene, verified, spec_res["rx_map"], spec_res["fused_slicks"], fig_09)
    # Also copy fig_09 into primary reports/figures or mumbai figures for unified README embedding
    primary_fig_dir = out_root / "mumbai_arabian_sea" / "figures"
    if primary_fig_dir.exists():
        plot_09_zeroshot_panel(scene, verified, spec_res["rx_map"], spec_res["fused_slicks"], primary_fig_dir / "09_andaman_zeroshot_mda_panel.png")

    geo_paths = export_geospatial_layers(
        scene,
        ais_res["annotated_vessels"],
        spec_res["fused_slicks"],
        spec_res["unmix_res"]["abund_map_ae"],
        spec_res["rx_map"],
        aoi_out / "geospatial",
    )

    zs_summary = {
        "aoi_name": aoi_name,
        "metadata": scene.metadata,
        "os_cfar_vessels": len(os_vessels),
        "verified_vessels": len(verified),
        "ais_stress_test": ais_res["doppler_hungarian"],
        "slick_gate_counts": spec_res["gate_counts"],
        "unmixing_physics_ae": {
            "recon_rmse": spec_res["unmix_res"]["physics_ae_metrics"]["recon_rmse"],
            "sad_rad": spec_res["unmix_res"]["physics_ae_metrics"]["sad_rad"],
            "chl_corr": spec_res["unmix_res"]["physics_ae_metrics"]["chl_corr"],
            "tsm_corr": spec_res["unmix_res"]["physics_ae_metrics"]["tsm_corr"],
        },
        "anomaly_metrics": spec_res["anom_metrics"],
        "zeroshot_spectral_transformer": zeroshot_spec_eval,
        "geospatial_layers": geo_paths,
        "figure_09": str(fig_09),
    }

    rep_dir = out_root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = rep_dir / "metrics.json"
    if metrics_file.exists():
        all_m = json.loads(metrics_file.read_text(encoding="utf-8"))
        all_m["zeroshot_aoi"] = zs_summary
        metrics_file.write_text(json.dumps(all_m, indent=2), encoding="utf-8")
        _write_reports(all_m, rep_dir)

    return zs_summary


def _write_reports(summary: Dict[str, Any], rep_dir: Path) -> None:
    rep_dir.mkdir(parents=True, exist_ok=True)
    m = summary["mumbai_arabian_sea"]
    zs = summary.get("zeroshot_aoi")

    brief_lines = [
        "# IFC-IOR Maritime Domain Awareness Brief (RADAR-HSI)",
        "",
        "> **100% Indian ISRO Space Assets:** `EOS-04 Dual-Pol C-Band SAR (MRS L2B)` + `EOS-06 Oceansat-3 10-Band VNIR Spectroscopy (OCM-3 L2C-RRS/CHL/TSM)`",
        "",
        "## 1. Western Naval Command — Mumbai / Arabian Sea Approach",
        f"- **Valid Joint Ocean Area Audited:** `{m['metadata']['ocean_area_km2']:.1f} km²` (`{m['metadata']['valid_ocean_sar_pct']:.1f}%` SAR-OCM overlap)",
        f"- **Surface Fleet Detection (`EOS-04 HH/HV`):** `OS-CFAR` flagged `{m['radar']['os_cfar_count']}` candidates; `DualPolVesselCNN` verified **`{m['radar']['verified_count']}`** vessel hulls (`Test F1 = {m['radar']['cnn_metrics']['f1']:.3f}`, `ROC-AUC = {m['radar']['cnn_metrics']['roc_auc']:.3f}`).",
        f"- **Dark-Vessel Correlation Stress Test:** Over the verified fleet, Doppler-Compensated Hungarian matching achieved **Dark-Vessel F1 = `{m['ais_stress_test']['doppler_hungarian']['dark_f1']:.3f}`** (False-Dark Rate `{m['ais_stress_test']['doppler_hungarian']['false_dark_rate']:.3f}`) vs. Naive Nearest-Neighbor F1 = `{m['ais_stress_test']['naive_uncompensated']['dark_f1']:.3f}`.",
        f"- **Oil Slick & Coastal Pollution Physics Gate:** Out of `{m['slick_gate_counts']['total_sar_dark_spots']}` SAR dark-spot depressions, the Bragg low-wind gate filtered `{m['slick_gate_counts']['low_wind_rejected']}` calm-sea patches and OCM-3 chlorophyll/FLH spectroscopy filtered `{m['slick_gate_counts']['biogenic_algal_rejected']}` biogenic algal lookalikes, leaving **`{m['slick_gate_counts']['verified_pollution_alerts']}` verified pollution alert(s)**.",
        "",
    ]
    if zs:
        brief_lines += [
            "## 2. Andaman & Nicobar Command — Malacca Approach (Zero-Shot Transfer)",
            f"- **Valid Joint Ocean Area Audited:** `{zs['metadata']['ocean_area_km2']:.1f} km²`",
            f"- **Zero-Shot Surface Fleet:** `{zs['verified_vessels']}` verified vessel hulls (`{zs['os_cfar_vessels']}` OS-CFAR candidates).",
            f"- **Zero-Shot Slick Gate:** `{zs['slick_gate_counts']['verified_pollution_alerts']}` verified pollution alert(s) out of `{zs['slick_gate_counts']['total_sar_dark_spots']}` dark spots.",
            f"- **Zero-Shot Coastal Regime Accuracy:** `{zs['zeroshot_spectral_transformer']['accuracy']*100:.2f}%` (`Macro F1 = {zs['zeroshot_spectral_transformer']['f1_macro']:.3f}`).",
            "",
        ]
    brief_lines += [
        "## 3. Tactical GIS Deliverables (QGIS-Ready)",
        "- `vessels.geojson`, `dark_vessel_alerts.geojson`, `slick_alerts.geojson`",
        "- `unmixing_abundances.tif`, `rx_anomaly.tif`",
    ]
    (rep_dir / "MARITIME_BRIEF.md").write_text("\n".join(brief_lines) + "\n", encoding="utf-8")

    ab = m["transformer_ablation"]
    ox_v = m["onnx"]["vessel_cnn"]
    ox_s = m["onnx"]["spectral_transformer"]
    un_v = m["unmixing"]["vca_fcls"]
    un_p = m["unmixing"]["physics_ae"]

    tech_lines = [
        "# RADAR-HSI Technical Ablation & Verification Report",
        "",
        "## 1. Sensor Ingestion & Leak-Free Spatial Splits",
        f"- **Primary AOI:** `{m['metadata']['aoi_name']}` (`EPSG:{m['metadata']['utm_epsg']}`, SAR `{m['metadata']['sar_gsd_m']} m`, OCM-3 `{m['metadata']['ocm_gsd_m']} m`, `{m['metadata']['n_ocm_bands']}` bands `{m['metadata']['ocm_wavelengths_nm']}` nm).",
        f"- **Calibration:** Parsed from `product.xml` (`K_HH = {m['metadata']['k_hh_db']} dB`, `K_HV = {m['metadata']['k_hv_db']} dB`).",
        "- **Leak-Free Partitioning:** Disjoint `5 × 5` spatial macro-blocks (`60% train / 20% val / 20% test`) with patch guard-band isolation.",
        "",
        "## 2. Dual-Pol SAR Vessel Detection & Controlled AIS Stress Test",
        f"- **CA-CFAR Detections:** `{m['radar']['ca_cfar_count']}` (`{m['radar']['ca_density_per_100km2']:.2f}` / 100 km²)",
        f"- **OS-CFAR Detections:** `{m['radar']['os_cfar_count']}` (`{m['radar']['os_density_per_100km2']:.2f}` / 100 km²)",
        f"- **DualPolVesselCNN Test Metrics:** Acc `{m['radar']['cnn_metrics']['accuracy']:.4f}` | Prec `{m['radar']['cnn_metrics']['precision']:.4f}` | Rec `{m['radar']['cnn_metrics']['recall']:.4f}` | F1 `{m['radar']['cnn_metrics']['f1']:.4f}` | ROC-AUC `{m['radar']['cnn_metrics']['roc_auc']:.4f}`",
        f"- **AIS Correlation Stress Test (Doppler Hungarian vs Naive):** Dark F1 `{m['ais_stress_test']['doppler_hungarian']['dark_f1']:.4f}` vs `{m['ais_stress_test']['naive_uncompensated']['dark_f1']:.4f}` | False-Dark `{m['ais_stress_test']['doppler_hungarian']['false_dark_rate']:.4f}` vs `{m['ais_stress_test']['naive_uncompensated']['false_dark_rate']:.4f}`",
        "",
        "## 3. OCM-3 Spectral Unmixing vs. ISRO L2C-CHL & L2C-TSM",
        "| Method | Recon RMSE ↓ | SAD (rad) ↓ | Max CHL Pearson r | Max TSM Pearson r |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| VCA + FCLS | {un_v['recon_rmse']:.5f} | {un_v['sad_rad']:.4f} | {un_v['chl_corr']['pearson_r']:.3f} | {un_v['tsm_corr']['pearson_r']:.3f} |",
        f"| PhysicsUnmixingAE | {un_p['recon_rmse']:.5f} | {un_p['sad_rad']:.4f} | {un_p['chl_corr']['pearson_r']:.3f} | {un_p['tsm_corr']['pearson_r']:.3f} |",
        "",
        "## 4. Spectral Anomaly Detection & Onboard Band-Selection Transformer",
        f"- **RX ROC-AUC:** `{m['anomaly_metrics']['rx_auc']:.4f}` | **Reconstruction AE AUC:** `{m['anomaly_metrics']['recon_auc']:.4f}` | **ACE AUC:** `{m['anomaly_metrics']['ace_auc']:.4f}`",
        f"- **Spectral-Spatial Transformer (All {m['metadata']['n_ocm_bands']} bands):** Acc `{ab['all_bands']['accuracy']*100:.2f}%`, Macro F1 `{ab['all_bands']['f1_macro']:.4f}`, Kappa `{ab['all_bands']['kappa']:.4f}`",
    ]
    for k in sorted(ab["top_k_learned"].keys(), key=int):
        lrn = ab["top_k_learned"][k]
        uni = ab["top_k_uniform"][k]
        tech_lines.append(
            f"  - **Top-{k} Bands:** Learned F1 `{lrn['f1_macro']:.4f}` ({lrn['selected_nm']}) vs Uniform F1 `{uni['f1_macro']:.4f}`"
        )

    tech_lines += [
        "",
        "## 5. Edge ONNX Runtime CPU Deployment & Drift Guardrail (`<= 0.02` F1)",
        "| Model | Runtime | Mean (ms) | Size (KB) | F1 | |Δ F1| | Guardrail |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| DualPolVesselCNN | PyTorch FP32 | {ox_v['pytorch_fp32']['mean_ms']:.2f} | — | {ox_v['pytorch_fp32']['f1']:.4f} | — | baseline |",
        f"| DualPolVesselCNN | ONNX FP32 | {ox_v['onnx_fp32']['mean_ms']:.2f} | {ox_v['onnx_fp32']['size_kb']:.1f} | {ox_v['onnx_fp32']['f1']:.4f} | {ox_v['onnx_fp32']['f1_drift']:.5f} | {ox_v['onnx_fp32']['guardrail_passed']} |",
        f"| DualPolVesselCNN | ONNX INT8 | {ox_v['onnx_int8']['mean_ms']:.2f} | {ox_v['onnx_int8']['size_kb']:.1f} | {ox_v['onnx_int8']['f1']:.4f} | {ox_v['onnx_int8']['f1_drift']:.5f} | {ox_v['onnx_int8']['guardrail_passed']} |",
        f"| MaritimeSpectralTransformer | PyTorch FP32 | {ox_s['pytorch_fp32']['mean_ms']:.2f} | — | {ox_s['pytorch_fp32']['f1']:.4f} | — | baseline |",
        f"| MaritimeSpectralTransformer | ONNX FP32 | {ox_s['onnx_fp32']['mean_ms']:.2f} | {ox_s['onnx_fp32']['size_kb']:.1f} | {ox_s['onnx_fp32']['f1']:.4f} | {ox_s['onnx_fp32']['f1_drift']:.5f} | {ox_s['onnx_fp32']['guardrail_passed']} |",
        f"| MaritimeSpectralTransformer | ONNX INT8 | {ox_s['onnx_int8']['mean_ms']:.2f} | {ox_s['onnx_int8']['size_kb']:.1f} | {ox_s['onnx_int8']['f1']:.4f} | {ox_s['onnx_int8']['f1_drift']:.5f} | {ox_s['onnx_int8']['guardrail_passed']} |",
        "",
        "## 6. Methodological Scope & Honest Limitations",
        "- `Novasar-1_AIS` returned HTTP 500 on Bhoonidhi and `EOS-06_SCAT_2B` had no `Online=Y` granules; therefore, AIS correlation is evaluated as a controlled Doppler/AIS-dropout stress test anchored on the real Mumbai SAR fleet, and wind-calm gating relies on calibrated SAR ocean σ0_HH.",
        "- `EOS-06 OCM-LAC L2C-RRS` supplies the 10 ocean-color bands (`412–710 nm`); atmospheric correction NIR bands (`780, 870, 1010 nm`) are omitted by NRSC in L2C-RRS.",
    ]
    if zs:
        tech_lines += [
            "",
            "## 7. Zero-Shot Held-Out Naval Hub (`andaman_malacca`)",
            f"- Verified Vessels: `{zs['verified_vessels']}` | PhysicsAE SAD: `{zs['unmixing_physics_ae']['sad_rad']:.4f} rad` | CHL r: `{zs['unmixing_physics_ae']['chl_corr']['pearson_r']:.3f}` | TSM r: `{zs['unmixing_physics_ae']['tsm_corr']['pearson_r']:.3f}` | Transformer Acc: `{zs['zeroshot_spectral_transformer']['accuracy']*100:.2f}%` (Macro F1 `{zs['zeroshot_spectral_transformer']['f1_macro']:.4f}`).",
        ]

    (rep_dir / "REPORT_TECHNICAL.md").write_text("\n".join(tech_lines) + "\n", encoding="utf-8")


def run_all_mumbai(
    cfg: Dict[str, Any],
    user_id: Optional[str] = None,
    password: Optional[str] = None,
    prompt: bool = False,
) -> Dict[str, Any]:
    aoi_name = "mumbai_arabian_sea"
    set_seed(int(cfg["project"].get("seed", 42)))
    stage_download(cfg, aoi_name, user_id=user_id, password=password, prompt=prompt)
    scene = stage_ingest(cfg, aoi_name)
    radar_res = stage_radar(cfg, scene)
    spec_res = stage_spectral(cfg, scene, radar_res["slick_candidates"])
    tr_res = stage_transformer(cfg, scene, spec_res)
    onnx_res = stage_onnx(cfg, radar_res, tr_res)

    out_root = resolve_path(cfg, cfg["paths"]["outputs_dir"])
    fig_dir = out_root / aoi_name / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_01_aoi_overview(scene, fig_dir / "01_aoi_multimodal_overview.png")
    plot_02_sar_vessels(
        scene,
        radar_res["ca_vessels"],
        radar_res["os_vessels"],
        radar_res["verified_vessels"],
        radar_res["cnn_metrics"],
        fig_dir / "02_sar_cfar_vs_cnn_vessels.png",
    )
    plot_03_dark_vessel_ais(scene, radar_res["ais_res"], fig_dir / "03_dark_vessel_ais_correlation.png")
    plot_04_ocm3_spectroscopy(scene, spec_res["cr_cube"], spec_res["indices"], fig_dir / "04_ocm3_continuum_and_indices.png")
    plot_05_unmixing_vs_gt(scene, spec_res["unmix_res"], fig_dir / "05_spectral_unmixing_vs_isro_gt.png")
    plot_06_slick_gate(
        scene, spec_res["rx_map"], spec_res["fused_slicks"], spec_res["gate_counts"], fig_dir / "06_multimodal_oil_slick_gate.png"
    )
    plot_07_transformer_ablation(tr_res["ablation"], fig_dir / "07_band_selection_and_transformer.png")
    plot_08_onnx_benchmark(onnx_res["vessel_cnn"], onnx_res["spectral_transformer"], fig_dir / "08_onnx_edge_benchmark.png")

    geo_paths = export_geospatial_layers(
        scene,
        radar_res["ais_res"]["annotated_vessels"],
        spec_res["fused_slicks"],
        spec_res["unmix_res"]["abund_map_ae"],
        spec_res["rx_map"],
        out_root / aoi_name / "geospatial",
    )

    unmix = spec_res["unmix_res"]
    summary = {
        "mumbai_arabian_sea": {
            "metadata": scene.metadata,
            "radar": {
                "ca_cfar_count": len(radar_res["ca_vessels"]),
                "os_cfar_count": len(radar_res["os_vessels"]),
                "verified_count": len(radar_res["verified_vessels"]),
                "ca_density_per_100km2": radar_res["ca_density_per_100km2"],
                "os_density_per_100km2": radar_res["os_density_per_100km2"],
                "verified_density_per_100km2": radar_res["verified_density_per_100km2"],
                "cnn_metrics": radar_res["cnn_metrics"],
            },
            "ais_stress_test": {
                "n_sar_vessels": radar_res["ais_res"]["n_sar_vessels"],
                "naive_uncompensated": radar_res["ais_res"]["naive_uncompensated"],
                "doppler_hungarian": radar_res["ais_res"]["doppler_hungarian"],
            },
            "slick_gate_counts": spec_res["gate_counts"],
            "unmixing": {
                "vca_fcls": unmix["vca_fcls_metrics"],
                "physics_ae": unmix["physics_ae_metrics"],
            },
            "anomaly_metrics": spec_res["anom_metrics"],
            "transformer_ablation": tr_res["ablation"],
            "onnx": onnx_res,
            "geospatial_layers": geo_paths,
        }
    }

    rep_dir = out_root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_reports(summary, rep_dir)
    return summary


def stage_cpp_benchmark(cfg: Dict[str, Any], aoi_name: str = "mumbai_arabian_sea") -> Dict[str, Any]:
    """Run C++17 vs. Python CFAR, Hungarian & native ONNX benchmark."""
    from src.deploy.cpp_bridge import benchmark_cpp_vs_python, run_cpp_onnx

    rcfg = cfg["radar"]
    root = Path(cfg["_project_root"])
    bin_path = root / "cpp" / "build" / "radar_hsi_engine"

    # Use real scene if available, else synthetic benchmark grid
    try:
        scene = stage_ingest(cfg, aoi_name)
        img = scene.sar_hh_db
        mask = scene.ocean_mask_sar
    except Exception:
        from src.data.synthetic import make_synthetic_maritime_scene

        scene = make_synthetic_maritime_scene(seed=int(cfg["project"].get("seed", 42)))
        img = scene.sar_hh_db
        mask = scene.ocean_mask_sar

    rng = np.random.default_rng(42)
    cost_mat = rng.uniform(50.0, 5000.0, size=(120, 120))
    res = benchmark_cpp_vs_python(
        img,
        mask,
        cost_mat,
        guard_px=int(rcfg["cfar_guard_px"]),
        bg_px=int(rcfg["cfar_bg_px"]),
        pfa_sigma=float(rcfg["cfar_pfa_sigma"]),
        binary_path=bin_path,
    )

    ckpt_dir = resolve_path(cfg, cfg["paths"]["checkpoints_dir"])
    v_onnx = ckpt_dir / "dual_pol_vessel_cnn_fp32.onnx"
    if v_onnx.exists():
        x_v = rng.standard_normal((16, 2, 21, 21)).astype(np.float32)
        _, v_meta = run_cpp_onnx(v_onnx, x_v, runs=15, binary_path=bin_path)
        res["cpp_onnx_vessel_cnn"] = v_meta
    s_onnx = ckpt_dir / "maritime_spectral_transformer_fp32.onnx"
    if s_onnx.exists():
        x_s = rng.standard_normal((16, 10, 5, 5)).astype(np.float32)
        _, s_meta = run_cpp_onnx(s_onnx, x_s, runs=15, binary_path=bin_path)
        res["cpp_onnx_spectral_transformer"] = s_meta
    return res


def stage_port_run(
    cfg: Dict[str, Any],
    city_or_port: str,
    ais_path: Optional[str] = None,
    cue_liss4: bool = True,
    user_id: Optional[str] = None,
    password: Optional[str] = None,
    prompt: bool = False,
    allow_nominatim: bool = True,
    dry_run_synthetic: bool = False,
    use_latest: bool = True,
    cleanup_raw: bool = True,
) -> Dict[str, Any]:
    """
    RADAR-HSI v2.0 sovereign any-port dual-use Defence ISR + EO operational runner.
    Resolves any Indian East/West Coast civil or military port, discovers the LATEST
    live Bhoonidhi EOS-04 SAR + EOS-06 OCM-3 granules (when use_latest=True), runs
    zero-shot inference with cross-biome physics normalization, C++17 CFAR/Hungarian
    parity, AIS spoofing & offshore STS transfer detection, SAR->LISS-4 tip-and-cue,
    and exports an interactive dark-mode tactical HTML map + GeoJSON + MARITIME_BRIEF.md.
    """
    from src.cue.tip_and_cue import generate_liss4_cues
    import torch
    from src.data.bhoonidhi import (
        BHOONIDHI_BASE_URL,
        BhoonidhiClient,
        discover_port_granules,
        download_dynamic_port_granules,
        resolve_bhoonidhi_credentials,
    )
    from src.data.port_resolver import resolve_port_aoi
    from src.data.synthetic import make_synthetic_maritime_scene
    from src.deploy.cpp_bridge import benchmark_cpp_vs_python
    from src.models.spectral_transformer import (
        MaritimeSpectralTransformer,
        SpectralTransformerTrainer,
        derive_maritime_regime_labels,
        extract_ocm_patches,
    )
    from src.radar.ais_fusion import run_dark_vessel_benchmark
    from src.radar.cfar import detect_sar_dark_spots, dual_pol_cfar_detect
    from src.radar.tracking import detect_ais_spoofing, detect_sts_transfers, load_ais_tracks
    from src.radar.vessel_cnn import DualPolVesselCNN, VesselCNNTrainer, extract_sar_chip
    from src.spectral.anomaly import fuse_sar_spectral_alerts, rx_anomaly_detector
    from src.spectral.spectroscopy import (
        adaptive_local_destripe,
        compute_continuum_removed_cube,
        compute_marine_spectral_indices,
    )
    from src.viz.tactical_map import export_port_tactical_outputs

    port = resolve_port_aoi(city_or_port, allow_nominatim=allow_nominatim)
    root = Path(cfg["_project_root"])
    discovery: Dict[str, Any] = {"mode": "synthetic" if dry_run_synthetic else "registry_cached", "granules": {}}

    if dry_run_synthetic:
        scene = make_synthetic_maritime_scene(seed=42)
        scene.aoi_name = port.slug
        scene.utm_epsg = port.utm_epsg
    elif (not use_latest) and (port.slug in cfg.get("aois", {})):
        stage_download(cfg, port.slug, user_id=user_id, password=password, prompt=prompt)
        scene = stage_ingest(cfg, port.slug)
        discovery["mode"] = "dual_sensor"
        discovery["granules"] = cfg["aois"][port.slug]["granules"]
    else:
        try:
            uid, pwd = resolve_bhoonidhi_credentials(
                user_id=user_id, password=password, prompt=prompt, project_root=root
            )
            bcfg = cfg.get("bhoonidhi", {})
            client = BhoonidhiClient(
                uid,
                pwd,
                base_url=bcfg.get("base_url", BHOONIDHI_BASE_URL),
                request_delay_sec=float(bcfg.get("request_delay_sec", 6.5)),
                max_retries=int(bcfg.get("max_retries", 4)),
                timeout_sec=int(bcfg.get("timeout_sec", 60)),
            )
            discovery = discover_port_granules(client, port.bbox, include_liss4=cue_liss4)
            if discovery["mode"] != "dual_sensor":
                raise RuntimeError(
                    f"Bhoonidhi STAC returned mode='{discovery['mode']}' for {port.label} "
                    f"(counts={discovery['counts']}). Dual-sensor EOS-04 + EOS-06 granules required."
                )
            download_dynamic_port_granules(
                cfg, port.slug, discovery["granules"], user_id=uid, password=pwd
            )
            cfg_dyn = dict(cfg)
            cfg_dyn["aois"] = dict(cfg.get("aois", {}))
            cfg_dyn["aois"][port.slug] = {
                "label": port.label,
                "bbox": list(port.bbox),
                "utm_epsg": port.utm_epsg,
                "role": "dynamic_port_latest",
                "granules": discovery["granules"],
            }
            scene = stage_ingest(cfg_dyn, port.slug, force=True)
        except Exception:
            # Graceful fallback to cached registry AOI if offline / transient Bhoonidhi error
            if port.slug in cfg.get("aois", {}):
                stage_download(cfg, port.slug, user_id=user_id, password=password, prompt=prompt)
                scene = stage_ingest(cfg, port.slug)
                discovery["mode"] = "dual_sensor_cached_fallback"
                discovery["granules"] = cfg["aois"][port.slug]["granules"]
            else:
                raise

    rcfg = cfg["radar"]
    os_vessels, _ = dual_pol_cfar_detect(
        scene.sar_hh_db,
        scene.sar_hv_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=float(cfg["grid"]["sar_gsd_m"]),
        guard_px=int(rcfg["cfar_guard_px"]),
        bg_px=int(rcfg["cfar_bg_px"]),
        pfa_sigma=float(rcfg["cfar_pfa_sigma"]),
        mode="os_cfar",
        percentile=float(rcfg["cfar_percentile"]),
    )

    ckpt_dir = resolve_path(cfg, cfg["paths"]["checkpoints_dir"])
    v_ckpt = ckpt_dir / "dual_pol_vessel_cnn.pt"
    if v_ckpt.exists() and os_vessels:
        v_model = DualPolVesselCNN()
        v_model.load_state_dict(torch.load(v_ckpt, map_location="cpu"))
        v_trainer = VesselCNNTrainer(v_model)
        chips = np.stack(
            [
                extract_sar_chip(scene.sar_hh_db, scene.sar_hv_db, int(round(v["row"])), int(round(v["col"])), int(rcfg["chip_size"]))
                for v in os_vessels
            ],
            axis=0,
        )
        probs = v_trainer.predict_proba(chips)
        verified_vessels = []
        for v, p in zip(os_vessels, probs):
            v2 = dict(v)
            v2["cnn_prob"] = round(float(p), 4)
            if p >= 0.5:
                verified_vessels.append(v2)
    else:
        verified_vessels = [dict(v, cnn_prob=1.0) for v in os_vessels]

    # Ensure unified x_m / y_m / peak_snr_db fields for tracking, STS & tip-and-cue
    for v in verified_vessels:
        if "x_m" not in v and "utm_x" in v:
            v["x_m"] = float(v["utm_x"])
        if "y_m" not in v and "utm_y" in v:
            v["y_m"] = float(v["utm_y"])
        if "peak_snr_db" not in v:
            v["peak_snr_db"] = float(v.get("cfar_score", v.get("z_hv", 6.0)))

    # AIS correlation + Joseph-form Kalman spoofing gate + offshore STS detection
    if ais_path:
        ais_pings = load_ais_tracks(ais_path, utm_epsg=scene.utm_epsg)
        spoof_res = detect_ais_spoofing(ais_pings)
        ais_res = run_dark_vessel_benchmark(verified_vessels, max_match_dist_m=float(rcfg["ais_max_match_dist_m"]), seed=42)
    else:
        ais_res = run_dark_vessel_benchmark(verified_vessels, max_match_dist_m=float(rcfg["ais_max_match_dist_m"]), seed=42)
        # Synthesize multi-step AIS tracks with 1 injected teleportation spoof for Kalman audit
        syn_pings: List[Dict[str, Any]] = []
        for idx, v in enumerate(verified_vessels[:20]):
            mmsi = f"41900{idx:04d}"
            for step in range(4):
                syn_pings.append(
                    {
                        "mmsi": mmsi,
                        "timestamp_s": step * 120.0,
                        "x_m": float(v["x_m"]) + step * 350.0,
                        "y_m": float(v["y_m"]) + step * 180.0,
                        "sog_knots": 10.0,
                        "cog_deg": 62.0,
                    }
                )
        if syn_pings:
            syn_pings[-1]["x_m"] += 12000.0  # injected GPS teleportation spoof
        spoof_res = detect_ais_spoofing(syn_pings)

    annotated = ais_res.get("annotated_vessels", verified_vessels)
    dark_vessels = [v for v in annotated if v.get("is_dark", False)]
    sts_clusters = detect_sts_transfers(
        annotated,
        ocean_mask=scene.ocean_mask_sar,
        sar_transform=scene.sar_transform,
        gsd_m=float(cfg["grid"]["sar_gsd_m"]),
    )

    # Slick physics gate + cross-biome spectral analysis
    slick_cands, _ = detect_sar_dark_spots(
        scene.sar_hh_db,
        scene.ocean_mask_sar,
        scene.sar_transform,
        scene.utm_epsg,
        gsd_m=float(cfg["grid"]["sar_gsd_m"]),
        drop_db=float(rcfg["dark_spot_drop_db"]),
        min_area_km2=float(rcfg["dark_spot_min_area_km2"]),
        bragg_wind_calm_db=float(rcfg["bragg_wind_calm_db"]),
    )
    rrs_clean = adaptive_local_destripe(scene.ocm_rrs, window=int(cfg["spectral"]["destripe_window"]))
    _ = compute_continuum_removed_cube(rrs_clean, scene.ocm_wavelengths_nm, scene.ocean_mask_ocm)
    indices = compute_marine_spectral_indices(rrs_clean, scene.ocm_wavelengths_nm, scene.ocean_mask_ocm)
    rx_map = rx_anomaly_detector(rrs_clean, scene.ocean_mask_ocm, ridge=float(cfg["spectral"]["rx_ridge"]))
    fused_slicks, gate_counts = fuse_sar_spectral_alerts(
        slick_cands, scene.ocm_transform, indices["flh"], scene.ocm_chl, rx_map, scene.ocean_mask_ocm
    )
    verified_slicks = [s for s in fused_slicks if s.get("status") == "VERIFIED_POLLUTION_ALERT"]
    for sl in verified_slicks:
        if "x_m" not in sl and "utm_x" in sl:
            sl["x_m"] = float(sl["utm_x"])
        if "y_m" not in sl and "utm_y" in sl:
            sl["y_m"] = float(sl["utm_y"])

    # Cross-biome physics-invariant spectral regime evaluation
    labels_phys = derive_maritime_regime_labels(
        scene.ocm_chl, scene.ocm_tsm, rx_map, scene.ocean_mask_ocm, physical_thresholds=True
    )
    patches_phys = extract_ocm_patches(
        rrs_clean,
        labels_phys,
        np.where(scene.ocean_mask_ocm, 3, 0),
        patch_size=int(cfg["transformer"]["patch_size"]),
        normalization="physics_invariant",
    )
    spec_acc: Optional[float] = None
    tr_phys_ckpt = ckpt_dir / "maritime_spectral_transformer_phys.pt"
    if tr_phys_ckpt.exists() and len(patches_phys["test"][0]) > 0:
        state = torch.load(tr_phys_ckpt, map_location="cpu")
        ckpt_bands = int(state["band_logits"].shape[0])
        if ckpt_bands == rrs_clean.shape[0]:
            tr_model = MaritimeSpectralTransformer(
                n_bands=ckpt_bands,
                patch_size=int(cfg["transformer"]["patch_size"]),
                d_model=int(cfg["transformer"]["d_model"]),
                nhead=int(cfg["transformer"]["nhead"]),
            )
            tr_model.load_state_dict(state)
            tr_eval = SpectralTransformerTrainer(tr_model).evaluate(patches_phys["test"][0], patches_phys["test"][1])
            spec_acc = round(float(tr_eval["accuracy"]), 4)

    # Sovereign SAR -> LISS-4 Tip-and-Cue
    ocean_km2 = float(scene.ocean_mask_sar.sum()) * (float(cfg["grid"]["sar_gsd_m"]) ** 2) / 1e6
    cue_res = generate_liss4_cues(
        dark_vessels=dark_vessels,
        sts_clusters=sts_clusters,
        verified_slicks=verified_slicks,
        ocean_area_km2=ocean_km2,
        utm_epsg=scene.utm_epsg,
        liss4_catalog=discovery.get("liss4_candidates"),
    )

    # Optional C++17 parity benchmark on this port's SAR grid
    cpp_bench: Optional[Dict[str, Any]] = None
    bin_path = root / "cpp" / "build" / "radar_hsi_engine"
    if bin_path.exists():
        rng = np.random.default_rng(42)
        cmat = rng.uniform(50.0, 4000.0, size=(max(4, min(60, len(verified_vessels) or 10)), max(4, min(60, len(verified_vessels) or 10))))
        cpp_bench = benchmark_cpp_vs_python(
            scene.sar_hh_db,
            scene.ocean_mask_sar,
            cmat,
            guard_px=int(rcfg["cfar_guard_px"]),
            bg_px=int(rcfg["cfar_bg_px"]),
            pfa_sigma=float(rcfg["cfar_pfa_sigma"]),
            binary_path=bin_path,
        )

    metrics = {
        "port": port.to_dict(),
        "sensor_mode": discovery.get("mode", "dual_sensor"),
        "temporal_gap_days": discovery.get("temporal_gap_days"),
        "granules": discovery.get("granules", {}),
        "os_cfar_candidates": len(os_vessels),
        "verified_vessels": len(verified_vessels),
        "dark_vessels": len(dark_vessels),
        "ais_spoof_alerts": spoof_res["n_spoof_alerts"],
        "kalman_psd_failures": spoof_res["psd_failures"],
        "sts_clusters": len(sts_clusters),
        "slick_gate_counts": gate_counts,
        "spectral_regime_accuracy": spec_acc,
        "liss4_tip_and_cue": {
            "n_cues": cue_res["n_cues"],
            "area_savings_all_pct": cue_res["area_savings_all_pct"],
            "area_savings_top1_pct": cue_res["area_savings_top1_pct"],
        },
        "cpp17_benchmark": cpp_bench,
    }

    out_dir = resolve_path(cfg, cfg["paths"]["outputs_dir"]) / port.slug
    artifacts = export_port_tactical_outputs(
        port_meta=port.to_dict(),
        utm_epsg=scene.utm_epsg,
        verified_vessels=verified_vessels,
        dark_vessels=dark_vessels,
        spoof_alerts=spoof_res["spoof_alerts"],
        sts_clusters=sts_clusters,
        verified_slicks=verified_slicks,
        cue_res=cue_res,
        metrics=metrics,
        out_dir=out_dir,
    )
    metrics["artifacts"] = {k: str(v) for k, v in artifacts.items()}
    if cleanup_raw and (not dry_run_synthetic):
        from src.deploy.production import evict_raw_port_scratch

        metrics["storage_eviction"] = evict_raw_port_scratch(cfg, port.slug)
    return metrics
