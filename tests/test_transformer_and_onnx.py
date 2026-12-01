from __future__ import annotations

import numpy as np

from src.data.synthetic import make_synthetic_maritime_scene
from src.deploy.onnx_bench import export_and_benchmark_model
from src.models.spectral_transformer import (
    MaritimeSpectralTransformer,
    SpectralTransformerTrainer,
    derive_maritime_regime_labels,
    extract_ocm_patches,
)
from src.radar.vessel_cnn import DualPolVesselCNN
from src.spectral.anomaly import rx_anomaly_detector


def test_spectral_transformer_and_band_ablation(tmp_path):
    scene = make_synthetic_maritime_scene(h_ocm=36, w_ocm=36, scale_factor=4, n_bands=13, seed=42)
    rx_map = rx_anomaly_detector(scene.ocm_rrs, scene.ocean_mask_ocm)
    labels = derive_maritime_regime_labels(scene.ocm_chl, scene.ocm_tsm, rx_map, scene.ocean_mask_ocm)
    patches = extract_ocm_patches(scene.ocm_rrs, labels, scene.split_map_ocm, patch_size=5)

    X_tr, y_tr = patches["train"]
    X_te, y_te = patches["test"]
    assert X_tr.shape[1:] == (13, 5, 5)
    assert len(X_tr) > 0 and len(X_te) > 0

    model = MaritimeSpectralTransformer(n_bands=13, patch_size=5, num_classes=4, d_model=32, nhead=4)
    trainer = SpectralTransformerTrainer(model=model, lr=3e-3)
    trainer.fit(X_tr, y_tr, epochs=8, batch_size=32)

    ablation = trainer.run_band_selection_ablation(X_te, y_te, scene.ocm_wavelengths_nm, k_list=[4, 6, 8])
    assert len(ablation["band_importance"]) == 13
    assert "4" in ablation["top_k_learned"] and "6" in ablation["top_k_learned"]
    assert ablation["all_bands"]["accuracy"] > 0.3

    ckpt = trainer.save(tmp_path / "spec_tr.pt")
    loaded = SpectralTransformerTrainer.load(ckpt)
    assert np.array_equal(trainer.predict(X_te), loaded.predict(X_te))


def test_onnx_fp32_and_int8_export_guardrail(tmp_path):
    rng = np.random.default_rng(42)
    # 1. DualPolVesselCNN ONNX export
    X_sar = rng.normal(0.5, 0.2, size=(24, 2, 21, 21)).astype(np.float32)
    y_sar = (X_sar[:, 1, 10, 10] > 0.5).astype(np.int64)
    v_model = DualPolVesselCNN(in_channels=2, chip_size=21)
    v_res = export_and_benchmark_model(
        v_model, X_sar, y_sar, out_dir=tmp_path, model_name="vessel_cnn", task_type="binary", warmup=1, runs=3
    )
    assert v_res["onnx_fp32"]["guardrail_passed"] is True
    assert v_res["onnx_fp32"]["max_abs_diff"] < 1e-4

    # 2. MaritimeSpectralTransformer ONNX export
    X_spec = rng.normal(0.0, 1.0, size=(24, 13, 5, 5)).astype(np.float32)
    y_spec = rng.integers(0, 4, size=(24,), dtype=np.int64)
    s_model = MaritimeSpectralTransformer(n_bands=13, patch_size=5, num_classes=4, d_model=32, nhead=4)
    s_res = export_and_benchmark_model(
        s_model, X_spec, y_spec, out_dir=tmp_path, model_name="spec_tr", task_type="multiclass", warmup=1, runs=3
    )
    assert s_res["onnx_fp32"]["guardrail_passed"] is True
    assert s_res["onnx_fp32"]["max_abs_diff"] < 1e-4
