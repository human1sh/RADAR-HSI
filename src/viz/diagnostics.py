from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.transform import Affine
from scipy.ndimage import uniform_filter

from src.data.scene_schema import MaritimeSceneData


def _stretch(arr: np.ndarray, mask: Optional[np.ndarray] = None, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    vals = arr[mask & np.isfinite(arr)] if mask is not None else arr[np.isfinite(arr)]
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(vals, (p_low, p_high))
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _make_ocm_rgb(rrs: np.ndarray, wavelengths: np.ndarray, ocean_mask: np.ndarray) -> np.ndarray:
    # Pick closest to Red (~620), Green (~555), Blue (~443)
    idx_r = int(np.argmin(np.abs(wavelengths - 620.0)))
    idx_g = int(np.argmin(np.abs(wavelengths - 555.0)))
    idx_b = int(np.argmin(np.abs(wavelengths - 443.0)))
    rgb = np.stack(
        [
            _stretch(rrs[idx_r], ocean_mask),
            _stretch(rrs[idx_g], ocean_mask),
            _stretch(rrs[idx_b], ocean_mask),
        ],
        axis=-1,
    )
    rgb[~ocean_mask] = 0.15
    return rgb


def export_geospatial_layers(
    scene: MaritimeSceneData,
    annotated_vessels: List[Dict[str, Any]],
    fused_slicks: List[Dict[str, Any]],
    abund_map_ae: np.ndarray,
    rx_map: np.ndarray,
    out_dir: str | Path,
) -> Dict[str, str]:
    """Export QGIS-ready GeoJSON tactical layers and GeoTIFF abundance/anomaly rasters."""
    gdir = Path(out_dir)
    gdir.mkdir(parents=True, exist_ok=True)

    def _to_fc(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        feats = []
        for r in records:
            props = {k: v for k, v in r.items() if k not in ("bbox_rc",) and isinstance(v, (str, int, float, bool, type(None)))}
            feats.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [float(r["lon"]), float(r["lat"])]},
                    "properties": props,
                }
            )
        return {"type": "FeatureCollection", "features": feats}

    vessels_path = gdir / "vessels.geojson"
    dark_path = gdir / "dark_vessel_alerts.geojson"
    slicks_path = gdir / "slick_alerts.geojson"

    vessels_path.write_text(json.dumps(_to_fc(annotated_vessels), indent=2), encoding="utf-8")
    dark_only = [v for v in annotated_vessels if v.get("ais_status") == "DARK_VESSEL"]
    dark_path.write_text(json.dumps(_to_fc(dark_only), indent=2), encoding="utf-8")
    slicks_path.write_text(json.dumps(_to_fc(fused_slicks), indent=2), encoding="utf-8")

    # Export GeoTIFFs on OCM-3 grid
    crs_str = f"EPSG:{scene.utm_epsg}"
    abund_path = gdir / "unmixing_abundances.tif"
    rx_path = gdir / "rx_anomaly.tif"

    p_bands, H_o, W_o = abund_map_ae.shape
    with rasterio.open(
        abund_path,
        "w",
        driver="GTiff",
        height=H_o,
        width=W_o,
        count=p_bands,
        dtype="float32",
        crs=crs_str,
        transform=scene.ocm_transform,
        nodata=np.nan,
    ) as dst:
        dst.write(abund_map_ae.astype(np.float32))

    with rasterio.open(
        rx_path,
        "w",
        driver="GTiff",
        height=H_o,
        width=W_o,
        count=1,
        dtype="float32",
        crs=crs_str,
        transform=scene.ocm_transform,
        nodata=np.nan,
    ) as dst:
        dst.write(rx_map.astype(np.float32), 1)

    return {
        "vessels_geojson": str(vessels_path),
        "dark_vessels_geojson": str(dark_path),
        "slicks_geojson": str(slicks_path),
        "unmixing_tif": str(abund_path),
        "rx_anomaly_tif": str(rx_path),
    }


def _downsample_for_plot(arr: np.ndarray, max_dim: int = 1200) -> np.ndarray:
    H, W = arr.shape[:2]
    step = max(1, max(H, W) // max_dim)
    return arr[::step, ::step] if arr.ndim == 2 else arr[::step, ::step, :]


def plot_01_aoi_overview(scene: MaritimeSceneData, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=300)
    hh_s = _downsample_for_plot(scene.sar_hh_db)
    hv_s = _downsample_for_plot(scene.sar_hv_db)
    split_s = _downsample_for_plot(scene.split_map_ocm)

    axes[0, 0].imshow(_stretch(hh_s), cmap="gray")
    axes[0, 0].set_title("EOS-04 SAR HH Backscatter (dB)")
    axes[0, 1].imshow(_stretch(hv_s), cmap="gray")
    axes[0, 1].set_title("EOS-04 SAR HV Cross-Pol (dB)")
    axes[0, 2].imshow(_make_ocm_rgb(scene.ocm_rrs, scene.ocm_wavelengths_nm, scene.ocean_mask_ocm))
    axes[0, 2].set_title("EOS-06 OCM-3 False/True Color")

    im_chl = axes[1, 0].imshow(np.log10(np.clip(scene.ocm_chl, 0.05, 100.0)), cmap="viridis")
    axes[1, 0].set_title("ISRO L2C-CHL (log10 mg/m³)")
    plt.colorbar(im_chl, ax=axes[1, 0], fraction=0.046)

    im_tsm = axes[1, 1].imshow(np.log10(np.clip(scene.ocm_tsm, 0.1, 200.0)), cmap="YlOrBr")
    axes[1, 1].set_title("ISRO L2C-TSM (log10 g/m³)")
    plt.colorbar(im_tsm, ax=axes[1, 1], fraction=0.046)

    axes[1, 2].imshow(split_s, cmap="Set2", vmin=0, vmax=3)
    axes[1, 2].set_title("Leak-Free 5×5 Macro-Block Splits (1:Tr, 2:Val, 3:Te)")

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"RADAR-HSI Multi-Sensor Overview: {scene.aoi_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_02_sar_vessels(
    scene: MaritimeSceneData,
    ca_vessels: List[Dict[str, Any]],
    os_vessels: List[Dict[str, Any]],
    verified_vessels: List[Dict[str, Any]],
    cnn_metrics: Dict[str, float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), dpi=300)
    H, W = scene.sar_hh_db.shape
    step = max(1, max(H, W) // 1200)
    bg = _stretch(scene.sar_hh_db[::step, ::step])

    axes[0].imshow(bg, cmap="gray")
    if ca_vessels:
        axes[0].scatter(
            [v["col"] / step for v in ca_vessels],
            [v["row"] / step for v in ca_vessels],
            s=18, facecolors="none", edgecolors="cyan", linewidths=0.8, label=f"CA-CFAR ({len(ca_vessels)})",
        )
    if os_vessels:
        axes[0].scatter(
            [v["col"] / step for v in os_vessels],
            [v["row"] / step for v in os_vessels],
            s=28, facecolors="none", edgecolors="yellow", linewidths=0.9, label=f"OS-CFAR ({len(os_vessels)})",
        )
    if verified_vessels:
        axes[0].scatter(
            [v["col"] / step for v in verified_vessels],
            [v["row"] / step for v in verified_vessels],
            s=36, marker="+", color="lime", linewidths=1.2, label=f"DualPol-CNN Verified ({len(verified_vessels)})",
        )
    axes[0].set_title("EOS-04 SAR Vessel Detection: CFAR vs. Dual-Pol CNN")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].axis("off")

    names = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    vals = [
        cnn_metrics.get("accuracy", 0.0),
        cnn_metrics.get("precision", 0.0),
        cnn_metrics.get("recall", 0.0),
        cnn_metrics.get("f1", 0.0),
        cnn_metrics.get("roc_auc", 0.0),
    ]
    bars = axes[1].bar(names, vals, color=["#4c72b0", "#55a868", "#c44e52", "#8172b3", "#ccb974"])
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Held-Out Test DualPolVesselCNN Verification Metrics")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_03_dark_vessel_ais(scene: MaritimeSceneData, ais_res: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)
    H, W = scene.sar_hh_db.shape
    step = max(1, max(H, W) // 1200)
    axes[0].imshow(_stretch(scene.sar_hh_db[::step, ::step]), cmap="gray")

    ann = ais_res.get("annotated_vessels", [])
    coop = [v for v in ann if v.get("ais_status") == "COOPERATIVE_AIS"]
    dark = [v for v in ann if v.get("ais_status") == "DARK_VESSEL"]
    spoof = ais_res.get("uncorrelated_ais", [])

    if coop:
        axes[0].scatter([v["col"] / step for v in coop], [v["row"] / step for v in coop], s=24, c="#2ca02c", label=f"Cooperative AIS ({len(coop)})")
    if dark:
        axes[0].scatter([v["col"] / step for v in dark], [v["row"] / step for v in dark], s=48, c="#d62728", marker="^", label=f"Dark Vessel Alert ({len(dark)})")
    axes[0].set_title("SAR-AIS Fleet Correlation (Controlled Stress Test)")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].axis("off")

    naive = ais_res["naive_uncompensated"]
    dopp = ais_res["doppler_hungarian"]
    metrics = ["Dark F1 (↑)", "False-Dark Rate (↓)", "Spoof Precision (↑)"]
    x = np.arange(len(metrics))
    w = 0.35
    v_n = [naive["dark_f1"], naive["false_dark_rate"], naive["spoof_precision"]]
    v_d = [dopp["dark_f1"], dopp["false_dark_rate"], dopp["spoof_precision"]]
    axes[1].bar(x - w / 2, v_n, w, label="Naive Nearest (No Doppler)", color="#c44e52")
    axes[1].bar(x + w / 2, v_d, w, label="Doppler-Compensated Hungarian", color="#4c72b0")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_title(f"Azimuth Doppler Compensation Impact (Spoof Pings={len(spoof)})")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_04_ocm3_spectroscopy(
    scene: MaritimeSceneData,
    cr_cube: np.ndarray,
    indices: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), dpi=300)
    wl = scene.ocm_wavelengths_nm
    valid = scene.ocean_mask_ocm & np.all(np.isfinite(scene.ocm_rrs), axis=0) & np.isfinite(scene.ocm_chl) & np.isfinite(scene.ocm_tsm)
    if valid.any():
        # Sample low-CHL/TSM clear vs high-CHL vs high-TSM pixels
        chl_v = scene.ocm_chl[valid]
        tsm_v = scene.ocm_tsm[valid]
        specs = scene.ocm_rrs[:, valid]
        crs = cr_cube[:, valid]

        clear_m = (chl_v <= np.percentile(chl_v, 25)) & (tsm_v <= np.percentile(tsm_v, 25))
        chl_m = chl_v >= np.percentile(chl_v, 85)
        tsm_m = tsm_v >= np.percentile(tsm_v, 85)

        for m, lbl, col in [(clear_m, "Clear Ocean", "#1f77b4"), (chl_m, "High CHL Shelf", "#2ca02c"), (tsm_m, "High Turbidity", "#d95f02")]:
            if m.any():
                axes[0].plot(wl, np.nanmean(crs[:, m], axis=1), "o-", label=lbl, color=col, linewidth=2)
    axes[0].set_xlabel("Wavelength (nm)")
    axes[0].set_ylabel("Continuum-Removed R_rs")
    axes[0].set_title("EOS-06 OCM-3 Continuum-Removed Spectra")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=9)

    im1 = axes[1].imshow(indices["flh"], cmap="RdYlGn")
    axes[1].set_title("Fluorescence Line Height (681 nm FLH)")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(np.clip(indices["turbidity_ratio"], 0.0, 2.5), cmap="magma")
    axes[2].set_title("Coastal Turbidity Ratio (620 / 555 nm)")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_05_unmixing_vs_gt(
    scene: MaritimeSceneData,
    unmix_res: Dict[str, Any],
    out_path: Path,
) -> None:
    ae_m = unmix_res["physics_ae_metrics"]
    abund = unmix_res["abund_map_ae"]
    chl_em = ae_m["chl_corr"]["best_endmember"]
    tsm_em = ae_m["tsm_corr"]["best_endmember"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), dpi=300)
    im0 = axes[0].imshow(abund[chl_em], cmap="YlGn", vmin=0, vmax=1)
    axes[0].set_title(f"PhysicsAE Endmember #{chl_em+1} (r={ae_m['chl_corr']['pearson_r']:.2f} vs CHL)")
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(abund[tsm_em], cmap="YlOrBr", vmin=0, vmax=1)
    axes[1].set_title(f"PhysicsAE Endmember #{tsm_em+1} (r={ae_m['tsm_corr']['pearson_r']:.2f} vs TSM)")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    m = scene.ocean_mask_ocm & np.isfinite(scene.ocm_tsm) & np.isfinite(abund[tsm_em])
    if m.any():
        pts_x = abund[tsm_em, m]
        pts_y = np.log10(np.clip(scene.ocm_tsm[m], 0.05, 200.0))
        idx = np.linspace(0, len(pts_x) - 1, min(2000, len(pts_x)), dtype=int)
        axes[2].scatter(pts_x[idx], pts_y[idx], s=8, alpha=0.4, color="#8c564b")
    axes[2].set_xlabel(f"Unmixed Endmember #{tsm_em+1} Abundance")
    axes[2].set_ylabel("ISRO L2C-TSM (log10 g/m³)")
    axes[2].set_title(f"Unmixing vs. ISRO L2C-TSM (SAD={ae_m['sad_rad']:.4f} rad)")
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_06_slick_gate(
    scene: MaritimeSceneData,
    rx_map: np.ndarray,
    fused_slicks: List[Dict[str, Any]],
    gate_counts: Dict[str, int],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)
    im0 = axes[0].imshow(np.log1p(np.clip(rx_map, 0, 200)), cmap="inferno")
    axes[0].set_title("OCM-3 RX Spectral Anomaly Score log(1+RX)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    inv_ocm = ~scene.ocm_transform
    colors = {
        "LOW_WIND_LOOKALIKE": ("#1f77b4", "o", "Low-Wind Rejected"),
        "BIOGENIC_ALGAL_LOOKALIKE": ("#2ca02c", "s", "Algal Bloom Rejected"),
        "VERIFIED_POLLUTION_ALERT": ("#ff2222", "*", "Verified Slick Alert"),
    }
    plotted = set()
    for s in fused_slicks:
        cf, rf = inv_ocm @ (s["utm_x"], s["utm_y"])
        col, mk, lbl = colors[s["final_classification"]]
        axes[0].scatter(cf - 0.5, rf - 0.5, c=col, marker=mk, s=90 if mk == "*" else 45, edgecolors="white", linewidths=0.7, label=lbl if lbl not in plotted else "")
        plotted.add(lbl)
    if plotted:
        axes[0].legend(loc="upper right", fontsize=8)
    axes[0].axis("off")

    cats = ["SAR Dark Spots", "Low-Wind Rejected", "Algal Rejected", "Verified Alerts"]
    vals = [
        gate_counts.get("total_sar_dark_spots", 0),
        gate_counts.get("low_wind_rejected", 0),
        gate_counts.get("biogenic_algal_rejected", 0),
        gate_counts.get("verified_pollution_alerts", 0),
    ]
    bars = axes[1].bar(cats, vals, color=["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728"])
    axes[1].set_ylabel("Region Count")
    axes[1].set_title("Multi-Sensor Physics Gate: False-Alarm Rejection")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, f"{int(b.get_height())}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_07_transformer_ablation(ablation_res: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)
    wl = ablation_res["wavelengths_nm"]
    imp = ablation_res["band_importance"]

    axes[0].bar([f"{int(w)}" for w in wl], imp, color="#4c72b0")
    axes[0].set_xlabel("OCM-3 Wavelength (nm)")
    axes[0].set_ylabel("Learned Gate Importance σ(w)")
    axes[0].set_title("Differentiable Band Selector Weights")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    ks = sorted(ablation_res["top_k_learned"].keys(), key=int)
    f1_learn = [ablation_res["top_k_learned"][k]["f1_macro"] for k in ks] + [ablation_res["all_bands"]["f1_macro"]]
    f1_uni = [ablation_res["top_k_uniform"][k]["f1_macro"] for k in ks] + [ablation_res["all_bands"]["f1_macro"]]
    labels = [f"Top-{k}" for k in ks] + [f"All ({len(wl)})"]

    axes[1].plot(labels, f1_learn, "s-", color="#2ca02c", linewidth=2, label="Learned Band Selector")
    axes[1].plot(labels, f1_uni, "o--", color="#c44e52", linewidth=2, label="Uniform Band Spacing")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Held-Out Test Macro F1")
    axes[1].set_title("Onboard Downlink Bandwidth Compression Ablation")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_08_onnx_benchmark(vessel_onnx: Dict[str, Any], spec_onnx: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    runtimes = ["PyTorch FP32", "ONNX FP32", "ONNX INT8"]
    v_lat = [vessel_onnx["pytorch_fp32"]["mean_ms"], vessel_onnx["onnx_fp32"]["mean_ms"], vessel_onnx["onnx_int8"]["mean_ms"]]
    s_lat = [spec_onnx["pytorch_fp32"]["mean_ms"], spec_onnx["onnx_fp32"]["mean_ms"], spec_onnx["onnx_int8"]["mean_ms"]]

    x = np.arange(len(runtimes))
    w = 0.35
    axes[0].bar(x - w / 2, v_lat, w, label="DualPolVesselCNN", color="#4c72b0")
    axes[0].bar(x + w / 2, s_lat, w, label="MaritimeSpectralTransformer", color="#55a868")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(runtimes)
    axes[0].set_ylabel("Mean CPU Latency (ms / tile)")
    axes[0].set_title("Edge ONNX Runtime CPU Latency Benchmark")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=9)

    drifts = [
        vessel_onnx["onnx_fp32"]["f1_drift"],
        vessel_onnx["onnx_int8"]["f1_drift"],
        spec_onnx["onnx_fp32"]["f1_drift"],
        spec_onnx["onnx_int8"]["f1_drift"],
    ]
    d_labels = ["Vessel FP32", "Vessel INT8", "Spectral FP32", "Spectral INT8"]
    cols = ["#4c72b0" if d <= 0.02 else "#d62728" for d in drifts]
    axes[1].bar(d_labels, drifts, color=cols)
    axes[1].axhline(0.02, color="red", linestyle="--", linewidth=1.5, label="Drift Guardrail (0.02)")
    axes[1].set_ylabel("|Δ F1| vs PyTorch")
    axes[1].set_title("ONNX Quantization Accuracy Drift Guardrail")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_09_zeroshot_panel(
    scene: MaritimeSceneData,
    verified_vessels: List[Dict[str, Any]],
    rx_map: np.ndarray,
    fused_slicks: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), dpi=300)
    H, W = scene.sar_hh_db.shape
    step = max(1, max(H, W) // 1200)
    axes[0].imshow(_stretch(scene.sar_hh_db[::step, ::step]), cmap="gray")
    if verified_vessels:
        axes[0].scatter([v["col"] / step for v in verified_vessels], [v["row"] / step for v in verified_vessels], s=25, facecolors="none", edgecolors="lime", label=f"Verified Vessels ({len(verified_vessels)})")
        axes[0].legend(loc="upper right", fontsize=9)
    axes[0].set_title(f"{scene.aoi_name}: Zero-Shot EOS-04 SAR Detections")
    axes[0].axis("off")

    axes[1].imshow(_make_ocm_rgb(scene.ocm_rrs, scene.ocm_wavelengths_nm, scene.ocean_mask_ocm))
    axes[1].set_title("Zero-Shot EOS-06 OCM-3 Ocean View")
    axes[1].axis("off")

    im2 = axes[2].imshow(np.log1p(np.clip(rx_map, 0, 200)), cmap="inferno")
    axes[2].set_title(f"Zero-Shot RX Anomaly & Slick Alerts ({sum(1 for s in fused_slicks if s['final_classification']=='VERIFIED_POLLUTION_ALERT')})")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    fig.suptitle("Zero-Shot Transfer: Andaman & Nicobar / Malacca Approach", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
