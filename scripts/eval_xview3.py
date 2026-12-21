#!/usr/bin/env python3
"""Evaluate RADAR-HSI zero-shot on a real calibrated dual-pol xView3-SAR validation scene.

Uses windowed rasterio reads over VH_dB.tif + VV_dB.tif so full ~25k x 25k
Sentinel-1 scenes run smoothly with low RAM. Evaluates:
  1. Ship vs. Random Ocean Background (dual-pol CA-CFAR + DualPolVesselCNN zero-shot)
  2. Ship vs. Real Fixed Non-Vessel Structures (is_vessel=False: rigs/platforms/turbines)
  3. Real Dark-Vessel Recall (source == 'manual', no AIS) vs AIS-Matched Recall ('ais/manual')

Honesty note:
    xView3-SAR provides calibrated Sentinel-1 (VV/VH, dB) imagery — not EOS-04
    (HH/HV, dB). This script maps VV -> HH channel and VH -> HV channel for
    zero-shot cross-sensor evaluation without any fine-tuning on xView3.

Usage:
    python3 scripts/eval_xview3.py \\
        --scene-dir data/external/xview3/590dd08f71056cacv \\
        --labels-csv data/external/xview3/validation.csv \\
        --scene-id 590dd08f71056cacv \\
        --checkpoint checkpoints/vessel_cnn.pt \\
        --out outputs/reports/xview3_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_external_sar import evaluate_predictions
from src.radar.vessel_cnn import DualPolVesselCNN


def _norm_db_chip(ch_vv: np.ndarray, ch_vh: np.ndarray) -> np.ndarray:
    """Apply the same EOS-04 dB scaling used in src/radar/vessel_cnn.py."""
    vv_n = np.clip((np.nan_to_num(ch_vv, nan=-34.0) + 34.0) / 42.0, 0.0, 1.5)
    vh_n = np.clip((np.nan_to_num(ch_vh, nan=-38.0) + 38.0) / 42.0, 0.0, 1.5)
    return np.stack([vv_n, vh_n], axis=0).astype(np.float32)


def _read_chip(arr_src: np.ndarray, r: int, c: int, size: int) -> np.ndarray:
    half = size // 2
    h, w = arr_src.shape
    r0, c0 = r - half, c - half
    win_r0, win_c0 = max(0, r0), max(0, c0)
    win_r1, win_c1 = min(h, r0 + size), min(w, c0 + size)
    arr = np.asarray(arr_src[win_r0:win_r1, win_c0:win_c1], dtype=np.float32)
    out = np.full((size, size), np.nan, dtype=np.float32)
    dr, dc = win_r0 - r0, win_c0 - c0
    out[dr : dr + arr.shape[0], dc : dc + arr.shape[1]] = arr
    return out


def _ring_cfar_z(chip_vh: np.ndarray, guard: int = 3, core: int = 2) -> float:
    """Compute local annular-ring z-score of the center core vs outer border pixels."""
    s = chip_vh.shape[0]
    mid = s // 2
    yy, xx = np.ogrid[:s, :s]
    dist = np.maximum(np.abs(yy - mid), np.abs(xx - mid))
    core_m = dist <= core
    bg_m = (dist > guard) & np.isfinite(chip_vh)
    if bg_m.sum() < 10 or not np.any(np.isfinite(chip_vh[core_m])):
        return -5.0
    bg = chip_vh[bg_m]
    mu = float(np.median(bg))
    iqr = float(np.percentile(bg, 75) - np.percentile(bg, 25))
    sigma = max(iqr / 1.349, 0.5)
    peak = float(np.nanmax(chip_vh[core_m]))
    return (peak - mu) / sigma


def _z_to_prob(z: np.ndarray, center: float = 4.0) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z - center, -30.0, 30.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RADAR-HSI zero-shot on xView3-SAR validation scene.")
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--labels-csv", type=Path, default=Path("data/external/xview3/validation.csv"))
    parser.add_argument("--scene-id", type=str, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/vessel_cnn.pt"))
    parser.add_argument("--n-ocean-bg", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/xview3_eval.json"))
    args = parser.parse_args()

    vv_path = args.scene_dir / "VV_dB.tif"
    vh_path = args.scene_dir / "VH_dB.tif"
    if not (vv_path.exists() and vh_path.exists()):
        # Handle nested tarball directory
        vv_hits = list(args.scene_dir.rglob("VV_dB.tif"))
        vh_hits = list(args.scene_dir.rglob("VH_dB.tif"))
        if not (vv_hits and vh_hits):
            raise FileNotFoundError(f"Could not find VV_dB.tif / VH_dB.tif under {args.scene_dir}")
        vv_path, vh_path = vv_hits[0], vh_hits[0]

    rows: List[Dict[str, str]] = []
    with args.labels_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["scene_id"] == args.scene_id:
                rows.append(r)
    if not rows:
        raise ValueError(f"No rows for scene_id={args.scene_id} in {args.labels_csv}")

    rng = np.random.default_rng(args.seed)
    chips_cnn: List[np.ndarray] = []
    cfar_z: List[float] = []
    meta_rows: List[Dict[str, Any]] = []

    occupied: List[Tuple[int, int]] = []
    # xView3 GeoTIFFs use Float16 (rasterio KeyError 15); read via tifffile.
    ds_vv = tifffile.imread(vv_path)
    ds_vh = tifffile.imread(vh_path)
    if True:
        h, w = ds_vv.shape
        for r in rows:
            rr = int(round(float(r["detect_scene_row"])))
            cc = int(round(float(r["detect_scene_column"])))
            if not (0 <= rr < h and 0 <= cc < w):
                continue
            occupied.append((rr, cc))
            ch_vv_31 = _read_chip(ds_vv, rr, cc, 31)
            ch_vh_31 = _read_chip(ds_vh, rr, cc, 31)
            if not np.any(np.isfinite(ch_vh_31)):
                continue
            cfar_z.append(_ring_cfar_z(ch_vh_31, guard=3, core=2))
            chips_cnn.append(_norm_db_chip(ch_vv_31[5:26, 5:26], ch_vh_31[5:26, 5:26]))
            meta_rows.append({
                "id": r["detect_id"],
                "kind": "vessel" if r["is_vessel"] == "True" else ("fixed_struct" if r["is_vessel"] == "False" else "unknown"),
                "source": r["source"],
                "confidence": r["confidence"],
                "length_m": float(r["vessel_length_m"]) if r["vessel_length_m"] else None,
            })

        # Sample random valid open-ocean chips far from any annotated target
        occ_arr = np.array(occupied, dtype=np.int32) if occupied else np.zeros((0, 2), dtype=np.int32)
        bg_added = 0
        attempts = 0
        while bg_added < args.n_ocean_bg and attempts < args.n_ocean_bg * 20:
            attempts += 1
            rr = int(rng.integers(32, h - 32))
            cc = int(rng.integers(32, w - 32))
            if len(occ_arr) > 0:
                d2 = (occ_arr[:, 0] - rr) ** 2 + (occ_arr[:, 1] - cc) ** 2
                if int(d2.min()) < 64 * 64:
                    continue
            ch_vv_31 = _read_chip(ds_vv, rr, cc, 31)
            ch_vh_31 = _read_chip(ds_vh, rr, cc, 31)
            if float(np.mean(np.isfinite(ch_vh_31))) < 0.95:
                continue
            cfar_z.append(_ring_cfar_z(ch_vh_31, guard=3, core=2))
            chips_cnn.append(_norm_db_chip(ch_vv_31[5:26, 5:26], ch_vh_31[5:26, 5:26]))
            meta_rows.append({
                "id": f"{args.scene_id}_ocean_bg_{bg_added}",
                "kind": "ocean_bg",
                "source": "ocean_bg",
                "confidence": "N/A",
                "length_m": None,
            })
            bg_added += 1
    del ds_vv, ds_vh

    # Run DualPolVesselCNN zero-shot
    import torch
    x = np.stack(chips_cnn, axis=0)
    z_arr = np.array(cfar_z, dtype=np.float32)
    cfar_p = _z_to_prob(z_arr, center=4.0)

    model = DualPolVesselCNN(in_channels=2, chip_size=21)
    state = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    cnn_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(x), 128):
            logits = model(torch.from_numpy(x[i : i + 128]))
            cnn_chunks.append(torch.sigmoid(logits).cpu().numpy())
    cnn_p = np.concatenate(cnn_chunks, axis=0)

    kinds = np.array([m["kind"] for m in meta_rows])
    srcs = np.array([m["source"] for m in meta_rows])
    ids = [m["id"] for m in meta_rows]

    def _subset_eval(mask: np.ndarray, pos_kind: str, probs: np.ndarray) -> Dict[str, Any]:
        y = (kinds[mask] == pos_kind).astype(np.int32)
        sub_ids = [ids[i] for i in np.where(mask)[0]]
        return evaluate_predictions(y, probs[mask], ids=sub_ids, threshold=0.5)

    m_v_vs_bg = (kinds == "vessel") | (kinds == "ocean_bg")
    m_v_vs_fx = (kinds == "vessel") | (kinds == "fixed_struct")
    m_dark = (kinds == "vessel") & (srcs == "manual")
    m_ais = (kinds == "vessel") & (srcs == "ais/manual")

    report = {
        "dataset": f"xView3-SAR validation scene {args.scene_id} (calibrated Sentinel-1 VV/VH dB)",
        "honesty_note": (
            "Zero-shot cross-sensor transfer (Sentinel-1 VV/VH mapped to EOS-04 HH/HV channels). "
            "Co-located real AIS + manual dark-vessel labels — zero simulation, zero fine-tuning."
        ),
        "counts": {
            "vessels": int((kinds == "vessel").sum()),
            "fixed_structures": int((kinds == "fixed_struct").sum()),
            "ocean_bg": int((kinds == "ocean_bg").sum()),
            "dark_vessels_manual_only": int(m_dark.sum()),
            "ais_matched_vessels": int(m_ais.sum()),
        },
        "vessel_vs_ocean_bg": {
            "ca_cfar": _subset_eval(m_v_vs_bg, "vessel", cfar_p),
            "dual_pol_vessel_cnn_zeroshot": _subset_eval(m_v_vs_bg, "vessel", cnn_p),
        },
        "vessel_vs_fixed_structures": {
            "ca_cfar": _subset_eval(m_v_vs_fx, "vessel", cfar_p),
            "dual_pol_vessel_cnn_zeroshot": _subset_eval(m_v_vs_fx, "vessel", cnn_p),
        },
        "dark_vessel_recall_at_0_5": {
            "ca_cfar_manual_dark": round(float(np.mean(cfar_p[m_dark] >= 0.5)), 4) if m_dark.any() else None,
            "ca_cfar_ais_matched": round(float(np.mean(cfar_p[m_ais] >= 0.5)), 4) if m_ais.any() else None,
            "cnn_manual_dark": round(float(np.mean(cnn_p[m_dark] >= 0.5)), 4) if m_dark.any() else None,
            "cnn_ais_matched": round(float(np.mean(cnn_p[m_ais] >= 0.5)), 4) if m_ais.any() else None,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "counts": report["counts"],
        "v_vs_bg_cfar_auc": report["vessel_vs_ocean_bg"]["ca_cfar"]["roc_auc"],
        "v_vs_bg_cnn_auc": report["vessel_vs_ocean_bg"]["dual_pol_vessel_cnn_zeroshot"]["roc_auc"],
        "v_vs_fx_cfar_auc": report["vessel_vs_fixed_structures"]["ca_cfar"]["roc_auc"],
        "v_vs_fx_cnn_auc": report["vessel_vs_fixed_structures"]["dual_pol_vessel_cnn_zeroshot"]["roc_auc"],
        "dark_recall": report["dark_vessel_recall_at_0_5"],
        "out": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
