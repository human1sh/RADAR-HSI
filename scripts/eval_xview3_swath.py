#!/usr/bin/env python3
"""Unbiased contiguous-swath (8x8 = 64 tiles) evaluation on real xView3-SAR scenes.

Fixes the tile-sampling caveat directly: ZERO ground-truth-centered tile selection.
Places a pure contiguous 8x8 grid (4096x4096 px = 1,677.7 km^2 at 10 m/px) centered
in the valid ocean region of each scene (strictly label-free placement).

Compares:
  1. CA-CFAR only (VH_dB, z=5.5)
  2. OLD CNN (GT-chip trained, checkpoints/vessel_cnn_xview3.pt, thr=0.5)
  3. NEW CNN (CFAR-proposal trained + hard neg, checkpoints/vessel_cnn_xview3_proposals.pt, thr=0.6)

Saves: outputs/reports/xview3_swath_eval.json
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from scipy.ndimage import maximum_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.radar.vessel_cnn import DualPolVesselCNN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _norm_db_chip(ch_vv: np.ndarray, ch_vh: np.ndarray) -> np.ndarray:
    vv_n = np.clip((np.nan_to_num(ch_vv, nan=-34.0) + 34.0) / 42.0, 0.0, 1.5)
    vh_n = np.clip((np.nan_to_num(ch_vh, nan=-38.0) + 38.0) / 42.0, 0.0, 1.5)
    return np.stack([vv_n, vh_n], axis=0).astype(np.float32)


def _find_tif(scene_dir: Path, name: str) -> Path:
    p = scene_dir / name
    if p.exists():
        return p
    hits = list(scene_dir.rglob(name))
    if not hits:
        raise FileNotFoundError(f"Could not find {name} under {scene_dir}")
    return hits[0]


def _load_gt_points(labels_csv: Path, scene_id: str) -> tuple[np.ndarray, np.ndarray]:
    vessels, rigs = [], []
    with labels_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("scene_id") != scene_id:
                continue
            try:
                r = int(round(float(row["detect_scene_row"])))
                c = int(round(float(row["detect_scene_column"])))
            except (KeyError, ValueError, TypeError):
                continue
            is_v = str(row.get("is_vessel", "")).strip().lower() in ("true", "1", "yes")
            if is_v:
                vessels.append((r, c))
            else:
                rigs.append((r, c))
    return (
        np.asarray(vessels, dtype=np.int32).reshape(-1, 2),
        np.asarray(rigs, dtype=np.int32).reshape(-1, 2),
    )


def _match_points(det_rc: np.ndarray, gt_rc: np.ndarray, radius_px: float = 12.0) -> tuple[int, int, int]:
    if len(det_rc) == 0:
        return 0, 0, len(gt_rc)
    if len(gt_rc) == 0:
        return 0, len(det_rc), 0
    matched_gt = np.zeros(len(gt_rc), dtype=bool)
    gt_f = gt_rc.astype(np.float64)
    det_f = det_rc.astype(np.float64)
    tp = 0
    r2 = radius_px * radius_px
    for r, c in det_f:
        d2 = (gt_f[:, 0] - r) ** 2 + (gt_f[:, 1] - c) ** 2
        d2[matched_gt] = 1e18
        idx = int(np.argmin(d2))
        if d2[idx] <= r2:
            tp += 1
            matched_gt[idx] = True
    return tp, len(det_rc) - tp, int((~matched_gt).sum())


def _metrics_dict(tp: int, fp: int, fn: int, area_km2: float) -> dict[str, Any]:
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(prec, 4),
        "precision_ci95": wilson_ci95(tp, tp + fp),
        "recall": round(rec, 4),
        "recall_ci95": wilson_ci95(tp, tp + fn),
        "f1": round(f1, 4),
        "fa_per_100km2": round(100.0 * fp / max(1e-6, area_km2), 3),
    }


def _find_contiguous_grid_origin(
    vh: np.ndarray, grid_n: int, tile_size: int
) -> tuple[int, int]:
    """Label-free selection of a contiguous (grid_n*tile_size)^2 swath with highest valid fraction."""
    h, w = vh.shape
    span = grid_n * tile_size
    if h <= span or w <= span:
        return 0, 0
    # Sample a small set of candidate origins on a coarse stride (strictly image-only, no GT)
    r_cands = [int(f * (h - span)) for f in (0.25, 0.4, 0.5, 0.6)]
    c_cands = [int(f * (w - span)) for f in (0.25, 0.4, 0.5, 0.6)]
    best_origin = (max(0, (h - span) // 2), max(0, (w - span) // 2))
    best_valid = -1.0
    for r0 in r_cands:
        for c0 in c_cands:
            sub = np.asarray(vh[r0 : r0 + span : 32, c0 : c0 + span : 32], dtype=np.float32)
            frac = float(np.isfinite(sub).mean())
            if frac > best_valid:
                best_valid = frac
                best_origin = (r0, c0)
    return best_origin


def _load_model(ckpt_path: Path, device: torch.device) -> DualPolVesselCNN:
    model = DualPolVesselCNN().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def _score_chips(model: DualPolVesselCNN, chips: list[np.ndarray], device: torch.device) -> np.ndarray:
    if not chips:
        return np.zeros(0, dtype=np.float32)
    x = torch.from_numpy(np.stack(chips, axis=0)).to(device)
    scores = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            logits = model(x[i : i + 256])
            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            scores.append(probs)
    return np.concatenate(scores, axis=0)


def eval_swath(
    *,
    label: str,
    scene_id: str,
    scene_dir: Path,
    labels_csv: Path,
    old_model: DualPolVesselCNN,
    new_model: DualPolVesselCNN,
    device: torch.device,
    grid_n: int = 8,
    tile_size: int = 512,
    cfar_z: float = 5.5,
    old_thr: float = 0.5,
    new_thr: float = 0.6,
    px_m: float = 10.0,
) -> dict[str, Any]:
    vv = tifffile.memmap(_find_tif(scene_dir, "VV_dB.tif"))
    vh = tifffile.memmap(_find_tif(scene_dir, "VH_dB.tif"))
    vessels, _rigs = _load_gt_points(labels_csv, scene_id)

    span = grid_n * tile_size
    r0, c0 = _find_contiguous_grid_origin(vh, grid_n, tile_size)
    r1, c1 = r0 + span, c0 + span

    # Ground-truth vessels strictly inside the contiguous swath
    in_swath = (
        (vessels[:, 0] >= r0)
        & (vessels[:, 0] < r1)
        & (vessels[:, 1] >= c0)
        & (vessels[:, 1] < c1)
    ) if len(vessels) else np.zeros(0, dtype=bool)
    gt_swath = vessels[in_swath] if len(vessels) else np.zeros((0, 2), dtype=np.int32)

    all_det_rc: list[tuple[int, int]] = []
    all_chips: list[np.ndarray] = []
    half = 16
    valid_tiles = 0

    for gr in range(grid_n):
        for gc in range(grid_n):
            tr = r0 + gr * tile_size
            tc = c0 + gc * tile_size
            t_vh = np.asarray(vh[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
            t_vv = np.asarray(vv[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
            finite = np.isfinite(t_vh)
            if finite.mean() < 0.2:
                continue
            valid_tiles += 1
            vals = t_vh[finite]
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            sigma = max(mad, 0.5)
            thr = med + cfar_z * sigma

            work = np.where(finite, t_vh, -999.0)
            is_peak = (work >= thr) & (work == maximum_filter(work, size=15))
            pr, pc = np.nonzero(is_peak)
            if len(pr) == 0:
                continue
            # Keep strongest peaks per tile to avoid land-edge explosion
            if len(pr) > 80:
                order = np.argsort(-work[pr, pc])[:80]
                pr, pc = pr[order], pc[order]

            pad_vh = np.pad(t_vh, half, mode="edge")
            pad_vv = np.pad(t_vv, half, mode="edge")
            for rr, cc in zip(pr, pc):
                chip_vv = pad_vv[rr : rr + 32, cc : cc + 32]
                chip_vh = pad_vh[rr : rr + 32, cc : cc + 32]
                all_chips.append(_norm_db_chip(chip_vv, chip_vh))
                all_det_rc.append((tr + int(rr), tc + int(cc)))

    area_km2 = valid_tiles * ((tile_size * px_m) / 1000.0) ** 2
    det_arr = np.asarray(all_det_rc, dtype=np.int32).reshape(-1, 2) if all_det_rc else np.zeros((0, 2), dtype=np.int32)

    p_old = _score_chips(old_model, all_chips, device)
    p_new = _score_chips(new_model, all_chips, device)

    cfar_tp, cfar_fp, cfar_fn = _match_points(det_arr, gt_swath)
    old_arr = det_arr[p_old >= old_thr] if len(det_arr) else det_arr
    old_tp, old_fp, old_fn = _match_points(old_arr, gt_swath)
    new_arr = det_arr[p_new >= new_thr] if len(det_arr) else det_arr
    new_tp, new_fp, new_fn = _match_points(new_arr, gt_swath)

    return {
        "split": label,
        "scene_id": scene_id,
        "grid": f"{grid_n}x{grid_n}",
        "origin_rc": [int(r0), int(c0)],
        "valid_tiles": int(valid_tiles),
        "area_km2": round(area_km2, 2),
        "gt_vessels_in_swath": int(len(gt_swath)),
        "cfar_proposals": int(len(det_arr)),
        "cfar_z": cfar_z,
        "old_cnn_thr": old_thr,
        "new_cnn_thr": new_thr,
        "cfar_only": _metrics_dict(cfar_tp, cfar_fp, cfar_fn, area_km2),
        "old_cnn": _metrics_dict(old_tp, old_fp, old_fn, area_km2),
        "new_cnn": _metrics_dict(new_tp, new_fp, new_fn, area_km2),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    old_ckpt = ROOT / "checkpoints" / "vessel_cnn_xview3.pt"
    new_ckpt = ROOT / "checkpoints" / "vessel_cnn_xview3_proposals.pt"
    old_model = _load_model(old_ckpt, device)
    new_model = _load_model(new_ckpt, device)

    xview = ROOT / "data" / "external" / "xview3"
    val_res = eval_swath(
        label="val_contiguous_swath",
        scene_id="590dd08f71056cacv",
        scene_dir=xview / "590dd08f71056cacv",
        labels_csv=xview / "validation.csv",
        old_model=old_model,
        new_model=new_model,
        device=device,
    )
    test_res = eval_swath(
        label="blind_test_contiguous_swath",
        scene_id="2899cfb18883251bt",
        scene_dir=xview / "test" / "2899cfb18883251bt",
        labels_csv=xview / "train.csv",
        old_model=old_model,
        new_model=new_model,
        device=device,
    )

    out = {
        "evaluation_type": "UNBIASED_CONTIGUOUS_SWATH_8X8",
        "note": (
            "Zero ground-truth-centered tile selection. Contiguous 8x8 grid (4096x4096 px) "
            "placed strictly by valid-pixel fraction. Blind test uses train.csv GT."
        ),
        "results": [val_res, test_res],
    }
    out_path = ROOT / "outputs" / "reports" / "xview3_swath_eval.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for r in out["results"]:
        print(f"=== {r['split']} ({r['scene_id']}) | area={r['area_km2']} km2 | GT={r['gt_vessels_in_swath']} ===")
        for k in ("cfar_only", "old_cnn", "new_cnn"):
            m = r[k]
            print(
                f"  {k:10s}: P={m['precision']:.3f} {m['precision_ci95']} | "
                f"R={m['recall']:.3f} {m['recall_ci95']} | F1={m['f1']:.3f} | "
                f"FA/100km2={m['fa_per_100km2']:.2f} (TP={m['tp']}, FP={m['fp']}, FN={m['fn']})"
            )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
