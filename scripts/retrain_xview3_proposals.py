#!/usr/bin/env python3
"""Retrain DualPolVesselCNN on real CFAR proposals + hard negatives (3-way split).

Strict split:
  - Train:      b1844cde847a3942v (validation.csv, 722 GT + mined CFAR proposals)
  - Val:        590dd08f71056cacv (validation.csv, 640 GT — threshold selection)
  - Blind test: 2899cfb18883251bt (train.csv, 196 GT — 100% untouched)

Saves:
  - checkpoints/vessel_cnn_xview3_proposals.pt
  - outputs/reports/xview3_proposal_retrain.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
import torch.nn as nn
from scipy.ndimage import maximum_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_xview3_fullscene import _find_tif, _load_gt_points, _match_points, _norm_db_chip  # noqa: E402
from src.radar.vessel_cnn import DualPolVesselCNN  # noqa: E402


def _extract_chip_from_tile(sub_vv: np.ndarray, sub_vh: np.ndarray, lr: int, lc: int, size: int = 32) -> np.ndarray:
    h, w = sub_vh.shape
    half = size // 2
    r0, c0 = max(0, lr - half), max(0, lc - half)
    r1, c1 = min(h, lr + half), min(w, lc + half)
    cvv = np.full((size, size), np.nan, dtype=np.float32)
    cvh = np.full((size, size), np.nan, dtype=np.float32)
    cvv[: r1 - r0, : c1 - c0] = sub_vv[r0:r1, c0:c1]
    cvh[: r1 - r0, : c1 - c0] = sub_vh[r0:r1, c0:c1]
    return _norm_db_chip(cvv, cvh)


def _extract_scene_tiles(
    scene_id: str,
    scene_dir: Path,
    labels_csv: Path,
    max_tiles: int = 64,
    tile_size: int = 512,
    cfar_z: float = 4.0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], float]:
    vv = tifffile.memmap(_find_tif(scene_dir, "VV_dB.tif"))
    vh = tifffile.memmap(_find_tif(scene_dir, "VH_dB.tif"))
    h, w = vh.shape
    vessels, rigs = _load_gt_points(labels_csv, scene_id)
    all_pts = np.vstack([vessels, rigs]) if len(rigs) else vessels

    rng = np.random.default_rng(seed)
    origins: set[tuple[int, int]] = set()
    if len(all_pts) > 0:
        sel = rng.choice(len(all_pts), size=min((max_tiles * 3) // 4, len(all_pts)), replace=False)
        for idx in sel:
            tr = int(np.clip((all_pts[idx, 0] // tile_size) * tile_size, 0, max(0, h - tile_size)))
            tc = int(np.clip((all_pts[idx, 1] // tile_size) * tile_size, 0, max(0, w - tile_size)))
            origins.add((tr, tc))
    tries = 0
    while len(origins) < max_tiles and tries < max_tiles * 10:
        tries += 1
        tr = int(rng.integers(0, max(1, (h - tile_size) // tile_size))) * tile_size
        tc = int(rng.integers(0, max(1, (w - tile_size) // tile_size))) * tile_size
        origins.add((tr, tc))

    tiles = []
    valid_px = 0
    for tr, tc in sorted(origins):
        sub_vh = np.asarray(vh[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
        fin = np.isfinite(sub_vh)
        if fin.mean() < 0.5:
            continue
        sub_vv = np.asarray(vv[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
        valid_px += int(fin.sum())

        bg = sub_vh[fin]
        med = float(np.median(bg))
        sigma = max(float(np.percentile(bg, 75) - np.percentile(bg, 25)) / 1.349, 0.5)
        z = (np.nan_to_num(sub_vh, nan=med) - med) / sigma
        peaks = (z >= cfar_z) & (z == maximum_filter(z, size=15)) & fin
        pr, pc = np.where(peaks)

        det_rc = np.stack([pr + tr, pc + tc], axis=1) if len(pr) else np.zeros((0, 2), dtype=np.int32)
        pz = z[pr, pc].astype(np.float32) if len(pr) else np.zeros(0, dtype=np.float32)
        chips = (
            np.stack([_extract_chip_from_tile(sub_vv, sub_vh, int(lr), int(lc)) for lr, lc in zip(pr, pc)], axis=0)
            if len(pr)
            else np.zeros((0, 2, 32, 32), dtype=np.float32)
        )

        vm = (vessels[:, 0] >= tr) & (vessels[:, 0] < tr + tile_size) & (vessels[:, 1] >= tc) & (vessels[:, 1] < tc + tile_size) if len(vessels) else np.zeros(0, bool)
        gt_v = vessels[vm] if len(vessels) else np.zeros((0, 2), dtype=np.int32)

        # Label each CFAR proposal: 1 if within 12 px of any GT vessel, else 0 (hard negative)
        labels = np.zeros(len(det_rc), dtype=np.float32)
        if len(det_rc) > 0 and len(gt_v) > 0:
            for i, (r, c) in enumerate(det_rc):
                if np.min((gt_v[:, 0] - r) ** 2 + (gt_v[:, 1] - c) ** 2) <= 144.0:
                    labels[i] = 1.0

        tiles.append({"det_rc": det_rc, "pz": pz, "chips": chips, "labels": labels, "gt_v": gt_v})
    return tiles, valid_px * 100.0 / 1e6


def _eval_model(
    model: DualPolVesselCNN,
    tiles: list[dict[str, Any]],
    area_km2: float,
    cfar_z: float = 5.5,
    cnn_thr: float = 0.5,
) -> dict[str, Any]:
    tp = fp = fn = 0
    model.eval()
    for t in tiles:
        det_rc, pz, chips, gt_v = t["det_rc"], t["pz"], t["chips"], t["gt_v"]
        if len(chips) > 0:
            with torch.no_grad():
                probs = torch.sigmoid(model(torch.from_numpy(chips))).numpy().ravel()
            keep = (pz >= cfar_z) & (probs >= cnn_thr)
            det = det_rc[keep]
        else:
            det = np.zeros((0, 2), dtype=np.int32)
        a, b, c = _match_points(det, gt_v)
        tp += a; fp += b; fn += c
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "cfar_z": cfar_z,
        "cnn_thr": cnn_thr,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fa_per_100km2": round(fp / max(area_km2, 1e-6) * 100.0, 2),
        "tp": tp, "fp": fp, "fn": fn,
    }


def _augment(x: torch.Tensor) -> torch.Tensor:
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[3])
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[2])
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        x = torch.rot90(x, k, dims=[2, 3])
    return x


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    print("[1/4] Mining real CFAR proposals on TRAIN (b1844cde847a3942v)...")
    tr_tiles, tr_area = _extract_scene_tiles(
        "b1844cde847a3942v",
        Path("data/external/xview3/train/b1844cde847a3942v"),
        Path("data/external/xview3/validation.csv"),
        max_tiles=96,
        cfar_z=4.0,
        seed=42,
    )
    X_tr = np.concatenate([t["chips"] for t in tr_tiles if len(t["chips"]) > 0], axis=0)
    y_tr = np.concatenate([t["labels"] for t in tr_tiles if len(t["labels"]) > 0], axis=0)
    n_pos = int(y_tr.sum())
    n_neg = len(y_tr) - n_pos
    print(f"      Mined {len(y_tr)} proposals ({n_pos} pos vessels, {n_neg} hard neg) across {tr_area:.1f} km²")

    print("[2/4] Extracting VAL (590dd08f71056cacv) & BLIND TEST (2899cfb18883251bt, train.csv)...")
    va_tiles, va_area = _extract_scene_tiles(
        "590dd08f71056cacv",
        Path("data/external/xview3/590dd08f71056cacv"),
        Path("data/external/xview3/validation.csv"),
        max_tiles=48,
        cfar_z=4.0,
        seed=42,
    )
    te_tiles, te_area = _extract_scene_tiles(
        "2899cfb18883251bt",
        Path("data/external/xview3/test/2899cfb18883251bt"),
        Path("data/external/xview3/train.csv"),
        max_tiles=48,
        cfar_z=4.0,
        seed=42,
    )
    print(f"      Val: {sum(len(t['gt_v']) for t in va_tiles)} GT vessels / {va_area:.1f} km² | Test: {sum(len(t['gt_v']) for t in te_tiles)} GT vessels / {te_area:.1f} km²")

    # Baseline (old GT-chip-only checkpoint)
    old_model = DualPolVesselCNN()
    old_ckpt = torch.load("checkpoints/vessel_cnn_xview3.pt", map_location="cpu")
    old_model.load_state_dict(old_ckpt["model_state_dict"] if "model_state_dict" in old_ckpt else old_ckpt)
    old_val = _eval_model(old_model, va_tiles, va_area, cfar_z=5.5, cnn_thr=0.5)
    old_test = _eval_model(old_model, te_tiles, te_area, cfar_z=5.5, cnn_thr=0.5)

    # Fine-tune new model on real mined CFAR proposals + hard negatives
    print("[3/4] Fine-tuning DualPolVesselCNN on real CFAR proposals + hard negatives...")
    model = DualPolVesselCNN()
    model.load_state_dict(old_ckpt["model_state_dict"] if "model_state_dict" in old_ckpt else old_ckpt)
    pos_weight = torch.tensor([min(max(n_neg / max(n_pos, 1), 1.0), 12.0)], dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)

    X_t = torch.from_numpy(X_tr)
    y_t = torch.from_numpy(y_tr)
    bs = 128
    best_f1 = -1.0
    best_state = None
    best_cfg = (5.0, 0.5)
    for ep in range(1, 21):
        model.train()
        perm = torch.randperm(len(X_t))
        for i in range(0, len(X_t), bs):
            idx = perm[i : i + bs]
            xb = _augment(X_t[idx])
            yb = y_t[idx]
            opt.zero_grad()
            loss = crit(model(xb).squeeze(-1), yb)
            loss.backward()
            opt.step()
        # Validate best threshold on val scene only
        for cz in (4.5, 5.0, 5.5):
            for ct in (0.4, 0.5, 0.6, 0.7):
                r = _eval_model(model, va_tiles, va_area, cfar_z=cz, cnn_thr=ct)
                if r["f1"] > best_f1:
                    best_f1 = r["f1"]
                    best_cfg = (cz, ct)
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    ckpt_out = Path("checkpoints/vessel_cnn_xview3_proposals.pt")
    torch.save({"model_state_dict": best_state, "val_best_cfg": best_cfg, "val_best_f1": best_f1}, ckpt_out)

    new_val = _eval_model(model, va_tiles, va_area, cfar_z=best_cfg[0], cnn_thr=best_cfg[1])
    new_test = _eval_model(model, te_tiles, te_area, cfar_z=best_cfg[0], cnn_thr=best_cfg[1])

    # Pure CFAR baseline on same tiles for reference
    cfar_val = _eval_model(model, va_tiles, va_area, cfar_z=5.5, cnn_thr=0.0)
    cfar_test = _eval_model(model, te_tiles, te_area, cfar_z=5.5, cnn_thr=0.0)

    print("[4/4] === RESULTS (WHOLE-SCENE 3-WAY SPLIT) ===")
    print(f"  VAL (590dd08f, {va_area:.1f} km²):")
    print(f"    CFAR only       : P={cfar_val['precision']:.3f} R={cfar_val['recall']:.3f} F1={cfar_val['f1']:.3f} FA/100km²={cfar_val['fa_per_100km2']:.2f}")
    print(f"    OLD CNN (chips) : P={old_val['precision']:.3f} R={old_val['recall']:.3f} F1={old_val['f1']:.3f} FA/100km²={old_val['fa_per_100km2']:.2f}")
    print(f"    NEW CNN (props) : P={new_val['precision']:.3f} R={new_val['recall']:.3f} F1={new_val['f1']:.3f} FA/100km²={new_val['fa_per_100km2']:.2f} (z={best_cfg[0]}, thr={best_cfg[1]})")
    print(f"  BLIND TEST (2899cfb1, {te_area:.1f} km², train.csv GT):")
    print(f"    CFAR only       : P={cfar_test['precision']:.3f} R={cfar_test['recall']:.3f} F1={cfar_test['f1']:.3f} FA/100km²={cfar_test['fa_per_100km2']:.2f}")
    print(f"    OLD CNN (chips) : P={old_test['precision']:.3f} R={old_test['recall']:.3f} F1={old_test['f1']:.3f} FA/100km²={old_test['fa_per_100km2']:.2f}")
    print(f"    NEW CNN (props) : P={new_test['precision']:.3f} R={new_test['recall']:.3f} F1={new_test['f1']:.3f} FA/100km²={new_test['fa_per_100km2']:.2f} (z={best_cfg[0]}, thr={best_cfg[1]})")

    out_path = Path("outputs/reports/xview3_proposal_retrain.json")
    out_path.write_text(json.dumps({
        "train_scene": "b1844cde847a3942v",
        "train_proposals": {"total": int(len(y_tr)), "pos": n_pos, "neg": n_neg, "area_km2": round(tr_area, 2)},
        "val_scene": "590dd08f71056cacv",
        "val_area_km2": round(va_area, 2),
        "blind_test_scene": "2899cfb18883251bt",
        "blind_test_area_km2": round(te_area, 2),
        "selected_cfg_on_val": {"cfar_z": best_cfg[0], "cnn_thr": best_cfg[1]},
        "val": {"cfar_only": cfar_val, "old_cnn_chips": old_val, "new_cnn_proposals": new_val},
        "blind_test": {"cfar_only": cfar_test, "old_cnn_chips": old_test, "new_cnn_proposals": new_test},
    }, indent=2))


if __name__ == "__main__":
    main()
