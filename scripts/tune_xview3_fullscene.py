#!/usr/bin/env python3
"""Sweep CFAR threshold (cfar_z) and CNN score threshold on full-scene xView3-SAR.

Evaluates 590dd08f71056cacv (48 tiles, 1,258.3 km^2) across (cfar_z, cnn_thr)
to find the optimal whole-scene Precision / Recall / F1 / FA-per-100km^2 operating point.
Saves: outputs/reports/xview3_fullscene_sweep.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from scipy.ndimage import maximum_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_xview3_fullscene import _find_tif, _load_gt_points, _match_points, _norm_db_chip  # noqa: E402
from src.radar.vessel_cnn import DualPolVesselCNN  # noqa: E402


def main() -> None:
    ckpt_path = Path("checkpoints/vessel_cnn_xview3.pt")
    model = DualPolVesselCNN()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()

    scene_id = "590dd08f71056cacv"
    scene_dir = Path("data/external/xview3/590dd08f71056cacv")
    labels_csv = Path("data/external/xview3/validation.csv")
    tile_size = 512
    max_tiles = 48

    vv = tifffile.memmap(_find_tif(scene_dir, "VV_dB.tif"))
    vh = tifffile.memmap(_find_tif(scene_dir, "VH_dB.tif"))
    h, w = vh.shape
    vessels, rigs = _load_gt_points(labels_csv, scene_id)

    rng = np.random.default_rng(42)
    all_pts = np.vstack([vessels, rigs]) if len(rigs) else vessels
    tile_origins: set[tuple[int, int]] = set()
    sel = rng.choice(len(all_pts), size=min(max_tiles // 2, len(all_pts)), replace=False)
    for idx in sel:
        tr = int(np.clip((all_pts[idx, 0] // tile_size) * tile_size, 0, max(0, h - tile_size)))
        tc = int(np.clip((all_pts[idx, 1] // tile_size) * tile_size, 0, max(0, w - tile_size)))
        tile_origins.add((tr, tc))
    while len(tile_origins) < max_tiles:
        tr = int(rng.integers(0, max(1, (h - tile_size) // tile_size))) * tile_size
        tc = int(rng.integers(0, max(1, (w - tile_size) // tile_size))) * tile_size
        tile_origins.add((tr, tc))

    # Extract proposals once at low cfar_z = 4.0 and score with CNN once
    tiles_data = []
    total_valid_px = 0
    for tr, tc in sorted(tile_origins):
        sub_vh = np.asarray(vh[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
        fin = np.isfinite(sub_vh)
        if fin.mean() < 0.5:
            continue
        sub_vv = np.asarray(vv[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
        total_valid_px += int(fin.sum())
        bg = sub_vh[fin]
        med = float(np.median(bg))
        sigma = max(float(np.percentile(bg, 75) - np.percentile(bg, 25)) / 1.349, 0.5)
        z = (np.nan_to_num(sub_vh, nan=med) - med) / sigma
        peaks = (z >= 4.0) & (z == maximum_filter(z, size=15)) & fin
        pr, pc = np.where(peaks)
        probs = np.zeros(0, dtype=np.float32)
        pz = np.zeros(0, dtype=np.float32)
        det_rc = np.zeros((0, 2), dtype=np.int32)
        if len(pr) > 0:
            pz = z[pr, pc]
            det_rc = np.stack([pr + tr, pc + tc], axis=1)
            chips = []
            for lr, lc in zip(pr, pc):
                r0, c0 = max(0, lr - 16), max(0, lc - 16)
                r1, c1 = min(tile_size, lr + 16), min(tile_size, lc + 16)
                cvv = np.full((32, 32), np.nan, dtype=np.float32)
                cvh = np.full((32, 32), np.nan, dtype=np.float32)
                cvv[: r1 - r0, : c1 - c0] = sub_vv[r0:r1, c0:c1]
                cvh[: r1 - r0, : c1 - c0] = sub_vh[r0:r1, c0:c1]
                chips.append(_norm_db_chip(cvv, cvh))
            with torch.no_grad():
                probs = torch.sigmoid(model(torch.from_numpy(np.stack(chips, axis=0)))).numpy().ravel()
        vm = (vessels[:, 0] >= tr) & (vessels[:, 0] < tr + tile_size) & (vessels[:, 1] >= tc) & (vessels[:, 1] < tc + tile_size)
        tiles_data.append((det_rc, pz, probs, vessels[vm]))

    area_km2 = total_valid_px * 100.0 / 1e6
    rows = []
    for cz in (4.0, 4.5, 5.0, 5.5):
        for ct in (0.0, 0.15, 0.25, 0.35, 0.50):
            tp = fp = fn = 0
            for det_rc, pz, probs, gt_v in tiles_data:
                keep = (pz >= cz) & (probs >= ct)
                t, f, n = _match_points(det_rc[keep], gt_v)
                tp += t; fp += f; fn += n
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            fa100 = fp / max(area_km2, 1e-6) * 100.0
            rows.append({
                "cfar_z": cz, "cnn_thr": ct,
                "precision": round(prec, 4), "recall": round(rec, 4),
                "f1": round(f1, 4), "fa_per_100km2": round(fa100, 2),
                "tp": tp, "fp": fp, "fn": fn,
            })

    best = max(rows, key=lambda r: r["f1"])
    out_path = Path("outputs/reports/xview3_fullscene_sweep.json")
    out_path.write_text(json.dumps({"scene_id": scene_id, "area_km2": round(area_km2, 2), "best_f1": best, "grid": rows}, indent=2))
    print(f"Area: {area_km2:.1f} km² | BEST F1: z={best['cfar_z']} cnn>={best['cnn_thr']} -> P={best['precision']:.3f} R={best['recall']:.3f} F1={best['f1']:.3f} FA/100km²={best['fa_per_100km2']:.2f}")
    for r in sorted(rows, key=lambda x: -x["f1"])[:6]:
        print(f"  z={r['cfar_z']:.1f} cnn>={r['cnn_thr']:.2f} | P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} FA/100km²={r['fa_per_100km2']:.2f}")


if __name__ == "__main__":
    main()
