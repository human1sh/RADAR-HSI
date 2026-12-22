#!/usr/bin/env python3
"""Unbiased contiguous-swath (8x8) operating-point sweep for DualPolVesselCNN (proposals).

Shows the exact Precision / Recall / FA-per-100km2 trade-off across:
  - High-Recall Cueing (lower z / lower CNN threshold)
  - Balanced Watch
  - High-Precision Interdiction (default z=5.5, thr=0.60)

Saves: outputs/reports/xview3_swath_operating_points.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from scipy.ndimage import maximum_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_xview3_swath import (  # noqa: E402
    _find_contiguous_grid_origin,
    _find_tif,
    _load_gt_points,
    _load_model,
    _match_points,
    _metrics_dict,
    _norm_db_chip,
    _score_chips,
)

ROOT = Path(__file__).resolve().parents[1]


def sweep_scene(
    *,
    label: str,
    scene_id: str,
    scene_dir: Path,
    labels_csv: Path,
    model: torch.nn.Module,
    device: torch.device,
    grid_n: int = 8,
    tile_size: int = 512,
    px_m: float = 10.0,
) -> dict[str, Any]:
    vv = tifffile.memmap(_find_tif(scene_dir, "VV_dB.tif"))
    vh = tifffile.memmap(_find_tif(scene_dir, "VH_dB.tif"))
    vessels, _rigs = _load_gt_points(labels_csv, scene_id)
    span = grid_n * tile_size
    r0, c0 = _find_contiguous_grid_origin(vh, grid_n, tile_size)
    r1, c1 = r0 + span, c0 + span

    in_swath = (
        (vessels[:, 0] >= r0) & (vessels[:, 0] < r1) & (vessels[:, 1] >= c0) & (vessels[:, 1] < c1)
        if len(vessels)
        else np.zeros(0, dtype=bool)
    )
    gt_swath = vessels[in_swath] if len(vessels) else np.zeros((0, 2), dtype=np.int32)

    rows = []
    half = 16
    for cfar_z in (4.5, 5.5):
        all_det_rc: list[tuple[int, int]] = []
        all_chips: list[np.ndarray] = []
        valid_tiles = 0
        for gr in range(grid_n):
            for gc in range(grid_n):
                tr, tc = r0 + gr * tile_size, c0 + gc * tile_size
                t_vh = np.asarray(vh[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
                t_vv = np.asarray(vv[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
                finite = np.isfinite(t_vh)
                if finite.mean() < 0.2:
                    continue
                valid_tiles += 1
                vals = t_vh[finite]
                med = float(np.median(vals))
                sigma = max(float(np.median(np.abs(vals - med))) * 1.4826, 0.5)
                work = np.where(finite, t_vh, -999.0)
                is_peak = (work >= med + cfar_z * sigma) & (work == maximum_filter(work, size=15))
                pr, pc = np.nonzero(is_peak)
                if len(pr) == 0:
                    continue
                if len(pr) > 100:
                    order = np.argsort(-work[pr, pc])[:100]
                    pr, pc = pr[order], pc[order]
                pad_vh = np.pad(t_vh, half, mode="edge")
                pad_vv = np.pad(t_vv, half, mode="edge")
                for rr, cc in zip(pr, pc):
                    all_chips.append(_norm_db_chip(pad_vv[rr : rr + 32, cc : cc + 32], pad_vh[rr : rr + 32, cc : cc + 32]))
                    all_det_rc.append((tr + int(rr), tc + int(cc)))

        area_km2 = valid_tiles * ((tile_size * px_m) / 1000.0) ** 2
        det_arr = np.asarray(all_det_rc, dtype=np.int32).reshape(-1, 2) if all_det_rc else np.zeros((0, 2), dtype=np.int32)
        probs = _score_chips(model, all_chips, device)

        for thr in (0.20, 0.35, 0.50, 0.60, 0.75):
            keep = det_arr[probs >= thr] if len(det_arr) else det_arr
            tp, fp, fn = _match_points(keep, gt_swath)
            m = _metrics_dict(tp, fp, fn, area_km2)
            rows.append({"cfar_z": cfar_z, "cnn_thr": thr, "area_km2": round(area_km2, 2), **m})

    return {"split": label, "scene_id": scene_id, "gt_vessels_in_swath": int(len(gt_swath)), "points": rows}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(ROOT / "checkpoints" / "vessel_cnn_xview3_proposals.pt", device)
    xview = ROOT / "data" / "external" / "xview3"

    val_res = sweep_scene(
        label="val_contiguous_swath",
        scene_id="590dd08f71056cacv",
        scene_dir=xview / "590dd08f71056cacv",
        labels_csv=xview / "validation.csv",
        model=model,
        device=device,
    )
    test_res = sweep_scene(
        label="blind_test_contiguous_swath",
        scene_id="2899cfb18883251bt",
        scene_dir=xview / "test" / "2899cfb18883251bt",
        labels_csv=xview / "train.csv",
        model=model,
        device=device,
    )

    out = {"evaluation_type": "UNBIASED_CONTIGUOUS_SWATH_8X8_PR_SWEEP", "results": [val_res, test_res]}
    out_path = ROOT / "outputs" / "reports" / "xview3_swath_operating_points.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for r in out["results"]:
        print(f"=== {r['split']} ({r['scene_id']}) | GT={r['gt_vessels_in_swath']} ===")
        for pt in r["points"]:
            print(
                f"  z={pt['cfar_z']:.1f} thr={pt['cnn_thr']:.2f} | "
                f"P={pt['precision']:.3f} | R={pt['recall']:.3f} | F1={pt['f1']:.3f} | "
                f"FA/100km2={pt['fa_per_100km2']:.2f} (TP={pt['tp']}, FP={pt['fp']})"
            )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
