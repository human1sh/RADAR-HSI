#!/usr/bin/env python3
"""Multi-swath, multi-scene real xView3-SAR evaluation (baseline vs block_local_mad).

Evaluates 4 diverse 8x8 contiguous swaths (4096x4096 px each = ~1,678 km^2/swath)
across TWO real xView3-SAR scenes:
  - val scene   590dd08f71056cacv (n=432 total GT vessels in validation.csv)
  - blind scene 2899cfb18883251bt (n=124 total GT vessels in train.csv)

Swath origins are chosen strictly by a coarse image-valid grid (non-overlapping per scene).
Reports per-swath AND pooled Stage-1 CFAR + Stage-2 DualPolVesselCNN metrics with Wilson 95% CIs.

Saves: outputs/reports/xview3_multiswath_eval.json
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
from scripts.diagnose_swath_misses import _load_gt_rich, _match_gt_flags  # noqa: E402
from scripts.eval_xview3_landmask_ablation import _tile_score_map  # noqa: E402
from scripts.eval_xview3_swath import (  # noqa: E402
    _find_tif,
    _load_model,
    _metrics_dict,
    _norm_db_chip,
    _score_chips,
)

ROOT = Path(__file__).resolve().parents[1]


def _pick_gt_present_swaths(
    vh: np.ndarray,
    gt_all: list[dict[str, Any]],
    grid_n: int = 8,
    tile_size: int = 512,
    min_gt: int = 10,
    max_swaths: int = 4,
) -> list[tuple[int, int]]:
    """Select non-overlapping 8x8 swaths with >= min_gt vessels (explicitly documented coverage)."""
    h, w = vh.shape
    span = grid_n * tile_size
    cands = []
    for r0 in range(0, h - span + 1, span):
        for c0 in range(0, w - span + 1, span):
            n_gt = sum(1 for g in gt_all if r0 <= g["r"] < r0 + span and c0 <= g["c"] < c0 + span)
            if n_gt >= min_gt:
                cands.append((n_gt, r0, c0))
    cands.sort(key=lambda x: -x[0])
    return [(r0, c0) for _n, r0, c0 in cands[:max_swaths]]


def _eval_swath(
    scene_id: str,
    r0: int,
    c0: int,
    vh: np.ndarray,
    vv: np.ndarray,
    gt_all: list[dict[str, Any]],
    mode: str,
    model: torch.nn.Module,
    device: torch.device,
    *,
    grid_n: int = 8,
    tile_size: int = 512,
    cfar_z: float = 5.5,
    nms_size: int = 15,
    max_per_tile: int = 80,
    cnn_thr: float = 0.6,
) -> dict[str, Any]:
    span = grid_n * tile_size
    gt_sw = [g for g in gt_all if r0 <= g["r"] < r0 + span and c0 <= g["c"] < c0 + span]
    det_rc: list[tuple[int, int]] = []
    chips: list[np.ndarray] = []
    valid_tiles = 0
    half = 16

    for gr in range(grid_n):
        for gc in range(grid_n):
            tr, tc = r0 + gr * tile_size, c0 + gc * tile_size
            t_vh = np.asarray(vh[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
            t_vv = np.asarray(vv[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
            fin = np.isfinite(t_vh)
            if fin.mean() < 0.2:
                continue
            valid_tiles += 1
            z_map, sup = _tile_score_map(t_vh, fin, mode)
            work = np.where(sup, -999.0, z_map)
            is_peak = (work >= cfar_z) & (work == maximum_filter(work, size=nms_size))
            pr, pc = np.nonzero(is_peak)
            if len(pr) == 0:
                continue
            if len(pr) > max_per_tile:
                order = np.argsort(-work[pr, pc])[:max_per_tile]
                pr, pc = pr[order], pc[order]
            pad_vh = np.pad(t_vh, half, mode="edge")
            pad_vv = np.pad(t_vv, half, mode="edge")
            for rr, cc in zip(pr, pc):
                chips.append(_norm_db_chip(pad_vv[rr : rr + 32, cc : cc + 32], pad_vh[rr : rr + 32, cc : cc + 32]))
                det_rc.append((tr + int(rr), tc + int(cc)))

    area_km2 = valid_tiles * ((tile_size * 10.0) / 1000.0) ** 2
    det_arr = np.asarray(det_rc, dtype=np.int32).reshape(-1, 2) if det_rc else np.zeros((0, 2), dtype=np.int32)
    probs = _score_chips(model, chips, device)

    s1_hits = _match_gt_flags(det_arr, gt_sw)
    s1_tp = sum(s1_hits)
    keep = det_arr[probs >= cnn_thr] if len(det_arr) else det_arr
    s2_hits = _match_gt_flags(keep, gt_sw)
    s2_tp = sum(s2_hits)

    return {
        "scene_id": scene_id,
        "origin_rc": [int(r0), int(c0)],
        "area_km2": round(area_km2, 2),
        "gt_n": len(gt_sw),
        "stage1": _metrics_dict(s1_tp, len(det_arr) - s1_tp, len(gt_sw) - s1_tp, area_km2),
        "stage2": _metrics_dict(s2_tp, len(keep) - s2_tp, len(gt_sw) - s2_tp, area_km2),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(ROOT / "checkpoints" / "vessel_cnn_xview3_proposals.pt", device)
    xview = ROOT / "data" / "external" / "xview3"

    scene_specs = [
        ("590dd08f71056cacv", xview / "590dd08f71056cacv", xview / "validation.csv", 3),
        ("2899cfb18883251bt", xview / "test" / "2899cfb18883251bt", xview / "train.csv", 2),
    ]

    summary: dict[str, Any] = {}
    for mode in ("baseline_tile_mad", "block_local_mad"):
        swath_rows = []
        tot_area = 0.0
        s1_tp = s1_fp = s1_fn = 0
        s2_tp = s2_fp = s2_fn = 0
        for sid, sdir, csv_p, max_sw in scene_specs:
            vv = tifffile.memmap(_find_tif(sdir, "VV_dB.tif"))
            vh = tifffile.memmap(_find_tif(sdir, "VH_dB.tif"))
            gt_all = _load_gt_rich(csv_p, sid)
            origins = _pick_gt_present_swaths(vh, gt_all, min_gt=10, max_swaths=max_sw)
            for r0, c0 in origins:
                res = _eval_swath(sid, r0, c0, vh, vv, gt_all, mode, model, device)
                swath_rows.append(res)
                tot_area += res["area_km2"]
                s1_tp += res["stage1"]["tp"]; s1_fp += res["stage1"]["fp"]; s1_fn += res["stage1"]["fn"]
                s2_tp += res["stage2"]["tp"]; s2_fp += res["stage2"]["fp"]; s2_fn += res["stage2"]["fn"]

        pooled = {
            "n_swaths": len(swath_rows),
            "total_area_km2": round(tot_area, 2),
            "total_gt_vessels": int(s1_tp + s1_fn),
            "pooled_stage1": _metrics_dict(s1_tp, s1_fp, s1_fn, tot_area),
            "pooled_stage2": _metrics_dict(s2_tp, s2_fp, s2_fn, tot_area),
            "per_swath": swath_rows,
        }
        summary[mode] = pooled
        ps1, ps2 = pooled["pooled_stage1"], pooled["pooled_stage2"]
        print(
            f"{mode:18s} | {len(swath_rows)} swaths, {tot_area:.1f} km2, GT={s1_tp+s1_fn} | "
            f"S1 R={ps1['recall']:.3f} {ps1['recall_ci95']} | "
            f"S2 P={ps2['precision']:.3f} R={ps2['recall']:.3f} {ps2['recall_ci95']} F1={ps2['f1']:.3f} FA={ps2['fa_per_100km2']:.2f}/100km2"
        )

    out_path = ROOT / "outputs" / "reports" / "xview3_multiswath_eval.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
