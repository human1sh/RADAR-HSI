#!/usr/bin/env python3
"""Label-free SAR coastal/land-mask background estimation ablation on xView3-SAR.

Tests whether removing bright coastal/land-mass contamination from the CFAR background
median/MAD estimator rescues the missed >=100 m harbor/coastal hulls diagnosed in
`outputs/reports/xview3_miss_diagnosis.json`, without changing the CNN checkpoint.

Compares on the exact same label-free 8x8 val swath (590dd08f71056cacv, n=132 GT):
  1. baseline_tile_mad     : original tile-wide median/MAD (z=5.5, nms=15, cap=80)
  2. ocean_lower70_mad     : tile median/MAD estimated on pixels <= p70 (open-water trim)
  3. sar_landmask_bg_only  : morphological SAR land-mass mask excluded from bg stats only
  4. sar_landmask_plus_int : same bg mask + erode(land, 3px) interior false-alarm suppression
  5. block_local_mad       : 64x64 sub-block median/MAD (isolates coast from water)

Saves: outputs/reports/xview3_landmask_ablation.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    binary_opening,
    label as nd_label,
    maximum_filter,
    uniform_filter,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.diagnose_swath_misses import _len_bin, _load_gt_rich, _match_gt_flags  # noqa: E402
from scripts.eval_xview3_swath import (  # noqa: E402
    _find_contiguous_grid_origin,
    _find_tif,
    _load_model,
    _metrics_dict,
    _norm_db_chip,
    _score_chips,
    wilson_ci95,
)

ROOT = Path(__file__).resolve().parents[1]


def _estimate_sar_land_mask(t_vh: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """Label-free SAR land-mass detector using smoothed VH backscatter + component area.

    Land regions form large contiguous bright patches (>= 400 px at 10 m/px = 4 ha),
    whereas vessels (even >= 100 m) occupy small isolated clusters (< 150 px).
    """
    filled = np.where(finite, t_vh, -35.0)
    smooth = uniform_filter(filled, size=9)
    # Use adaptive lower-half ocean floor + 6 dB, clamped to physical C-band VH range
    vals = t_vh[finite]
    ocean_ref = float(np.percentile(vals, 35))
    thr = float(np.clip(ocean_ref + 6.0, -21.0, -14.0))
    raw_land = finite & (smooth > thr)
    if not raw_land.any():
        return np.zeros_like(finite, dtype=bool)
    clean = binary_opening(raw_land, iterations=2)
    clean = binary_closing(clean, iterations=2)
    labeled, n_cc = nd_label(clean)
    if n_cc == 0:
        return np.zeros_like(finite, dtype=bool)
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= 400
    keep[0] = False
    return keep[labeled]


def _tile_score_map(t_vh: np.ndarray, finite: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (z_score_map, suppress_mask) for a 512x512 VH tile."""
    suppress = ~finite
    if mode == "baseline_tile_mad":
        vals = t_vh[finite]
        med = float(np.median(vals))
        sig = max(float(np.median(np.abs(vals - med))) * 1.4826, 0.5)
        z = np.where(finite, (t_vh - med) / sig, -999.0)
        return z, suppress

    if mode == "ocean_lower70_mad":
        vals = t_vh[finite]
        cutoff = float(np.percentile(vals, 70))
        ocean_vals = vals[vals <= cutoff]
        if len(ocean_vals) < 100:
            ocean_vals = vals
        med = float(np.median(ocean_vals))
        sig = max(float(np.median(np.abs(ocean_vals - med))) * 1.4826, 0.5)
        z = np.where(finite, (t_vh - med) / sig, -999.0)
        return z, suppress

    if mode in ("sar_landmask_bg_only", "sar_landmask_plus_int"):
        land = _estimate_sar_land_mask(t_vh, finite)
        ocean = finite & (~land)
        ocean_vals = t_vh[ocean] if ocean.sum() >= 500 else t_vh[finite]
        med = float(np.median(ocean_vals))
        sig = max(float(np.median(np.abs(ocean_vals - med))) * 1.4826, 0.5)
        z = np.where(finite, (t_vh - med) / sig, -999.0)
        if mode == "sar_landmask_plus_int" and land.any():
            interior = binary_erosion(land, iterations=3)
            suppress = suppress | interior
        return z, suppress

    if mode == "block_local_mad":
        h, w = t_vh.shape
        bs = 64
        z = np.full((h, w), -999.0, dtype=np.float32)
        g_vals = t_vh[finite]
        g_med = float(np.median(g_vals))
        g_sig = max(float(np.median(np.abs(g_vals - g_med))) * 1.4826, 0.5)
        for rr in range(0, h, bs):
            for cc in range(0, w, bs):
                bf = finite[rr : rr + bs, cc : cc + bs]
                if bf.sum() < 200:
                    bmed, bsig = g_med, g_sig
                else:
                    bv = t_vh[rr : rr + bs, cc : cc + bs][bf]
                    # Trim upper 20% inside block to resist bright target/quay inflation
                    cut = float(np.percentile(bv, 80))
                    obv = bv[bv <= cut]
                    if len(obv) < 100:
                        obv = bv
                    bmed = float(np.median(obv))
                    bsig = max(float(np.median(np.abs(obv - bmed))) * 1.4826, 0.5)
                sub = t_vh[rr : rr + bs, cc : cc + bs]
                z[rr : rr + bs, cc : cc + bs] = np.where(bf, (sub - bmed) / bsig, -999.0)
        return z, suppress

    raise ValueError(f"Unknown mode: {mode}")


def _eval_mode(
    mode: str,
    vh: np.ndarray,
    vv: np.ndarray,
    gt_swath: list[dict[str, Any]],
    model: torch.nn.Module,
    device: torch.device,
    *,
    r0: int,
    c0: int,
    grid_n: int = 8,
    tile_size: int = 512,
    cfar_z: float = 5.5,
    nms_size: int = 15,
    max_per_tile: int = 80,
    cnn_thr: float = 0.6,
) -> dict[str, Any]:
    det_rc: list[tuple[int, int]] = []
    chips: list[np.ndarray] = []
    half = 16
    valid_tiles = 0

    for gr in range(grid_n):
        for gc in range(grid_n):
            tr, tc = r0 + gr * tile_size, c0 + gc * tile_size
            t_vh = np.asarray(vh[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
            t_vv = np.asarray(vv[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
            fin = np.isfinite(t_vh)
            if fin.mean() < 0.2:
                continue
            valid_tiles += 1
            z_map, suppress = _tile_score_map(t_vh, fin, mode)
            work = np.where(suppress, -999.0, z_map)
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

    # Stage-1 CFAR
    s1_hits = _match_gt_flags(det_arr, gt_swath)
    s1_tp = sum(s1_hits)
    s1_fp = len(det_arr) - s1_tp
    s1_fn = len(gt_swath) - s1_tp

    # Breakdown for >=100m and HIGH confidence
    len_tot: Counter[str] = Counter()
    len_hit: Counter[str] = Counter()
    conf_tot: Counter[str] = Counter()
    conf_hit: Counter[str] = Counter()
    for g, h in zip(gt_swath, s1_hits):
        lb = _len_bin(g["length_m"])
        len_tot[lb] += 1
        conf_tot[g["confidence"]] += 1
        if h:
            len_hit[lb] += 1
            conf_hit[g["confidence"]] += 1

    # Stage-2 CNN
    keep_arr = det_arr[probs >= cnn_thr] if len(det_arr) else det_arr
    s2_hits = _match_gt_flags(keep_arr, gt_swath)
    s2_tp = sum(s2_hits)
    s2_fp = len(keep_arr) - s2_tp
    s2_fn = len(gt_swath) - s2_tp

    s2_len_hit: Counter[str] = Counter()
    for g, h in zip(gt_swath, s2_hits):
        if h:
            s2_len_hit[_len_bin(g["length_m"])] += 1

    return {
        "mode": mode,
        "area_km2": round(area_km2, 2),
        "cfar_proposals": int(len(det_arr)),
        "stage1_cfar": _metrics_dict(s1_tp, s1_fp, s1_fn, area_km2),
        "stage1_ge100m": {
            "hit": int(len_hit[">=100m"]),
            "total": int(len_tot[">=100m"]),
            "recall": round(len_hit[">=100m"] / max(1, len_tot[">=100m"]), 4),
        },
        "stage1_high_conf": {
            "hit": int(conf_hit["HIGH"]),
            "total": int(conf_tot["HIGH"]),
            "recall": round(conf_hit["HIGH"] / max(1, conf_tot["HIGH"]), 4),
        },
        "stage2_new_cnn": _metrics_dict(s2_tp, s2_fp, s2_fn, area_km2),
        "stage2_ge100m": {
            "hit": int(s2_len_hit[">=100m"]),
            "total": int(len_tot[">=100m"]),
            "recall": round(s2_len_hit[">=100m"] / max(1, len_tot[">=100m"]), 4),
        },
        "stage1_recall_ci95": wilson_ci95(s1_tp, len(gt_swath)),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(ROOT / "checkpoints" / "vessel_cnn_xview3_proposals.pt", device)
    xview = ROOT / "data" / "external" / "xview3"
    val_id = "590dd08f71056cacv"
    val_dir = xview / val_id
    vv = tifffile.memmap(_find_tif(val_dir, "VV_dB.tif"))
    vh = tifffile.memmap(_find_tif(val_dir, "VH_dB.tif"))
    gt_all = _load_gt_rich(xview / "validation.csv", val_id)

    grid_n, tile_size = 8, 512
    span = grid_n * tile_size
    r0, c0 = _find_contiguous_grid_origin(vh, grid_n, tile_size)
    gt_swath = [g for g in gt_all if r0 <= g["r"] < r0 + span and c0 <= g["c"] < c0 + span]

    modes = [
        "baseline_tile_mad",
        "ocean_lower70_mad",
        "sar_landmask_bg_only",
        "sar_landmask_plus_int",
        "block_local_mad",
    ]
    results = []
    for mode in modes:
        res = _eval_mode(mode, vh, vv, gt_swath, model, device, r0=r0, c0=c0, grid_n=grid_n, tile_size=tile_size)
        results.append(res)
        s1, s2 = res["stage1_cfar"], res["stage2_new_cnn"]
        print(
            f"{mode:22s} | S1: TP={s1['tp']:2d}/{len(gt_swath)} R={s1['recall']:.3f} (>=100m {res['stage1_ge100m']['hit']}/{res['stage1_ge100m']['total']}, HIGH {res['stage1_high_conf']['hit']}/{res['stage1_high_conf']['total']}) prop={res['cfar_proposals']:4d} "
            f"| S2: P={s2['precision']:.3f} R={s2['recall']:.3f} F1={s2['f1']:.3f} FA={s2['fa_per_100km2']:.2f}/100km2 (>=100m {res['stage2_ge100m']['hit']}/{res['stage2_ge100m']['total']})"
        )

    out = {
        "val_scene_id": val_id,
        "origin_rc": [int(r0), int(c0)],
        "grid": f"{grid_n}x{grid_n}",
        "gt_vessels_in_swath": len(gt_swath),
        "note": "No external DEM/WorldCover file exists for xView3 scene folders; land mask is derived strictly label-free from VH_dB backscatter + morphology.",
        "results": results,
    }
    out_path = ROOT / "outputs" / "reports" / "xview3_landmask_ablation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
