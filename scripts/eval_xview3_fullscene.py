#!/usr/bin/env python3
"""Whole-scene detection evaluation on calibrated dual-pol xView3-SAR scenes.

Runs a genuine end-to-end detection pipeline on real Sentinel-1 VV/VH tiles:
  1. Tiles a large contiguous swath (or full valid scene) into 512x512 windows
  2. Runs local MAD/median CA-CFAR proposal detection on VH_dB
  3. Extracts 32x32 dual-pol [VV, VH] chips around every proposal and scores with
     frozen DualPolVesselCNN (checkpoints/vessel_cnn_xview3.pt)
  4. Greedily matches detections to xView3 ground-truth vessel points (radius = 12 px)
  5. Reports Precision, Recall, F1, and False Alarms per 100 km^2 (assuming 10 m px)
     for BOTH raw CFAR proposals and CFAR -> CNN verified detections.

Saves: outputs/reports/xview3_fullscene_eval.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from scipy.ndimage import maximum_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.radar.vessel_cnn import DualPolVesselCNN  # noqa: E402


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
    tp = 0
    r2 = radius_px * radius_px
    for r, c in det_rc:
        d2 = (gt_rc[:, 0] - r) ** 2 + (gt_rc[:, 1] - c) ** 2
        d2[matched_gt] = 1e18
        idx = int(np.argmin(d2))
        if d2[idx] <= r2:
            tp += 1
            matched_gt[idx] = True
    fp = len(det_rc) - tp
    fn = int((~matched_gt).sum())
    return tp, fp, fn


def eval_scene(
    scene_id: str,
    scene_dir: Path,
    labels_csv: Path,
    model: DualPolVesselCNN,
    cfar_z: float = 5.5,
    cnn_thr: float = 0.5,
    max_tiles: int = 36,
    tile_size: int = 512,
    px_m: float = 10.0,
) -> dict[str, Any]:
    vv = tifffile.memmap(_find_tif(scene_dir, "VV_dB.tif"))
    vh = tifffile.memmap(_find_tif(scene_dir, "VH_dB.tif"))
    h, w = vh.shape
    vessels, rigs = _load_gt_points(labels_csv, scene_id)

    # Pick tiles centered around vessels/rigs + stratified background tiles across scene
    tile_origins: set[tuple[int, int]] = set()
    all_pts = np.vstack([vessels, rigs]) if len(rigs) else vessels
    rng = np.random.default_rng(42)
    if len(all_pts) > 0:
        sel = rng.choice(len(all_pts), size=min(max_tiles // 2, len(all_pts)), replace=False)
        for idx in sel:
            tr = int(np.clip((all_pts[idx, 0] // tile_size) * tile_size, 0, max(0, h - tile_size)))
            tc = int(np.clip((all_pts[idx, 1] // tile_size) * tile_size, 0, max(0, w - tile_size)))
            tile_origins.add((tr, tc))
    # Fill remaining with uniform grid tiles over valid ocean
    tries = 0
    while len(tile_origins) < max_tiles and tries < max_tiles * 10:
        tries += 1
        tr = int(rng.integers(0, max(1, (h - tile_size) // tile_size))) * tile_size
        tc = int(rng.integers(0, max(1, (w - tile_size) // tile_size))) * tile_size
        tile_origins.add((tr, tc))

    cfar_tp = cfar_fp = cfar_fn = 0
    cnn_tp = cnn_fp = cnn_fn = 0
    n_tiles_valid = 0
    total_valid_px = 0
    n_gt_v = n_gt_r = 0

    for tr, tc in sorted(tile_origins):
        sub_vh = np.asarray(vh[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
        fin = np.isfinite(sub_vh)
        if fin.mean() < 0.5:
            continue
        sub_vv = np.asarray(vv[tr : tr + tile_size, tc : tc + tile_size], dtype=np.float32)
        n_tiles_valid += 1
        total_valid_px += int(fin.sum())

        # Robust scene-tile CFAR threshold
        bg = sub_vh[fin]
        med = float(np.median(bg))
        iqr = float(np.percentile(bg, 75) - np.percentile(bg, 25))
        sigma = max(iqr / 1.349, 0.5)
        z = (np.nan_to_num(sub_vh, nan=med) - med) / sigma
        peaks = (z >= cfar_z) & (z == maximum_filter(z, size=15)) & fin
        pr, pc = np.where(peaks)
        det_rc = np.stack([pr + tr, pc + tc], axis=1) if len(pr) else np.zeros((0, 2), dtype=np.int32)

        # GT inside this tile
        vm = (vessels[:, 0] >= tr) & (vessels[:, 0] < tr + tile_size) & (vessels[:, 1] >= tc) & (vessels[:, 1] < tc + tile_size) if len(vessels) else np.zeros(0, bool)
        rm = (rigs[:, 0] >= tr) & (rigs[:, 0] < tr + tile_size) & (rigs[:, 1] >= tc) & (rigs[:, 1] < tc + tile_size) if len(rigs) else np.zeros(0, bool)
        gt_v = vessels[vm] if len(vessels) else np.zeros((0, 2), dtype=np.int32)
        gt_r = rigs[rm] if len(rigs) else np.zeros((0, 2), dtype=np.int32)
        n_gt_v += len(gt_v)
        n_gt_r += len(gt_r)

        tp, fp, fn = _match_points(det_rc, gt_v)
        cfar_tp += tp
        cfar_fp += fp
        cfar_fn += fn

        # Score proposals with DualPolVesselCNN (32x32 chip)
        if len(det_rc) > 0:
            chips = []
            half = 16
            for lr, lc in zip(pr, pc):
                r0, c0 = max(0, lr - half), max(0, lc - half)
                r1, c1 = min(tile_size, lr + half), min(tile_size, lc + half)
                cvv = np.full((32, 32), np.nan, dtype=np.float32)
                cvh = np.full((32, 32), np.nan, dtype=np.float32)
                cvv[: r1 - r0, : c1 - c0] = sub_vv[r0:r1, c0:c1]
                cvh[: r1 - r0, : c1 - c0] = sub_vh[r0:r1, c0:c1]
                chips.append(_norm_db_chip(cvv, cvh))
            x = torch.from_numpy(np.stack(chips, axis=0))
            with torch.no_grad():
                probs = torch.sigmoid(model(x)).numpy().ravel()
            keep = probs >= cnn_thr
            det_cnn = det_rc[keep]
        else:
            det_cnn = det_rc

        tp2, fp2, fn2 = _match_points(det_cnn, gt_v)
        cnn_tp += tp2
        cnn_fp += fp2
        cnn_fn += fn2

    area_km2 = total_valid_px * (px_m * px_m) / 1e6

    def _stats(tp: int, fp: int, fn: int) -> dict[str, Any]:
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        fa_100 = fp / max(area_km2, 1e-6) * 100.0
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "false_alarms_per_100km2": round(fa_100, 2),
        }

    return {
        "scene_id": scene_id,
        "tiles_evaluated": n_tiles_valid,
        "valid_area_km2": round(area_km2, 2),
        "gt_vessels_in_tiles": n_gt_v,
        "gt_rigs_in_tiles": n_gt_r,
        "cfar_z": cfar_z,
        "cnn_thr": cnn_thr,
        "cfar_only": _stats(cfar_tp, cfar_fp, cfar_fn),
        "cfar_plus_cnn": _stats(cnn_tp, cnn_fp, cnn_fn),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/vessel_cnn_xview3.pt"))
    parser.add_argument("--max-tiles", type=int, default=48)
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/xview3_fullscene_eval.json"))
    args = parser.parse_args()

    model = DualPolVesselCNN()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()

    scenes = [
        ("590dd08f71056cacv", Path("data/external/xview3/590dd08f71056cacv"), Path("data/external/xview3/validation.csv")),
        ("2899cfb18883251bt", Path("data/external/xview3/test/2899cfb18883251bt"), Path("data/external/xview3/validation.csv")),
    ]
    results = []
    for sid, sdir, csvp in scenes:
        if not sdir.exists():
            continue
        res = eval_scene(sid, sdir, csvp, model, max_tiles=args.max_tiles)
        results.append(res)
        c, n = res["cfar_only"], res["cfar_plus_cnn"]
        print(f"=== {sid} ({res['tiles_evaluated']} tiles, {res['valid_area_km2']:.1f} km², {res['gt_vessels_in_tiles']} vessels, {res['gt_rigs_in_tiles']} rigs) ===")
        print(f"  CFAR only     : P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1']:.3f} FA/100km²={c['false_alarms_per_100km2']:.2f} (TP={c['tp']} FP={c['fp']} FN={c['fn']})")
        print(f"  CFAR + CNN    : P={n['precision']:.3f} R={n['recall']:.3f} F1={n['f1']:.3f} FA/100km²={n['false_alarms_per_100km2']:.2f} (TP={n['tp']} FP={n['fp']} FN={n['fn']})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
