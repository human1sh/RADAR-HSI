#!/usr/bin/env python3
"""Evaluate RADAR-HSI SAR detectors on the independently labelled SSDD test split.

Source dataset:
    SAR Ship Detection Dataset (SSDD), official test split (232 images, YOLO bboxes),
    mirror: https://huggingface.co/datasets/dronefreak/SSDD (Apache-2.0).

Methodology (strictly non-circular, zero label leakage):
    - Positives: 21x21 (or resized) chips centered on each human-annotated ship bbox.
    - Negatives: equal-ish count of sea-clutter chips sampled strictly outside all
      dilated ground-truth ship bounding boxes in each test image.
    - Evaluates:
        1. Classical annular-ring CA-CFAR z-score (zero training, pure physics).
        2. Optional DualPolVesselCNN checkpoint (zero-shot cross-sensor transfer,
           replicating the single-channel SSDD intensity into [HH, HV] channels).

Honesty note:
    SSDD distributes 8-bit grayscale imagery (RadarSat-2 / TerraSAR-X / Sentinel-1),
    not calibrated dual-pol EOS-04 dB GeoTIFFs. Scores measure *independent
    human-labelled cross-sensor discrimination*, not operational EOS-04 accuracy.

Usage:
    python3 scripts/eval_ssdd.py \\
        --ssdd-dir data/external/ssdd/data \\
        --out outputs/reports/ssdd_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_external_sar import evaluate_predictions


def _load_yolo_boxes(label_path: Path, width: int, height: int) -> List[Tuple[float, float, float, float]]:
    """Return list of (x1, y1, x2, y2) pixel boxes."""
    if not label_path.exists():
        return []
    boxes: List[Tuple[float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        _, xc, yc, bw, bh = parts[:5]
        cx, cy, w, h = float(xc) * width, float(yc) * height, float(bw) * width, float(bh) * height
        boxes.append((cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0))
    return boxes


def _ca_cfar_score_map(gray_01: np.ndarray, guard_px: int = 4, bg_px: int = 12) -> np.ndarray:
    """Compute per-pixel annular-ring CA-CFAR z-score on a [0, 1] image."""
    inner_k = 2 * guard_px + 1
    outer_k = 2 * bg_px + 1
    img = gray_01.astype(np.float64)
    n_out = float(outer_k * outer_k)
    n_in = float(inner_k * inner_k)
    cnt = max(n_out - n_in, 1.0)

    sum_out = uniform_filter(img, size=outer_k, mode="nearest") * n_out
    sum_in = uniform_filter(img, size=inner_k, mode="nearest") * n_in
    sq_out = uniform_filter(img * img, size=outer_k, mode="nearest") * n_out
    sq_in = uniform_filter(img * img, size=inner_k, mode="nearest") * n_in

    mean_ring = (sum_out - sum_in) / cnt
    var_ring = np.maximum((sq_out - sq_in) / cnt - mean_ring * mean_ring, 1e-4)
    std_ring = np.sqrt(var_ring)
    return ((img - mean_ring) / std_ring).astype(np.float32)


def _extract_chip(arr: np.ndarray, r: int, c: int, chip_size: int = 21) -> np.ndarray:
    half = chip_size // 2
    padded = np.pad(arr, half, mode="reflect")
    return padded[r : r + chip_size, c : c + chip_size]


def _extract_ssdd_chips(
    ssdd_dir: Path,
    split: str = "test",
    chip_size: int = 21,
    neg_per_image: int = 2,
    guard_px: int = 4,
    bg_px: int = 12,
    seed: int = 42,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Extract independent human-labelled ship & background chips from SSDD."""
    rng = np.random.default_rng(seed)
    img_dir = ssdd_dir / "images" / split
    lbl_dir = ssdd_dir / "labels" / split
    img_paths = sorted(img_dir.glob("*.jpg"))
    if not img_paths:
        raise FileNotFoundError(f"No .jpg images found under {img_dir}")

    ids: List[str] = []
    labels: List[int] = []
    cfar_scores: List[float] = []
    chips: List[np.ndarray] = []
    n_pos_total = 0
    n_neg_total = 0

    half = chip_size // 2
    for img_p in img_paths:
        gray = np.asarray(Image.open(img_p).convert("L"), dtype=np.float32) / 255.0
        h, w = gray.shape
        boxes = _load_yolo_boxes(lbl_dir / f"{img_p.stem}.txt", w, h)
        z_map = _ca_cfar_score_map(gray, guard_px=guard_px, bg_px=bg_px)

        excl = np.zeros((h, w), dtype=bool)
        for bi, (x1, y1, x2, y2) in enumerate(boxes):
            r = int(np.clip(round((y1 + y2) * 0.5), 0, h - 1))
            c = int(np.clip(round((x1 + x2) * 0.5), 0, w - 1))
            # Mark exclusion zone around true ship bbox so negatives never leak a ship
            ea = max(0, int(np.floor(y1)) - half)
            eb = min(h, int(np.ceil(y2)) + half + 1)
            ec = max(0, int(np.floor(x1)) - half)
            ed = min(w, int(np.ceil(x2)) + half + 1)
            excl[ea:eb, ec:ed] = True

            # Use local peak z-score inside a tight 5x5 core around bbox center
            r0, r1 = max(0, r - 2), min(h, r + 3)
            c0, c1 = max(0, c - 2), min(w, c + 3)
            peak_z = float(np.max(z_map[r0:r1, c0:c1]))
            # Sigmoid-mapped score centered at z=3.0 so 0.5 corresponds to 3-sigma
            ids.append(f"{img_p.stem}_ship_{bi}")
            labels.append(1)
            cfar_scores.append(peak_z)
            chips.append(_extract_chip(gray, r, c, chip_size=chip_size))
            n_pos_total += 1

        # Sample negative background chips strictly outside all ship exclusion zones
        valid = np.argwhere(~excl)
        if len(valid) > 0 and neg_per_image > 0:
            k = min(neg_per_image, len(valid))
            chosen = valid[rng.choice(len(valid), size=k, replace=False)]
            for ni, (r, c) in enumerate(chosen):
                r_i, c_i = int(r), int(c)
                r0, r1 = max(0, r_i - 2), min(h, r_i + 3)
                c0, c1 = max(0, c_i - 2), min(w, c_i + 3)
                peak_z = float(np.max(z_map[r0:r1, c0:c1]))
                ids.append(f"{img_p.stem}_bg_{ni}")
                labels.append(0)
                cfar_scores.append(peak_z)
                chips.append(_extract_chip(gray, r_i, c_i, chip_size=chip_size))
                n_neg_total += 1

    stats = {"n_images": len(img_paths), "n_pos": n_pos_total, "n_neg": n_neg_total}
    return ids, np.array(labels, dtype=np.int32), np.array(cfar_scores, dtype=np.float32), np.stack(chips, axis=0), stats


def _z_to_prob(z: np.ndarray, center: float = 3.0, scale: float = 1.0) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip((z - center) / scale, -30.0, 30.0)))


def _eval_vessel_cnn_zeroshot(
    chips_01: np.ndarray,
    ckpt_path: Path,
) -> Optional[np.ndarray]:
    """Run optional DualPolVesselCNN checkpoint zero-shot on grayscale SSDD chips."""
    if not ckpt_path.exists():
        return None
    import torch
    from src.radar.vessel_cnn import DualPolVesselCNN

    model = DualPolVesselCNN(in_channels=2, chip_size=chips_01.shape[-1])
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    # Map [0, 1] grayscale SSDD intensities linearly into EOS-04-like normalized [HH, HV]
    x = np.stack([chips_01, chips_01], axis=1).astype(np.float32)
    probs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(x), 128):
            bt = torch.from_numpy(x[i : i + 128])
            logits = model(bt)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RADAR-HSI on real independently labelled SSDD test split.")
    parser.add_argument("--ssdd-dir", type=Path, default=Path("data/external/ssdd/data"))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--neg-per-image", type=int, default=2)
    parser.add_argument("--cfar-threshold-z", type=float, default=3.0)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/vessel_cnn.pt"),
    )
    parser.add_argument("--manifest-out", type=Path, default=Path("outputs/reports/ssdd_cfar_manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/ssdd_eval.json"))
    args = parser.parse_args()

    ids, labels, z_scores, chips, stats = _extract_ssdd_chips(
        args.ssdd_dir,
        split=args.split,
        neg_per_image=args.neg_per_image,
    )
    cfar_probs = _z_to_prob(z_scores, center=args.cfar_threshold_z, scale=1.0)
    cfar_metrics = evaluate_predictions(labels, cfar_probs, ids=ids, threshold=0.5)

    # Save manifest CSV compatible with scripts/eval_external_sar.py
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest_out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "score"])
        for cid, y, p in zip(ids, labels.tolist(), cfar_probs.tolist()):
            w.writerow([cid, y, f"{p:.6f}"])

    # Optional zero-shot DualPolVesselCNN evaluation
    cnn_metrics: Optional[Dict[str, Any]] = None
    cnn_probs = _eval_vessel_cnn_zeroshot(chips, args.checkpoint)
    if cnn_probs is not None:
        cnn_metrics = evaluate_predictions(labels, cnn_probs, ids=ids, threshold=0.5)

    report = {
        "dataset": "SSDD (SAR Ship Detection Dataset) — official test split",
        "source_mirror": "https://huggingface.co/datasets/dronefreak/SSDD (Apache-2.0)",
        "honesty_note": (
            "Independent human-annotated bounding boxes (RadarSat-2 / TerraSAR-X / Sentinel-1, "
            "8-bit grayscale JPEG). Zero training on SSDD; measures cross-sensor chip "
            "discrimination, NOT calibrated dual-pol EOS-04 operational accuracy."
        ),
        "split_stats": stats,
        "manifest_csv": str(args.manifest_out),
        "ca_cfar_baseline": {
            "threshold_z": args.cfar_threshold_z,
            **cfar_metrics,
        },
        "dual_pol_vessel_cnn_zeroshot": cnn_metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {
        "split_stats": stats,
        "ca_cfar_roc_auc": cfar_metrics["roc_auc"],
        "ca_cfar_f1": cfar_metrics["f1"],
        "ca_cfar_precision": cfar_metrics["precision"],
        "ca_cfar_recall": cfar_metrics["recall"],
        "cnn_zeroshot_present": cnn_metrics is not None,
        "out": str(args.out),
    }
    if cnn_metrics is not None:
        summary["cnn_zeroshot_roc_auc"] = cnn_metrics["roc_auc"]
        summary["cnn_zeroshot_f1"] = cnn_metrics["f1"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
