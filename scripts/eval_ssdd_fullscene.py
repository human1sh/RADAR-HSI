#!/usr/bin/env python3
"""Hard-negative coastline/clutter audit on the independent SSDD test split.

Unlike random ocean background sampling (which is dominated by dark open water),
this audit picks the **brightest non-ship pixels** in every SSDD test image
(strictly outside all dilated human-annotated ship boxes) as hard negatives.
This directly exposes harbour/land/breakwater false-positive behavior.

Usage:
    python3 scripts/eval_ssdd_fullscene.py \\
        --ssdd-dir data/external/ssdd/data \\
        --checkpoint checkpoints/vessel_cnn.pt \\
        --out outputs/reports/ssdd_hard_neg_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_external_sar import evaluate_predictions
from scripts.eval_ssdd import (
    _ca_cfar_score_map,
    _eval_vessel_cnn_zeroshot,
    _extract_chip,
    _load_yolo_boxes,
    _z_to_prob,
)


def _extract_hard_negative_chips(
    ssdd_dir: Path,
    split: str = "test",
    chip_size: int = 21,
    hard_neg_per_image: int = 2,
    guard_px: int = 4,
    bg_px: int = 12,
    min_sep_px: int = 24,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    img_dir = ssdd_dir / "images" / split
    lbl_dir = ssdd_dir / "labels" / split
    img_paths = sorted(img_dir.glob("*.jpg"))
    if not img_paths:
        raise FileNotFoundError(f"No .jpg images under {img_dir}")

    ids: List[str] = []
    labels: List[int] = []
    cfar_z: List[float] = []
    chips: List[np.ndarray] = []
    half = chip_size // 2
    n_pos, n_neg = 0, 0

    for img_p in img_paths:
        gray = np.asarray(Image.open(img_p).convert("L"), dtype=np.float32) / 255.0
        h, w = gray.shape
        boxes = _load_yolo_boxes(lbl_dir / f"{img_p.stem}.txt", w, h)
        z_map = _ca_cfar_score_map(gray, guard_px=guard_px, bg_px=bg_px)

        excl = np.zeros((h, w), dtype=bool)
        for bi, (x1, y1, x2, y2) in enumerate(boxes):
            r = int(np.clip(round((y1 + y2) * 0.5), 0, h - 1))
            c = int(np.clip(round((x1 + x2) * 0.5), 0, w - 1))
            ea, eb = max(0, int(np.floor(y1)) - half), min(h, int(np.ceil(y2)) + half + 1)
            ec, ed = max(0, int(np.floor(x1)) - half), min(w, int(np.ceil(x2)) + half + 1)
            excl[ea:eb, ec:ed] = True
            r0, r1 = max(0, r - 2), min(h, r + 3)
            c0, c1 = max(0, c - 2), min(w, c + 3)
            ids.append(f"{img_p.stem}_ship_{bi}")
            labels.append(1)
            cfar_z.append(float(np.max(z_map[r0:r1, c0:c1])))
            chips.append(_extract_chip(gray, r, c, chip_size=chip_size))
            n_pos += 1

        # Greedy non-maximum selection of brightest non-ship clutter pixels
        masked = np.where(~excl, gray, -1.0).copy()
        for ni in range(hard_neg_per_image):
            flat_idx = int(np.argmax(masked))
            r_i, c_i = divmod(flat_idx, w)
            if masked[r_i, c_i] < 0.0:
                break
            r0, r1 = max(0, r_i - 2), min(h, r_i + 3)
            c0, c1 = max(0, c_i - 2), min(w, c_i + 3)
            ids.append(f"{img_p.stem}_hardbg_{ni}")
            labels.append(0)
            cfar_z.append(float(np.max(z_map[r0:r1, c0:c1])))
            chips.append(_extract_chip(gray, r_i, c_i, chip_size=chip_size))
            n_neg += 1
            # Suppress neighborhood so we sample distinct clutter regions
            sa, sb = max(0, r_i - min_sep_px), min(h, r_i + min_sep_px + 1)
            sc, sd = max(0, c_i - min_sep_px), min(w, c_i + min_sep_px + 1)
            masked[sa:sb, sc:sd] = -1.0

    return (
        ids,
        np.array(labels, dtype=np.int32),
        np.array(cfar_z, dtype=np.float32),
        np.stack(chips, axis=0),
        {"n_images": len(img_paths), "n_pos": n_pos, "n_neg_hard": n_neg},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard-negative clutter audit on SSDD test split.")
    parser.add_argument("--ssdd-dir", type=Path, default=Path("data/external/ssdd/data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/vessel_cnn.pt"))
    parser.add_argument("--hard-neg-per-image", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/ssdd_hard_neg_eval.json"))
    args = parser.parse_args()

    ids, labels, z_scores, chips, stats = _extract_hard_negative_chips(
        args.ssdd_dir, hard_neg_per_image=args.hard_neg_per_image
    )
    cfar_probs = _z_to_prob(z_scores, center=3.0, scale=1.0)
    cfar_m = evaluate_predictions(labels, cfar_probs, ids=ids, threshold=0.5)
    cnn_probs = _eval_vessel_cnn_zeroshot(chips, args.checkpoint)
    cnn_m = evaluate_predictions(labels, cnn_probs, ids=ids, threshold=0.5) if cnn_probs is not None else None

    pos_mean = float(chips[labels == 1].mean())
    neg_mean = float(chips[labels == 0].mean())

    report = {
        "dataset": "SSDD official test split — HARD-NEGATIVE bright-clutter stress test",
        "honesty_note": (
            "Negatives are the brightest non-ship pixels (harbor walls, land, breakwaters, "
            "sea clutter) strictly outside dilated ship bboxes. Expected to be much harder "
            "than random open-ocean chips."
        ),
        "split_stats": stats,
        "intensity_means": {"pos_ship": round(pos_mean, 3), "hard_neg_clutter": round(neg_mean, 3)},
        "ca_cfar_hard_neg": cfar_m,
        "dual_pol_vessel_cnn_zeroshot_hard_neg": cnn_m,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "split_stats": stats,
        "intensity_means": report["intensity_means"],
        "ca_cfar_auc": cfar_m["roc_auc"],
        "ca_cfar_f1": cfar_m["f1"],
        "cnn_auc": cnn_m["roc_auc"] if cnn_m else None,
        "cnn_f1": cnn_m["f1"] if cnn_m else None,
        "out": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
