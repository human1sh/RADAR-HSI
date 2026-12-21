#!/usr/bin/env python3
"""Generate a numbered contact sheet + blank CSV template for human EOS-04 chip labelling.

Honesty policy:
    This script does NOT invent or auto-fill "human" ground truth labels.
    It samples real EOS-04 SAR chips (top local bright peaks + ocean/coastal
    background) into a single visual contact sheet PNG and writes a blank
    ``label_todo`` CSV for fast manual review (~10 minutes for 120 chips).
    Once filled, pass the CSV straight to ``scripts/eval_external_sar.py``.

Usage:
    python3 scripts/build_eos04_review_sheet.py \\
        --scene data/processed/mumbai_arabian_sea/scene.npz \\
        --n-candidates 60 --n-background 60 \\
        --sheet-out outputs/reports/eos04_review_sheet.png \\
        --csv-out outputs/reports/eos04_manual_labels_template.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _extract_chip(arr: np.ndarray, r: int, c: int, chip_size: int = 33) -> np.ndarray:
    half = chip_size // 2
    pad = np.pad(arr, half, mode="reflect")
    return pad[r : r + chip_size, c : c + chip_size]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build human-review contact sheet for real EOS-04 SAR chips.")
    parser.add_argument("--scene", type=Path, default=Path("data/processed/mumbai_arabian_sea/scene.npz"))
    parser.add_argument("--n-candidates", type=int, default=60)
    parser.add_argument("--n-background", type=int, default=60)
    parser.add_argument("--chip-size", type=int, default=33)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sheet-out", type=Path, default=Path("outputs/reports/eos04_review_sheet.png"))
    parser.add_argument("--csv-out", type=Path, default=Path("outputs/reports/eos04_manual_labels_template.csv"))
    args = parser.parse_args()

    npz = np.load(args.scene)
    keys = list(npz.files)
    hh_key = "sar_hh_db" if "sar_hh_db" in keys else ("hh_db" if "hh_db" in keys else keys[0])
    hh = np.asarray(npz[hh_key], dtype=np.float32)
    ocean_key = "sar_ocean_mask" if "sar_ocean_mask" in keys else None
    ocean = np.asarray(npz[ocean_key], dtype=bool) if ocean_key else np.isfinite(hh)
    h, w = hh.shape

    rng = np.random.default_rng(args.seed)
    valid_pts = np.argwhere(ocean & np.isfinite(hh))
    # Subsample for speed when ranking bright peaks
    sample_n = min(len(valid_pts), 250_000)
    sub = valid_pts[rng.choice(len(valid_pts), size=sample_n, replace=False)]
    vals = hh[sub[:, 0], sub[:, 1]]
    order = np.argsort(-vals)

    # Greedy spatial NMS for candidate bright peaks
    picks: List[Tuple[str, int, int, float]] = []
    min_sep2 = 30 * 30
    used: List[Tuple[int, int]] = []
    for idx in order:
        if len(picks) >= args.n_candidates:
            break
        r, c = int(sub[idx, 0]), int(sub[idx, 1])
        if any((r - ur) ** 2 + (c - uc) ** 2 < min_sep2 for ur, uc in used):
            continue
        used.append((r, c))
        picks.append((f"eos04_{len(picks):03d}", r, c, float(vals[idx])))

    # Random ocean/coastal background chips away from bright picks
    bg_added = 0
    for idx in rng.permutation(len(sub)):
        if bg_added >= args.n_background:
            break
        r, c = int(sub[idx, 0]), int(sub[idx, 1])
        if any((r - ur) ** 2 + (c - uc) ** 2 < min_sep2 for ur, uc in used):
            continue
        used.append((r, c))
        picks.append((f"eos04_{len(picks):03d}", r, c, float(vals[idx])))
        bg_added += 1

    # Shuffle order so the human reviewer is blinded to candidate vs background
    rng.shuffle(picks)

    # Write blank CSV template
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", encoding="utf-8", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(["id", "row", "col", "peak_hh_db", "human_label_0_or_1", "notes"])
        for cid, r, c, v in picks:
            wtr.writerow([cid, r, c, f"{v:.2f}", "", ""])

    # Render contact sheet
    n_total = len(picks)
    cols = 12
    rows = math.ceil(n_total / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.35, rows * 1.35), facecolor="#0d1117")
    axes = np.atleast_2d(axes)
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if i >= n_total:
            ax.axis("off")
            continue
        cid, r, c, _ = picks[i]
        chip = _extract_chip(hh, r, c, chip_size=args.chip_size)
        vmin, vmax = np.nanpercentile(chip, [2, 99])
        ax.imshow(chip, cmap="gray", vmin=vmin, vmax=max(vmax, vmin + 1e-3))
        ax.set_title(cid.replace("eos04_", "#"), color="#f0f0f0", fontsize=7, pad=2)
    fig.suptitle(
        f"EOS-04 Blinded Manual Review Sheet ({n_total} chips, {args.chip_size}×{args.chip_size} px) — {args.scene.name}",
        color="#f0f0f0",
        fontsize=11,
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    args.sheet_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.sheet_out, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(json.dumps({
        "scene": str(args.scene),
        "hh_key": hh_key,
        "shape": [h, w],
        "chips_exported": n_total,
        "sheet_png": str(args.sheet_out),
        "labels_csv_template": str(args.csv_out),
    }, indent=2))


if __name__ == "__main__":
    main()
