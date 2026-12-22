#!/usr/bin/env python3
"""Zero-shot transfer evaluation on human-labelled Indian EOS-04 SAR chips (Mumbai / Arabian Sea).

Evaluates:
  1. Peak HH dB brightness baseline (proxy for single-pol CFAR)
  2. DualPolVesselCNN (checkpoints/vessel_cnn_xview3.pt, trained on xView3-SAR GT chips)
  3. DualPolVesselCNN (checkpoints/vessel_cnn_xview3_proposals.pt, trained on xView3-SAR CFAR proposals)

Honesty note:
  This is a cross-sensor zero-shot transfer audit: Sentinel-1 (VV/VH, 10 m) models
  evaluated directly on ISRO EOS-04 (HH/HV, 20 m) chips.
  Labeller: single project author (non-blinded second pass after reviewing SAR morphology).
  Selection bias: 60 local bright HH peaks + 60 random valid ocean/coastal background chips,
  which inherently favors the `peak_hh_db` brightness baseline.
  Report 95% Wilson CIs and note the small sample size explicitly.

Saves: outputs/reports/eos04_human_eval.json
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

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


def _extract_chip32(arr: np.ndarray, r: int, c: int) -> np.ndarray:
    pad = np.pad(arr, 16, mode="edge")
    return pad[r : r + 32, c : c + 32]


def _norm_db_chip(ch_co: np.ndarray, ch_cross: np.ndarray) -> np.ndarray:
    co_n = np.clip((np.nan_to_num(ch_co, nan=-34.0) + 34.0) / 42.0, 0.0, 1.5)
    cr_n = np.clip((np.nan_to_num(ch_cross, nan=-38.0) + 38.0) / 42.0, 0.0, 1.5)
    return np.stack([co_n, cr_n], axis=0).astype(np.float32)


def _score_model(ckpt_path: Path, x_np: np.ndarray, device: torch.device) -> np.ndarray:
    model = DualPolVesselCNN().to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_np).to(device))
        return torch.sigmoid(logits).squeeze(-1).cpu().numpy()


def _metrics_at_thr(y: np.ndarray, scores: np.ndarray, thr: float) -> dict[str, Any]:
    pred = (scores >= thr).astype(np.int32)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "threshold": round(float(thr), 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "precision_ci95": wilson_ci95(tp, tp + fp),
        "recall": round(rec, 4),
        "recall_ci95": wilson_ci95(tp, tp + fn),
        "f1": round(f1, 4),
    }


def main() -> None:
    scene_path = ROOT / "data" / "processed" / "mumbai_arabian_sea" / "scene.npz"
    csv_path = ROOT / "outputs" / "reports" / "eos04_manual_labels_template.csv"
    npz = np.load(scene_path)
    keys = list(npz.files)
    hh_key = "sar_hh_db" if "sar_hh_db" in keys else "hh_db"
    hv_key = "sar_hv_db" if "sar_hv_db" in keys else ("hv_db" if "hv_db" in keys else hh_key)
    hh = np.asarray(npz[hh_key], dtype=np.float32)
    hv = np.asarray(npz[hv_key], dtype=np.float32)

    chips, labels, peak_hh, ids = [], [], [], []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            lbl = row.get("human_label_0_or_1", "").strip()
            if lbl not in ("0", "1"):
                continue
            r, c = int(row["row"]), int(row["col"])
            ch_hh = _extract_chip32(hh, r, c)
            ch_hv = _extract_chip32(hv, r, c)
            chips.append(_norm_db_chip(ch_hh, ch_hv))
            labels.append(int(lbl))
            peak_hh.append(float(row["peak_hh_db"]))
            ids.append(row["id"])

    x_np = np.stack(chips, axis=0)
    y = np.asarray(labels, dtype=np.int32)
    hh_scores = np.asarray(peak_hh, dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    p_old = _score_model(ROOT / "checkpoints" / "vessel_cnn_xview3.pt", x_np, device)
    p_new = _score_model(ROOT / "checkpoints" / "vessel_cnn_xview3_proposals.pt", x_np, device)

    results = {
        "source": "ISRO EOS-04 MRS L2B (Mumbai / Arabian Sea) — Human-Labelled Review Sheet",
        "scene_file": str(scene_path.relative_to(ROOT)),
        "keys_used": {"co_pol": hh_key, "cross_pol": hv_key},
        "n_labelled": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "labeller": "Project author (single human annotator; second pass after reviewing SAR morphology rules)",
        "sampling_protocol": "60 local bright HH peaks + 60 random valid ocean/coastal background chips (favors peak_hh_db brightness baseline)",
        "note": (
            f"Zero-shot cross-sensor transfer (Sentinel-1 VV/VH 10 m -> EOS-04 HH/HV 20 m). "
            f"n={int((y == 1).sum())} positives, n={int((y == 0).sum())} negatives. "
            f"Brightness-selected peak candidates inherently favor the plain HH dB baseline; "
            f"interpret as an exploratory transfer audit with 95% Wilson CIs, not unbiased scene F1."
        ),
        "models": {
            "peak_hh_db_baseline": {
                "roc_auc": round(float(roc_auc_score(y, hh_scores)), 4),
                "at_12dB": _metrics_at_thr(y, hh_scores, 12.0),
                "at_15dB": _metrics_at_thr(y, hh_scores, 15.0),
            },
            "xview3_old_cnn": {
                "roc_auc": round(float(roc_auc_score(y, p_old)), 4),
                "at_0_50": _metrics_at_thr(y, p_old, 0.50),
                "at_0_60": _metrics_at_thr(y, p_old, 0.60),
            },
            "xview3_proposals_cnn": {
                "roc_auc": round(float(roc_auc_score(y, p_new)), 4),
                "at_0_50": _metrics_at_thr(y, p_new, 0.50),
                "at_0_60": _metrics_at_thr(y, p_new, 0.60),
                "at_0_75": _metrics_at_thr(y, p_new, 0.75),
            },
        },
    }

    out_path = ROOT / "outputs" / "reports" / "eos04_human_eval.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"EOS-04 Human Eval (n={len(y)}: pos={results['n_pos']}, neg={results['n_neg']}) | keys={results['keys_used']}")
    for name, info in results["models"].items():
        print(f"=== {name}: ROC-AUC = {info['roc_auc']:.4f} ===")
        for k, v in info.items():
            if k == "roc_auc":
                continue
            print(
                f"  {k:8s}: P={v['precision']:.3f} {v['precision_ci95']} | "
                f"R={v['recall']:.3f} {v['recall_ci95']} | F1={v['f1']:.3f} "
                f"(TP={v['tp']}, FP={v['fp']}, FN={v['fn']})"
            )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
