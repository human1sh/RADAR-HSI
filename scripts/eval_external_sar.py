#!/usr/bin/env python3
"""Evaluate SAR vessel predictions against an independent labelled manifest.

Accepts any externally annotated CSV (xView3-SAR chips, SSDD/HRSID subset, or
hand-labelled EOS-04 chips) with columns:
    id,label,score
where label is 0 (non-vessel/clutter) or 1 (vessel), and score is the model's
continuous vessel probability [0, 1]. Computes honest Precision, Recall, F1,
ROC-AUC, and exports explicit false-positive / false-negative failure cases.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def evaluate_predictions(
    labels: np.ndarray,
    scores: np.ndarray,
    ids: List[str],
    threshold: float = 0.5,
    max_failures: int = 25,
) -> Dict[str, Any]:
    """Compute honest classification metrics and list explicit FP/FN failure cases."""
    y_true = np.asarray(labels, dtype=np.int64)
    y_score = np.asarray(scores, dtype=np.float64)
    if len(y_true) == 0:
        raise ValueError("Empty evaluation set")

    y_pred = (y_score >= threshold).astype(np.int64)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both else None
    ap = float(average_precision_score(y_true, y_score)) if has_both else None

    fps = [
        {"id": ids[i], "label": int(y_true[i]), "score": round(float(y_score[i]), 4)}
        for i in range(len(y_true))
        if y_true[i] == 0 and y_pred[i] == 1
    ]
    fns = [
        {"id": ids[i], "label": int(y_true[i]), "score": round(float(y_score[i]), 4)}
        for i in range(len(y_true))
        if y_true[i] == 1 and y_pred[i] == 0
    ]
    fps.sort(key=lambda d: -d["score"])
    fns.sort(key=lambda d: d["score"])

    return {
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "n_negative": int((y_true == 0).sum()),
        "threshold": float(threshold),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "average_precision": round(ap, 4) if ap is not None else None,
        "fp_count": len(fps),
        "fn_count": len(fns),
        "top_false_positives": fps[:max_failures],
        "top_false_negatives": fns[:max_failures],
    }


def evaluate_manifest_csv(csv_path: Path, threshold: float = 0.5) -> Dict[str, Any]:
    ids: List[str] = []
    labels: List[int] = []
    scores: List[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            ids.append((row.get("id") or f"row_{idx}").strip())
            labels.append(int(row["label"]))
            scores.append(float(row["score"]))
    res = evaluate_predictions(np.array(labels), np.array(scores), ids, threshold=threshold)
    res["manifest_csv"] = str(csv_path)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate SAR vessel predictions on independent labels.")
    ap.add_argument("--manifest", type=Path, required=True, help="CSV with columns: id,label,score")
    ap.add_argument("--threshold", type=float, default=0.5, help="Decision threshold")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    res = evaluate_manifest_csv(args.manifest, threshold=args.threshold)
    text = json.dumps(res, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote external SAR evaluation report to {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
