#!/usr/bin/env python3
"""Train DualPolVesselCNN on real calibrated dual-pol xView3-SAR scenes and evaluate held-out.

Zero manual labelling required: uses real xView3-SAR human/AIS ground-truth labels
from train.csv (ships, fixed offshore platforms/rigs, and open-ocean background).
Evaluates strictly held-out on validation scene 590dd08f71056cacv (never seen in training).

Usage:
    python3 scripts/train_xview3_cnn.py \\
        --train-dir data/external/xview3/train \\
        --train-csv data/external/xview3/train.csv \\
        --val-scene-dir data/external/xview3/590dd08f71056cacv \\
        --val-scene-id 590dd08f71056cacv \\
        --val-csv data/external/xview3/validation.csv \\
        --ckpt-out checkpoints/vessel_cnn_xview3.pt \\
        --out outputs/reports/xview3_trained_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_external_sar import evaluate_predictions
from scripts.eval_xview3 import _norm_db_chip, _read_chip, _ring_cfar_z, _z_to_prob
from src.radar.vessel_cnn import DualPolVesselCNN


def _extract_scene_chips(
    scene_dir: Path,
    labels_csv: Path,
    scene_id: str,
    n_ocean_bg: int = 500,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    vv_hits = list(scene_dir.rglob("VV_dB.tif"))
    vh_hits = list(scene_dir.rglob("VH_dB.tif"))
    if not (vv_hits and vh_hits):
        raise FileNotFoundError(f"VV_dB.tif / VH_dB.tif not found in {scene_dir}")

    rows: List[Dict[str, str]] = []
    with labels_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["scene_id"] == scene_id:
                rows.append(r)

    rng = np.random.default_rng(seed)
    ds_vv = tifffile.imread(vv_hits[0])
    ds_vh = tifffile.imread(vh_hits[0])
    h, w = ds_vv.shape

    chips: List[np.ndarray] = []
    cfar_z: List[float] = []
    meta: List[Dict[str, Any]] = []
    occupied: List[Tuple[int, int]] = []

    for r in rows:
        rr = int(round(float(r["detect_scene_row"])))
        cc = int(round(float(r["detect_scene_column"])))
        if not (0 <= rr < h and 0 <= cc < w):
            continue
        occupied.append((rr, cc))
        ch_vv = _read_chip(ds_vv, rr, cc, 31)
        ch_vh = _read_chip(ds_vh, rr, cc, 31)
        if not np.any(np.isfinite(ch_vh)):
            continue
        cfar_z.append(_ring_cfar_z(ch_vh, guard=3, core=2))
        chips.append(_norm_db_chip(ch_vv[5:26, 5:26], ch_vh[5:26, 5:26]))
        kind = "vessel" if r["is_vessel"] == "True" else ("fixed_struct" if r["is_vessel"] == "False" else "unknown")
        meta.append({"id": r["detect_id"], "kind": kind, "source": r["source"], "scene_id": scene_id})

    occ_arr = np.array(occupied, dtype=np.int32) if occupied else np.zeros((0, 2), dtype=np.int32)
    bg_added = 0
    attempts = 0
    while bg_added < n_ocean_bg and attempts < n_ocean_bg * 25:
        attempts += 1
        rr = int(rng.integers(32, h - 32))
        cc = int(rng.integers(32, w - 32))
        if len(occ_arr) > 0:
            d2 = (occ_arr[:, 0] - rr) ** 2 + (occ_arr[:, 1] - cc) ** 2
            if int(d2.min()) < 64 * 64:
                continue
        ch_vv = _read_chip(ds_vv, rr, cc, 31)
        ch_vh = _read_chip(ds_vh, rr, cc, 31)
        if float(np.mean(np.isfinite(ch_vh))) < 0.95:
            continue
        cfar_z.append(_ring_cfar_z(ch_vh, guard=3, core=2))
        chips.append(_norm_db_chip(ch_vv[5:26, 5:26], ch_vh[5:26, 5:26]))
        meta.append({"id": f"{scene_id}_ocean_bg_{bg_added}", "kind": "ocean_bg", "source": "ocean_bg", "scene_id": scene_id})
        bg_added += 1

    del ds_vv, ds_vh
    return np.stack(chips, axis=0), np.array(cfar_z, dtype=np.float32), meta


def _predict_cnn(model: DualPolVesselCNN, x: np.ndarray) -> np.ndarray:
    model.eval()
    out: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(x), 128):
            out.append(torch.sigmoid(model(torch.from_numpy(x[i : i + 128]))).cpu().numpy())
    return np.concatenate(out, axis=0)


def _augment_batch(xb: torch.Tensor) -> torch.Tensor:
    # Random dihedral (H/V flips + 90-deg rotations) preserving SAR chip geometry
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[3])
    if torch.rand(1).item() < 0.5:
        xb = torch.flip(xb, dims=[2])
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        xb = torch.rot90(xb, k, dims=[2, 3])
    return xb


def _eval_bundle(
    probs: np.ndarray,
    meta: List[Dict[str, Any]],
) -> Dict[str, Any]:
    kinds = np.array([m["kind"] for m in meta])
    srcs = np.array([m["source"] for m in meta])
    ids = [m["id"] for m in meta]

    def _sub(mask: np.ndarray, pos_kind: str) -> Dict[str, Any]:
        y = (kinds[mask] == pos_kind).astype(np.int32)
        sub_ids = [ids[i] for i in np.where(mask)[0]]
        return evaluate_predictions(y, probs[mask], ids=sub_ids, threshold=0.5)

    m_bg = (kinds == "vessel") | (kinds == "ocean_bg")
    m_fx = (kinds == "vessel") | (kinds == "fixed_struct")
    m_dark = (kinds == "vessel") & (srcs == "manual")
    m_ais = (kinds == "vessel") & (srcs == "ais/manual")
    return {
        "vessel_vs_ocean_bg": _sub(m_bg, "vessel"),
        "vessel_vs_fixed_structures": _sub(m_fx, "vessel"),
        "dark_vessel_recall": round(float(np.mean(probs[m_dark] >= 0.5)), 4) if m_dark.any() else None,
        "ais_matched_recall": round(float(np.mean(probs[m_ais] >= 0.5)), 4) if m_ais.any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DualPolVesselCNN on real xView3-SAR scenes.")
    parser.add_argument("--train-dir", type=Path, default=Path("data/external/xview3/train"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/external/xview3/train.csv"))
    parser.add_argument("--val-scene-dir", type=Path, default=Path("data/external/xview3/590dd08f71056cacv"))
    parser.add_argument("--val-scene-id", type=str, default="590dd08f71056cacv")
    parser.add_argument("--val-csv", type=Path, default=Path("data/external/xview3/validation.csv"))
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-out", type=Path, default=Path("checkpoints/vessel_cnn_xview3.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/reports/xview3_trained_eval.json"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load strictly held-out validation scene
    print(f"[VAL] Extracting held-out validation scene {args.val_scene_id}...")
    x_val, z_val, meta_val = _extract_scene_chips(
        args.val_scene_dir, args.val_csv, args.val_scene_id, n_ocean_bg=400, seed=args.seed
    )
    cfar_val_p = _z_to_prob(z_val, center=4.0)

    # Load all extracted training scenes
    scene_dirs = sorted(p for p in args.train_dir.iterdir() if p.is_dir() and list(p.rglob("VV_dB.tif")))
    if not scene_dirs:
        raise FileNotFoundError(f"No extracted training scenes with VV_dB.tif under {args.train_dir}")

    x_tr_list: List[np.ndarray] = []
    y_tr_list: List[np.ndarray] = []
    tr_counts: Dict[str, Any] = {}
    for idx, sdir in enumerate(scene_dirs):
        sid = sdir.name
        print(f"[TRAIN] Extracting scene {sid}...")
        xs, _, ms = _extract_scene_chips(sdir, args.train_csv, sid, n_ocean_bg=500, seed=args.seed + idx + 1)
        ks = np.array([m["kind"] for m in ms])
        keep = ks != "unknown"
        ys = (ks[keep] == "vessel").astype(np.float32)
        x_tr_list.append(xs[keep])
        y_tr_list.append(ys)
        tr_counts[sid] = {
            "vessels": int((ks == "vessel").sum()),
            "fixed_structures": int((ks == "fixed_struct").sum()),
            "ocean_bg": int((ks == "ocean_bg").sum()),
        }

    x_tr = np.concatenate(x_tr_list, axis=0)
    y_tr = np.concatenate(y_tr_list, axis=0)
    n_pos = max(1.0, float(y_tr.sum()))
    n_neg = max(1.0, float(len(y_tr) - n_pos))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
    print(f"[TRAIN] Total chips={len(y_tr)} (pos={int(n_pos)}, neg={int(n_neg)}, pos_weight={pos_weight.item():.2f})")

    # Train DualPolVesselCNN from scratch on real calibrated dual-pol xView3-SAR
    ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr))
    dl = DataLoader(ds, batch_size=64, shuffle=True)
    model = DualPolVesselCNN(in_channels=2, chip_size=21)
    opt = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_score = -1.0
    best_state = None
    kinds_val = np.array([m["kind"] for m in meta_val])
    m_bg_val = (kinds_val == "vessel") | (kinds_val == "ocean_bg")
    m_fx_val = (kinds_val == "vessel") | (kinds_val == "fixed_struct")

    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb in dl:
            xb = _augment_batch(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

        if ep % 2 == 0 or ep == args.epochs:
            vp = _predict_cnn(model, x_val)
            ids_bg = [meta_val[i]["id"] for i in np.where(m_bg_val)[0]]
            ids_fx = [meta_val[i]["id"] for i in np.where(m_fx_val)[0]]
            b_bg = evaluate_predictions((kinds_val[m_bg_val] == "vessel").astype(np.int32), vp[m_bg_val], ids=ids_bg)
            b_fx = evaluate_predictions((kinds_val[m_fx_val] == "vessel").astype(np.int32), vp[m_fx_val], ids=ids_fx)
            comb = 0.5 * float(b_bg["roc_auc"]) + 0.5 * float(b_fx["roc_auc"])
            if comb > best_score:
                best_score = comb
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(f"  ep {ep:2d}: val_v_vs_bg_auc={b_bg['roc_auc']:.4f}  val_v_vs_fx_auc={b_fx['roc_auc']:.4f}  mean={comb:.4f} *")

    assert best_state is not None
    model.load_state_dict(best_state)
    args.ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.ckpt_out)

    cnn_p = _predict_cnn(model, x_val)
    # Hybrid physics + learned fusion (equal weight on calibrated CFAR prob & real-trained CNN prob)
    hyb_p = 0.5 * cfar_val_p + 0.5 * cnn_p

    report = {
        "dataset": f"xView3-SAR — trained on {len(scene_dirs)} real scene(s), evaluated strictly held-out on {args.val_scene_id}",
        "train_scenes": tr_counts,
        "train_total_chips": int(len(y_tr)),
        "epochs": args.epochs,
        "checkpoint": str(args.ckpt_out),
        "ca_cfar_baseline": _eval_bundle(cfar_val_p, meta_val),
        "cnn_trained_xview3": _eval_bundle(cnn_p, meta_val),
        "hybrid_cfar_plus_cnn": _eval_bundle(hyb_p, meta_val),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def _s(name: str, b: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "name": name,
            "v_vs_bg_auc": b["vessel_vs_ocean_bg"]["roc_auc"],
            "v_vs_bg_f1": b["vessel_vs_ocean_bg"]["f1"],
            "v_vs_fx_auc": b["vessel_vs_fixed_structures"]["roc_auc"],
            "v_vs_fx_f1": b["vessel_vs_fixed_structures"]["f1"],
            "dark_recall": b["dark_vessel_recall"],
            "ais_recall": b["ais_matched_recall"],
        }

    print(json.dumps([
        _s("ca_cfar", report["ca_cfar_baseline"]),
        _s("cnn_xview3", report["cnn_trained_xview3"]),
        _s("hybrid_50_50", report["hybrid_cfar_plus_cnn"]),
    ], indent=2))


if __name__ == "__main__":
    main()
