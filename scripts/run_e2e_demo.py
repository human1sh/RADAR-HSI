#!/usr/bin/env python3
"""Single-command end-to-end operational report runner for RADAR-HSI v3.0.

Chains all verified components without modifying credentials or downloading
unbounded raw imagery:
  1. GFW v3 live/cached multi-theatre AIS behavioral ingestion + VOI SQLite store
  2. Independent SSDD zero-shot SAR chip benchmark (if downloaded locally)
  3. Hard-negative bright-clutter SSDD stress test (if downloaded locally)
  4. Unified JSON + Markdown operational report

Usage:
    python3 scripts/run_e2e_demo.py
    python3 scripts/run_e2e_demo.py --fetch-gfw
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]


def _run_step(cmd: list[str], label: str) -> None:
    print(f"[E2E] {label}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=ROOT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {proc.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RADAR-HSI end-to-end verification & report pipeline.")
    parser.add_argument("--fetch-gfw", action="store_true", help="Refresh live GFW v3 events using .env token.")
    parser.add_argument("--out-json", type=Path, default=Path("outputs/reports/e2e_summary.json"))
    parser.add_argument("--out-md", type=Path, default=Path("outputs/reports/E2E_OPERATIONAL_REPORT.md"))
    args = parser.parse_args()

    py = sys.executable
    gfw_cmd = [py, "scripts/eval_gfw_live.py", "--out", "outputs/reports/gfw_live_eval.json"]
    if args.fetch_gfw:
        gfw_cmd.append("--fetch")
    _run_step(gfw_cmd, "GFW v3 VOI + SQLite WAL")

    ssdd_dir = ROOT / "data/external/ssdd/data"
    ssdd_eval: Dict[str, Any] = {}
    ssdd_hn_eval: Dict[str, Any] = {}
    if ssdd_dir.exists():
        _run_step(
            [py, "scripts/eval_ssdd.py", "--ssdd-dir", str(ssdd_dir), "--out", "outputs/reports/ssdd_eval.json"],
            "SSDD zero-shot SAR benchmark",
        )
        _run_step(
            [py, "scripts/eval_ssdd_fullscene.py", "--ssdd-dir", str(ssdd_dir), "--out", "outputs/reports/ssdd_hard_neg_eval.json"],
            "SSDD hard-negative clutter audit",
        )
        ssdd_eval = json.loads((ROOT / "outputs/reports/ssdd_eval.json").read_text(encoding="utf-8"))
        ssdd_hn_eval = json.loads((ROOT / "outputs/reports/ssdd_hard_neg_eval.json").read_text(encoding="utf-8"))

    gfw_eval = json.loads((ROOT / "outputs/reports/gfw_live_eval.json").read_text(encoding="utf-8"))
    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gfw_v3": {
            "api_totals": gfw_eval["api_totals_across_theatres"],
            "ingested_event_rows": gfw_eval["ingested_event_rows"],
            "unique_vessels": gfw_eval["unique_vessels"],
            "store_metrics": gfw_eval["store_metrics"],
        },
        "ssdd_random_bg": {
            "ca_cfar_auc": ssdd_eval.get("ca_cfar_baseline", {}).get("roc_auc"),
            "ca_cfar_f1": ssdd_eval.get("ca_cfar_baseline", {}).get("f1"),
            "cnn_auc": (ssdd_eval.get("dual_pol_vessel_cnn_zeroshot") or {}).get("roc_auc"),
            "cnn_f1": (ssdd_eval.get("dual_pol_vessel_cnn_zeroshot") or {}).get("f1"),
        } if ssdd_eval else None,
        "ssdd_hard_neg": {
            "ca_cfar_auc": ssdd_hn_eval.get("ca_cfar_hard_neg", {}).get("roc_auc"),
            "ca_cfar_f1": ssdd_hn_eval.get("ca_cfar_hard_neg", {}).get("f1"),
            "cnn_auc": (ssdd_hn_eval.get("dual_pol_vessel_cnn_zeroshot_hard_neg") or {}).get("roc_auc"),
            "cnn_f1": (ssdd_hn_eval.get("dual_pol_vessel_cnn_zeroshot_hard_neg") or {}).get("f1"),
        } if ssdd_hn_eval else None,
    }

    (ROOT / args.out_json).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# RADAR-HSI v3.0 — End-to-End Operational Report",
        "",
        f"Generated UTC: `{summary['generated_utc']}`",
        "",
        "## 1. Live Global Fishing Watch v3 (3 Indian Naval Theatres)",
        f"- **API Totals:** `{summary['gfw_v3']['api_totals']}`",
        f"- **Ingested:** `{summary['gfw_v3']['ingested_event_rows']}` rows / `{summary['gfw_v3']['unique_vessels']}` unique vessels",
        f"- **SQLite WAL:** ingest `{summary['gfw_v3']['store_metrics']['ingest_ms']} ms`, top-25 VOI query `{summary['gfw_v3']['store_metrics']['top_voi_query_ms']} ms`",
        "",
    ]
    if summary["ssdd_random_bg"]:
        r = summary["ssdd_random_bg"]
        h = summary["ssdd_hard_neg"] or {}
        md += [
            "## 2. Independent Human-Labelled SSDD SAR Benchmark (Zero-Shot)",
            "| Eval Mode | `CA-CFAR` AUC / F1 | `DualPolVesselCNN` AUC / F1 |",
            "|---|---:|---:|",
            f"| Random non-ship bg | `{r['ca_cfar_auc']}` / `{r['ca_cfar_f1']}` | `{r['cnn_auc']}` / `{r['cnn_f1']}` |",
            f"| Hard-negative bright clutter | `{h.get('ca_cfar_auc')}` / `{h.get('ca_cfar_f1')}` | `{h.get('cnn_auc')}` / `{h.get('cnn_f1')}` |",
            "",
        ]
    (ROOT / args.out_md).write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
