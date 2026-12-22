#!/usr/bin/env python3
"""Lean CLI entrypoint for RADAR-HSI Space -> Air -> Sea Interdiction Tasking.

Usage:
    python3 main.py demo         # Build fusion_events.sqlite & interdiction summary
    python3 main.py serve        # Start FastAPI + Leaflet dashboard on port 8090
    python3 main.py swath-eval   # Unbiased 8x8 contiguous-swath xView3-SAR evaluation
    python3 main.py swath-sweep  # Unbiased 8x8 operating-point sweep (PR / FA per 100 km^2)
    python3 main.py eos04-eval   # Zero-shot eval on human-labelled Indian EOS-04 chips
    python3 main.py gfw-audit    # Real GFW v3 Indian AIS behavioral triage audit
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(script: str) -> int:
    return subprocess.call([sys.executable, str(ROOT / "scripts" / script)], cwd=str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RADAR-HSI: Space -> Air -> Sea Interdiction Tasking CLI"
    )
    parser.add_argument(
        "command",
        choices=("demo", "serve", "swath-eval", "swath-sweep", "eos04-eval", "gfw-audit"),
        help="Pipeline command to run",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()

    if args.command == "demo":
        raise SystemExit(_run("run_interdiction_demo.py"))
    if args.command == "swath-eval":
        raise SystemExit(_run("eval_xview3_swath.py"))
    if args.command == "swath-sweep":
        raise SystemExit(_run("sweep_xview3_swath_pr.py"))
    if args.command == "eos04-eval":
        raise SystemExit(_run("eval_eos04_human.py"))
    if args.command == "gfw-audit":
        raise SystemExit(_run("audit_gfw_real_triage.py"))
    if args.command == "serve":
        raise SystemExit(
            subprocess.call(
                [sys.executable, "-m", "uvicorn", "src.fusion.dashboard:app", "--host", args.host, "--port", str(args.port)],
                cwd=str(ROOT),
            )
        )


if __name__ == "__main__":
    main()
