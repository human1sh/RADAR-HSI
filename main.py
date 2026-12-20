from __future__ import annotations

import argparse
import json

from src.config import load_config
from src.data.port_resolver import list_registered_ports
from src.pipeline import (
    run_all_mumbai,
    stage_cpp_benchmark,
    stage_download,
    stage_ingest,
    stage_onnx,
    stage_port_run,
    stage_radar,
    stage_spectral,
    stage_transformer,
    stage_zeroshot_aoi,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RADAR-HSI: Indian Ocean Maritime Domain Awareness (ISRO EOS-04 SAR + EOS-06 OCM-3)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
        p.add_argument("--bhoonidhi-user", default=None, help="ISRO Bhoonidhi User ID")
        p.add_argument("--bhoonidhi-password", default=None, help="ISRO Bhoonidhi Password")
        p.add_argument("--bhoonidhi-prompt", action="store_true", help="Prompt interactively for credentials")

    for cmd in ("download", "ingest", "radar", "spectral", "transformer", "onnx", "eval", "all"):
        p = sub.add_parser(cmd)
        _add_common(p)
        if cmd in ("download", "ingest"):
            p.add_argument("--aoi", default="mumbai_arabian_sea")
            p.add_argument("--force", action="store_true")

    p_aoi = sub.add_parser("aoi", help="Run zero-shot inference on held-out naval AOI")
    _add_common(p_aoi)
    p_aoi.add_argument("--name", default="andaman_malacca", help="AOI key in configs/default.yaml")

    sub.add_parser("ports", help="List registered East/West Coast civil & military ports")

    p_port = sub.add_parser("port", help="Run sovereign v2.0 dual-use ISR + EO analysis on ANY Indian coastal city/port")
    _add_common(p_port)
    p_port.add_argument("--city", required=True, help="Indian coastal city or civil/military port (e.g. Kochi, Visakhapatnam, Karwar, Chennai)")
    p_port.add_argument("--ais", default=None, help="Optional real AIS CSV/GeoJSON track file")
    p_port.add_argument("--no-cue", action="store_true", help="Skip LISS-4 catalog lookup")
    p_port.add_argument("--dry-run", action="store_true", help="Run full v2.0 pipeline on synthetic scene for offline verification")
    p_port.add_argument("--keep-raw", action="store_true", help="Keep raw Bhoonidhi ZIPs on disk instead of auto-cleaning after processing")

    p_worker = sub.add_parser("worker", help="Production overpass sync worker (polls Bhoonidhi for new passes across all ports)")
    p_worker.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    p_worker.add_argument("--interval-hours", type=float, default=12.0, help="Hours between STAC sync cycles")
    p_worker.add_argument("--keep-raw", action="store_true", help="Keep raw Bhoonidhi ZIPs on disk instead of auto-cleaning")
    p_worker.add_argument("--once", action="store_true", help="Run a single sync cycle and exit")

    p_cpp = sub.add_parser("cpp-bench", help="Benchmark C++17 CFAR, Hungarian & ONNX engine vs. Python")
    _add_common(p_cpp)
    p_cpp.add_argument("--aoi", default="mumbai_arabian_sea")

    p_dash = sub.add_parser("dashboard", help="Launch interactive RADAR-HSI v2.0 Maritime Command Center web app")
    p_dash.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    p_dash.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_dash.add_argument("--port", type=int, default=8050, help="Bind port")

    args = parser.parse_args()
    if args.command == "ports":
        for p in list_registered_ports():
            print(f"{p.slug:20s} | {p.coast:6s} | {p.port_type:14s} | EPSG:{p.utm_epsg} | {p.label}")
        return
    cfg = load_config(args.config)

    if args.command == "download":
        dirs = stage_download(
            cfg, aoi_name=args.aoi, user_id=args.bhoonidhi_user, password=args.bhoonidhi_password, prompt=args.bhoonidhi_prompt
        )
        print("Downloaded & extracted:", {k: str(v) for k, v in dirs.items()})
    elif args.command == "ingest":
        scene = stage_ingest(cfg, aoi_name=args.aoi, force=args.force)
        print("Ingested scene metadata:", json.dumps(scene.metadata, indent=2))
    elif args.command == "radar":
        scene = stage_ingest(cfg, "mumbai_arabian_sea")
        res = stage_radar(cfg, scene)
        print("Radar CNN metrics:", json.dumps(res["cnn_metrics"], indent=2))
        print("AIS stress test:", json.dumps(res["ais_res"]["doppler_hungarian"], indent=2))
    elif args.command == "spectral":
        scene = stage_ingest(cfg, "mumbai_arabian_sea")
        r_res = stage_radar(cfg, scene)
        s_res = stage_spectral(cfg, scene, r_res["slick_candidates"])
        print("Unmixing PhysicsAE:", json.dumps(s_res["unmix_res"]["physics_ae_metrics"], indent=2))
        print("Anomaly metrics:", json.dumps(s_res["anom_metrics"], indent=2))
        print("Slick gate:", json.dumps(s_res["gate_counts"], indent=2))
    elif args.command == "transformer":
        scene = stage_ingest(cfg, "mumbai_arabian_sea")
        r_res = stage_radar(cfg, scene)
        s_res = stage_spectral(cfg, scene, r_res["slick_candidates"])
        t_res = stage_transformer(cfg, scene, s_res)
        print("Transformer ablation:", json.dumps(t_res["ablation"], indent=2))
    elif args.command == "onnx":
        scene = stage_ingest(cfg, "mumbai_arabian_sea")
        r_res = stage_radar(cfg, scene)
        s_res = stage_spectral(cfg, scene, r_res["slick_candidates"])
        t_res = stage_transformer(cfg, scene, s_res)
        o_res = stage_onnx(cfg, r_res, t_res)
        print("ONNX benchmark:", json.dumps(o_res, indent=2))
    elif args.command in ("eval", "all"):
        summary = run_all_mumbai(
            cfg, user_id=args.bhoonidhi_user, password=args.bhoonidhi_password, prompt=args.bhoonidhi_prompt
        )
        print("Mumbai end-to-end complete. Metrics saved to outputs/reports/metrics.json")
        print(json.dumps(summary["mumbai_arabian_sea"]["radar"]["cnn_metrics"], indent=2))
    elif args.command == "aoi":
        zs = stage_zeroshot_aoi(
            cfg, aoi_name=args.name, user_id=args.bhoonidhi_user, password=args.bhoonidhi_password, prompt=args.bhoonidhi_prompt
        )
        print(f"Zero-shot AOI '{args.name}' complete:")
        print(json.dumps({k: zs[k] for k in ("os_cfar_vessels", "verified_vessels", "slick_gate_counts", "zeroshot_spectral_transformer")}, indent=2))
    elif args.command == "ports":
        for p in list_registered_ports():
            print(f"{p.slug:20s} | {p.coast:6s} | {p.port_type:14s} | EPSG:{p.utm_epsg} | {p.label}")
    elif args.command == "port":
        res = stage_port_run(
            cfg,
            city_or_port=args.city,
            ais_path=args.ais,
            cue_liss4=not args.no_cue,
            user_id=args.bhoonidhi_user,
            password=args.bhoonidhi_password,
            prompt=args.bhoonidhi_prompt,
            dry_run_synthetic=args.dry_run,
            cleanup_raw=not args.keep_raw,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "worker":
        import time
        from src.deploy.production import run_overpass_sync_cycle, structured_log

        while True:
            rep = run_overpass_sync_cycle(cfg, cleanup_raw=not args.keep_raw)
            structured_log("worker_cycle_complete", **rep)
            if args.once:
                print(json.dumps(rep, indent=2))
                break
            time.sleep(max(60.0, float(args.interval_hours) * 3600.0))
    elif args.command == "cpp-bench":
        res = stage_cpp_benchmark(cfg, aoi_name=args.aoi)
        print(json.dumps(res, indent=2))
    elif args.command == "dashboard":
        import uvicorn
        from src.viz.dashboard import create_dashboard_app

        app = create_dashboard_app(config_path=args.config)
        print(f"Launching RADAR-HSI v2.0 Command Center at http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
