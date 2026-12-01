from __future__ import annotations

import argparse
import json

from src.config import load_config
from src.pipeline import (
    run_all_mumbai,
    stage_download,
    stage_ingest,
    stage_onnx,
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

    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
