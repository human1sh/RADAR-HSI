#!/usr/bin/env python3
"""Real GFW v3 Indian AIS Behavioral Triage & Anomaly Evidence Audit.

Analyzes real Global Fishing Watch v3 AIS events already downloaded across
India's maritime zones (Mumbai/Arabian Sea, Visakhapatnam, Paradip, and the
3 EEZ theatres in gfw_live_eval.json).

Produces:
  - Spatial-temporal event breakdown (port_visits, encounters, loitering, ais_gaps)
  - Ranked Value-of-Information (VOI) analyst triage queue using REAL AIS events
    (prioritizing dark AIS gaps, STS encounters, and sustained loitering)
  - Explicit honesty note: GFW events validate real Indian AIS behavioral triage
    and analyst evidence ranking — NOT pixel-level SAR hull detection.

Saves: outputs/reports/gfw_real_triage_audit.json
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _duration_hours(evt: dict[str, Any]) -> float:
    props = evt.get("properties") if isinstance(evt.get("properties"), dict) else evt
    if props.get("duration_hours") is not None:
        return float(props["duration_hours"])
    s = props.get("start_utc") or props.get("start")
    e = props.get("end_utc") or props.get("end")
    if s and e:
        try:
            t0 = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(str(e).replace("Z", "+00:00"))
            return max(0.0, (t1 - t0).total_seconds() / 3600.0)
        except ValueError:
            return 0.0
    return 0.0


def _score_event(evt: dict[str, Any], etype: str) -> tuple[float, str]:
    """Deterministic VOI priority score + human-readable evidence string."""
    dur_h = _duration_hours(evt)
    if etype == "ais_gaps":
        score = min(1.0, 0.75 + 0.002 * dur_h)
        return round(score, 3), f"AIS transmission gap ({dur_h:.1f} h) — dark-vessel candidate"
    if etype == "encounters":
        score = min(1.0, 0.65 + 0.015 * dur_h)
        return round(score, 3), f"At-sea encounter / STS candidate ({dur_h:.1f} h)"
    if etype == "loitering":
        score = min(0.95, 0.35 + 0.005 * dur_h)
        return round(score, 3), f"Offshore loitering ({dur_h:.1f} h)"
    return 0.10, "Routine port visit"


def _flatten_port_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    counts: Counter[str] = Counter()
    ranked: list[dict[str, Any]] = []
    layers = data.get("layers", {}) if isinstance(data, dict) else {}
    for etype in ("ais_gaps", "encounters", "loitering", "port_visits"):
        items = layers.get(etype) or []
        if isinstance(items, dict):
            items = items.get("entries") or items.get("features") or []
        if isinstance(items, list):
            counts[etype] += len(items)
            for ev in items:
                if not isinstance(ev, dict):
                    continue
                score, reason = _score_event(ev, etype)
                props = ev.get("properties") if isinstance(ev.get("properties"), dict) else ev
                geom = ev.get("geometry") if isinstance(ev.get("geometry"), dict) else {}
                coords = geom.get("coordinates") if isinstance(geom.get("coordinates"), list) else None
                pos = ev.get("position") or {}
                lon = coords[0] if coords and len(coords) >= 2 else (pos.get("lon") or ev.get("lon"))
                lat = coords[1] if coords and len(coords) >= 2 else (pos.get("lat") or ev.get("lat"))
                ranked.append({
                    "event_type": etype,
                    "voi_score": score,
                    "evidence": reason,
                    "lat": round(float(lat), 5) if lat is not None else None,
                    "lon": round(float(lon), 5) if lon is not None else None,
                    "start": props.get("start_utc") or props.get("start"),
                    "end": props.get("end_utc") or props.get("end"),
                    "flag": props.get("flag"),
                    "vessel_type": props.get("vessel_type"),
                })
    ranked.sort(key=lambda r: -r["voi_score"])
    return {
        "file": str(path.relative_to(ROOT)),
        "sampled_event_counts": dict(counts),
        "total_sampled_events": int(sum(counts.values())),
        "top_10_voi_queue": ranked[:10],
        "totals_reported": data.get("totals") if isinstance(data, dict) else None,
        "window": data.get("window") if isinstance(data, dict) else None,
    }


def main() -> None:
    ports = {}
    targets = [
        ("mumbai_arabian_sea", ROOT / "outputs" / "mumbai_arabian_sea" / "gfw_events_live.json"),
        ("visakhapatnam", ROOT / "outputs" / "visakhapatnam" / "gfw_events_live.json"),
        ("paradip", ROOT / "outputs" / "paradip" / "gfw_events_live.json"),
        ("andaman_malacca_eez", ROOT / "outputs" / "gfw_live" / "andaman_malacca_approach.json"),
        ("arabian_sea_eez", ROOT / "outputs" / "gfw_live" / "arabian_sea_eez.json"),
        ("bay_of_bengal_eez", ROOT / "outputs" / "gfw_live" / "bay_of_bengal_eez.json"),
    ]
    for name, p in targets:
        if p.exists():
            ports[name] = _flatten_port_file(p)
            print(f"=== {name} ===")
            print("  sampled:", ports[name]["sampled_event_counts"], "| totals:", ports[name]["totals_reported"])
            for row in ports[name]["top_10_voi_queue"][:3]:
                print(f"    VOI={row['voi_score']:.3f} [{row['event_type']}] {row['evidence']}")

    eez_path = ROOT / "outputs" / "reports" / "gfw_live_eval.json"
    eez_summary = {}
    if eez_path.exists():
        eez = json.loads(eez_path.read_text(encoding="utf-8"))
        for th, v in eez.get("theatres", {}).items():
            eez_summary[th] = v.get("totals", {})
        print("=== EEZ 180-day totals ===")
        for th, tot in eez_summary.items():
            print(f"  {th:26s}: {tot}")

    out = {
        "source": "Global Fishing Watch API v3 (Real Indian AIS Behavioral Events)",
        "honesty_note": (
            "Real GFW events validate behavioral triage, VOI prioritization, and evidence generation "
            "on live Indian maritime traffic. They do NOT substitute for pixel-level SAR hull labels "
            "(xView3-SAR / hand-labelled EOS-04)."
        ),
        "eez_180d_totals": eez_summary,
        "port_audits": ports,
    }
    out_path = ROOT / "outputs" / "reports" / "gfw_real_triage_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
