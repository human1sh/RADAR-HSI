from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.data.bhoonidhi import load_dotenv_file


GFW_EVENTS_URL = "https://gateway.api.globalfishingwatch.org/v3/events"

GFW_DATASETS = {
    "port_visits": "public-global-port-visits-events:latest",
    "encounters": "public-global-encounters-events:latest",
    "loitering": "public-global-loitering-events:latest",
    "ais_gaps": "public-global-gaps-events:latest",
}


def resolve_gfw_token(project_root: Optional[Path] = None) -> Optional[str]:
    root = (project_root or Path.cwd()).resolve()
    local_env = load_dotenv_file(root / ".env")
    return os.environ.get("GFW_API_TOKEN") or local_env.get("GFW_API_TOKEN") or None


def _bbox_to_geojson_polygon(bbox: Tuple[float, float, float, float]) -> Dict[str, Any]:
    w, s, e, n = [float(v) for v in bbox]
    return {
        "type": "Polygon",
        "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
    }


def _entries_to_fc(entries: List[Dict[str, Any]], kind: str, polarity: str) -> Dict[str, Any]:
    feats: List[Dict[str, Any]] = []
    for ev in entries:
        pos = ev.get("position") or {}
        lat, lon = pos.get("lat"), pos.get("lon")
        if lat is None or lon is None:
            continue
        vessel = ev.get("vessel") or {}
        feats.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(float(lon), 6), round(float(lat), 6)]},
                "properties": {
                    "layer_kind": kind,
                    "polarity": polarity,  # "positive" | "negative"
                    "event_type": str(ev.get("type", kind)),
                    "vessel_name": str(vessel.get("name") or vessel.get("ssvid") or "Unknown Vessel"),
                    "mmsi": str(vessel.get("ssvid") or ""),
                    "flag": str(vessel.get("flag") or ""),
                    "vessel_type": str(vessel.get("type") or ""),
                    "start_utc": str(ev.get("start") or ""),
                    "end_utc": str(ev.get("end") or ""),
                },
            }
        )
    return {"type": "FeatureCollection", "features": feats}


def fetch_gfw_port_activity(
    bbox: Tuple[float, float, float, float],
    token: str,
    days_back: int = 180,
    limit_per_layer: int = 50,
    timeout_sec: int = 20,
) -> Dict[str, Any]:
    """
    Query Global Fishing Watch v3 Events API for real maritime activity inside a
    port's seaward corridor bbox:
      - Positive (white shipping): port_visits
      - Negative (suspicious/dark): encounters (STS), loitering, ais_gaps
    """
    now = datetime.now(timezone.utc)
    start_date = (now - timedelta(days=int(days_back))).strftime("%Y-%m-%d")
    end_date = now.strftime("%Y-%m-%d")
    geom = _bbox_to_geojson_polygon(bbox)

    results: Dict[str, Dict[str, Any]] = {}
    totals: Dict[str, int] = {}
    errors: Dict[str, str] = {}

    polarity_map = {
        "port_visits": "positive",
        "encounters": "negative",
        "loitering": "negative",
        "ais_gaps": "negative",
    }

    for key, ds_id in GFW_DATASETS.items():
        body = {
            "datasets": [ds_id],
            "startDate": start_date,
            "endDate": end_date,
            "geometry": geom,
        }
        req = urllib.request.Request(
            f"{GFW_EVENTS_URL}?limit={int(limit_per_layer)}&offset=0",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "User-Agent": "RADAR-HSI/2.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            entries = data.get("entries") or []
            totals[key] = int(data.get("total", len(entries)))
            results[key] = _entries_to_fc(entries, kind=f"gfw_{key}", polarity=polarity_map[key])
        except urllib.error.HTTPError as e:
            totals[key] = 0
            results[key] = {"type": "FeatureCollection", "features": []}
            errors[key] = f"HTTP {e.code}"
        except Exception as e:
            totals[key] = 0
            results[key] = {"type": "FeatureCollection", "features": []}
            errors[key] = f"{type(e).__name__}: {e}"

    return {
        "source": "Global Fishing Watch API v3 (Real AIS Behavioral Events)",
        "window": {"start_date": start_date, "end_date": end_date, "days_back": int(days_back)},
        "totals": totals,
        "returned": {k: len(v["features"]) for k, v in results.items()},
        "positive_total": totals.get("port_visits", 0),
        "negative_total": totals.get("encounters", 0) + totals.get("loitering", 0) + totals.get("ais_gaps", 0),
        "errors": errors,
        "layers": results,
    }
