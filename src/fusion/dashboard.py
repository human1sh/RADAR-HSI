"""FastAPI backend serving the Space -> Air -> Sea Interdiction Tasking Dashboard.

Endpoints:
  - GET  /                         -> Single-screen Leaflet operator dashboard
  - GET  /api/contacts?dt_hours=3  -> Ranked contacts with live recomputed drift ellipses
  - GET  /api/corridors            -> Approximate public maritime corridors for map overlay
  - GET  /api/packets/{packet_id}  -> Full < 5 KB JSON packet + optional CoT XML
  - GET  /api/routes?asset_id=...  -> Endurance-constrained MPA route vs lawnmower baseline
  - POST /api/handoff/{packet_id}  -> Plan OPV (+ fast interceptor) sea handoff & persist task
  - POST /api/feedback             -> Persist analyst verdict to SQLite WAL
  - GET  /api/metrics              -> Summary KPIs (contacts, KB sent, flight hrs saved, feedback)
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .asset_router import (
    lawnmower_baseline,
    load_generic_assets,
    plan_air_scout_route,
    plan_sea_handoff,
)
from .corridor_context import load_corridors
from .store import DEFAULT_DB_PATH, FusionStore
from .tasking_packet import compute_drift_ellipse, to_cot_xml

STATIC_DIR = Path(__file__).resolve().parent / "static"


class FeedbackRequest(BaseModel):
    packet_id: str
    decision: str = Field(..., pattern="^(ACCEPT_CUE|CONFIRM_TARGET|DISMISS_FA|TRACK)$")
    note: str = ""


def _resolve_store(db_path: str | Path | None = None) -> FusionStore:
    target = db_path or os.environ.get("RADAR_HSI_FUSION_DB") or DEFAULT_DB_PATH
    return FusionStore(target)


def create_app(db_path: str | Path | None = None) -> FastAPI:
    """App factory so tests can inject an isolated temporary SQLite database."""
    app = FastAPI(
        title="RADAR-HSI Interdiction Tasking Dashboard",
        version="1.0",
        description="Unclassified Space -> Air -> Sea multi-sensor fusion & < 5 KB tasking prototype.",
    )
    app.state.db_path = Path(db_path) if db_path else Path(os.environ.get("RADAR_HSI_FUSION_DB") or DEFAULT_DB_PATH)
    assets = load_generic_assets()
    assets_by_id = {a.asset_id: a for a in assets}
    corridors = load_corridors()

    def get_store() -> FusionStore:
        return FusionStore(app.state.db_path)

    @app.get("/", response_class=HTMLResponse)
    def index() -> Any:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>Dashboard static/index.html missing</h1>", status_code=500)
        return FileResponse(html_path)

    @app.get("/api/corridors")
    def get_corridors() -> dict[str, Any]:
        return corridors

    @app.get("/api/offline-coastline")
    def get_offline_coastline() -> dict[str, Any]:
        geo_path = Path(__file__).resolve().parents[2] / "configs" / "india_coast_offline.geojson"
        if not geo_path.exists():
            return {"type": "FeatureCollection", "features": []}
        return json.loads(geo_path.read_text(encoding="utf-8"))

    @app.get("/api/contacts")
    def get_contacts(
        dt_hours: float = Query(3.0, ge=0.0, le=24.0),
        provenance: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        store = get_store()
        try:
            packets = store.list_contacts(status=status, provenance=provenance)
        finally:
            store.close()

        items: list[dict[str, Any]] = []
        for pkt in packets:
            c = pkt["contact"]
            base_drift = pkt.get("drift_ellipse", {})
            live_drift = compute_drift_ellipse(
                lat=c["lat"],
                lon=c["lon"],
                dt_hours=dt_hours,
                max_speed_kts=float(base_drift.get("assumed_max_speed_kts", 14.0)),
                heading_deg=base_drift.get("heading_deg"),
            )
            p_copy = dict(pkt)
            p_copy["drift_ellipse"] = live_drift
            items.append(p_copy)

        return {"dt_hours": dt_hours, "count": len(items), "contacts": items}

    @app.get("/api/packets/{packet_id}")
    def get_packet(packet_id: str, include_cot: bool = True) -> dict[str, Any]:
        store = get_store()
        try:
            pkt = store.get_packet(packet_id)
        finally:
            store.close()
        if not pkt:
            raise HTTPException(status_code=404, detail=f"Packet {packet_id} not found")
        resp: dict[str, Any] = {
            "packet": pkt,
            "packet_size_bytes": pkt.get("packet_size_bytes", 0),
        }
        if include_cot:
            resp["cot_xml"] = to_cot_xml(pkt)
        return resp

    @app.get("/api/routes")
    def get_routes(asset_id: str = Query("mpa_lr_1")) -> dict[str, Any]:
        asset = assets_by_id.get(asset_id)
        if not asset or asset.tier != "AIR":
            air_ids = [a.asset_id for a in assets if a.tier == "AIR"]
            raise HTTPException(status_code=404, detail=f"Unknown air asset {asset_id}; valid={air_ids}")

        store = get_store()
        try:
            packets = [p for p in store.list_contacts() if p.get("_status") != "DISMISSED_FA"]
        finally:
            store.close()

        theatre_packets = [
            p for p in packets if 0.0 <= float(p["contact"]["lat"]) <= 28.0 and 55.0 <= float(p["contact"]["lon"]) <= 100.0
        ] or packets
        route = plan_air_scout_route(asset, theatre_packets)

        if theatre_packets:
            lats = [float(p["contact"]["lat"]) for p in theatre_packets]
            lons = [float(p["contact"]["lon"]) for p in theatre_packets]
            box = (min(lats) - 0.5, min(lons) - 0.5, max(lats) + 0.5, max(lons) + 0.5)
            exp_in_box = sum(float(p["contact"]["p_vessel"]) for p in theatre_packets)
        else:
            box = (6.0, 62.0, 22.0, 94.0)
            exp_in_box = 0.0

        baseline = lawnmower_baseline(box, asset, exp_in_box)
        gain_ratio = (
            round(route["expected_targets_found"] / max(1e-6, baseline["expected_targets_found"]), 2)
            if baseline["expected_targets_found"] > 0
            else None
        )
        return {
            "asset": {
                "asset_id": asset.asset_id,
                "callsign": asset.callsign,
                "platform_class": asset.platform_class,
                "cruise_kts": asset.cruise_kts,
                "endurance_h": asset.endurance_h,
                "sweep_width_km": asset.sweep_width_km,
            },
            "available_air_assets": [
                {"asset_id": a.asset_id, "callsign": a.callsign, "platform_class": a.platform_class}
                for a in assets
                if a.tier == "AIR"
            ],
            "voi_route": route,
            "lawnmower_baseline": baseline,
            "expected_targets_gain_ratio": gain_ratio,
        }

    @app.post("/api/handoff/{packet_id}")
    def post_handoff(packet_id: str) -> dict[str, Any]:
        store = get_store()
        try:
            pkt = store.get_packet(packet_id)
            if not pkt:
                raise HTTPException(status_code=404, detail=f"Packet {packet_id} not found")
            surface = [a for a in assets if a.tier == "SEA"]
            interceptors = [a for a in assets if a.tier == "SEA_HANDOFF"]
            handoff = plan_sea_handoff(pkt, surface, interceptors)
            eta_utc = (
                (datetime.now(timezone.utc) + timedelta(hours=handoff["eta_hours"]))
                .replace(microsecond=0)
                .isoformat()
                .replace("+00:00", "Z")
            )
            store.add_asset_task(
                task_id=f"TASK-{packet_id}-SEA",
                packet_id=packet_id,
                asset_id=handoff["opv_asset_id"],
                tier="SEA",
                eta_utc=eta_utc,
                packet_bytes=int(pkt.get("packet_size_bytes", 0)),
                status="HANDOFF_ASSIGNED",
            )
            store.record_feedback(packet_id, "CONFIRM_TARGET", f"Handoff -> {handoff['opv_callsign']}")
        finally:
            store.close()
        return {"status": "ok", "handoff": handoff}

    @app.post("/api/feedback")
    def post_feedback(req: FeedbackRequest) -> dict[str, Any]:
        store = get_store()
        try:
            pkt = store.get_packet(req.packet_id)
            if not pkt:
                raise HTTPException(status_code=404, detail=f"Packet {req.packet_id} not found")
            fb = store.record_feedback(req.packet_id, req.decision, req.note)
            if req.decision == "ACCEPT_CUE":
                store.add_asset_task(
                    task_id=f"TASK-{req.packet_id}-AIR",
                    packet_id=req.packet_id,
                    asset_id="mpa_lr_1",
                    tier="AIR",
                    packet_bytes=int(pkt.get("packet_size_bytes", 0)),
                    status="CUED",
                )
        finally:
            store.close()
        return {"status": "ok", "feedback": fb}

    @app.get("/api/metrics")
    def get_metrics() -> dict[str, Any]:
        store = get_store()
        try:
            counts = store.summary_counts()
            packets = [p for p in store.list_contacts() if p.get("_status") != "DISMISSED_FA"]
        finally:
            store.close()

        mpa = assets_by_id.get("mpa_lr_1") or next(a for a in assets if a.tier == "AIR")
        theatre_packets = [
            p for p in packets if 0.0 <= float(p["contact"]["lat"]) <= 28.0 and 55.0 <= float(p["contact"]["lon"]) <= 100.0
        ] or packets
        route = plan_air_scout_route(mpa, theatre_packets)
        if theatre_packets:
            lats = [float(p["contact"]["lat"]) for p in theatre_packets]
            lons = [float(p["contact"]["lon"]) for p in theatre_packets]
            box = (min(lats) - 0.5, min(lons) - 0.5, max(lats) + 0.5, max(lons) + 0.5)
            exp_in_box = sum(float(p["contact"]["p_vessel"]) for p in theatre_packets)
        else:
            box = (6.0, 62.0, 22.0, 94.0)
            exp_in_box = 0.0
        baseline = lawnmower_baseline(box, mpa, exp_in_box)
        gain_ratio = (
            round(route["expected_targets_found"] / max(1e-6, baseline["expected_targets_found"]), 2)
            if baseline["expected_targets_found"] > 0
            else None
        )
        return {
            **counts,
            "air_route_flight_h": route["flight_hours"],
            "air_route_budget_h": route["endurance_budget_h"],
            "flight_hours_spare": round(max(0.0, route["endurance_budget_h"] - route["flight_hours"]), 2),
            "voi_expected_targets": route["expected_targets_found"],
            "lawnmower_expected_targets": baseline["expected_targets_found"],
            "expected_targets_gain_ratio": gain_ratio,
            "max_packet_bytes_limit": 5120,
            "unclassified_notice": "Generic platform envelopes & approximate public corridors only.",
        }

    return app


app = create_app()
