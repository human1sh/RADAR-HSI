from __future__ import annotations

import asyncio
import json
import math
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.data.bhoonidhi import load_dotenv_file
from src.radar.tracking import KNOTS_TO_MPS, JosephCVKalmanFilter


AISSTREAM_WS_URL = "wss://stream.aisstream.io/v0/stream"
AISSTREAM_DEPRECATED = True
AISSTREAM_SUNSET_UTC = "2026-12-31T23:59:59Z"
# Covers India's West Coast (Arabian Sea), East Coast (Bay of Bengal), and Andaman & Nicobar
INDIA_EEZ_BBOX_AISSTREAM = [[[6.0, 67.0], [24.5, 95.5]]]


def resolve_aisstream_api_key(project_root: Optional[Path] = None) -> Optional[str]:
    root = (project_root or Path.cwd()).resolve()
    local_env = load_dotenv_file(root / ".env")
    return os.environ.get("AISSTREAM_API_KEY") or local_env.get("AISSTREAM_API_KEY") or None


def _lonlat_to_local_m(lon: float, lat: float, ref_lat: float = 15.0) -> Tuple[float, float]:
    """Fast local equirectangular metric projection (accurate for short-dt Kalman & STS)."""
    x = lon * 111320.0 * math.cos(math.radians(ref_lat))
    y = lat * 110540.0
    return x, y


class LiveAISStreamManager:
    """
    DEPRECATED (service sunset 2026-12-31 UTC): Real-time aisstream.io WebSocket
    client + SQLite UTC ring buffer + live Joseph-form CV Kalman spoofing gate &
    close-proximity STS detector.

    ``aisstream.io`` is permanently shutting down on December 31, 2026 (new API
    key creation is disabled). For ongoing real AIS ingestion, prefer:
      - Global Fishing Watch v3 Events API (``src/radar/gfw_client.py`` +
        ``scripts/eval_gfw_live.py``)
      - Historical AIS CSVs from NOAA MarineCadastre / DMA
        (``scripts/eval_real_ais.py``)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        db_path: Optional[Path] = None,
        retention_days: int = 7,
        max_speed_knots: float = 45.0,
        chi2_gate: float = 13.8155,
    ) -> None:
        self.api_key = api_key
        self.db_path = Path(db_path) if db_path else None
        self.retention_days = retention_days
        self.max_speed_knots = max_speed_knots
        self.chi2_gate = chi2_gate

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.connected = False
        self.last_error: Optional[str] = None
        self.total_pings = 0

        # Per-MMSI latest state & Joseph-form CV Kalman state
        self._vessels: Dict[str, Dict[str, Any]] = {}
        self._kf_state: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
        self._kf = JosephCVKalmanFilter(process_accel_std=0.05, meas_pos_std_m=60.0)
        self._spoof_alerts: List[Dict[str, Any]] = []

        if self.db_path is not None:
            self._init_db()

    def _init_db(self) -> None:
        assert self.db_path is not None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ais_pings (
                    mmsi TEXT NOT NULL,
                    ts_utc REAL NOT NULL,
                    lon REAL NOT NULL,
                    lat REAL NOT NULL,
                    sog REAL NOT NULL,
                    cog REAL NOT NULL,
                    name TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ais_ts ON ais_pings(ts_utc)")

    def _persist_ping(self, rec: Dict[str, Any]) -> None:
        if self.db_path is None:
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO ais_pings (mmsi, ts_utc, lon, lat, sog, cog, name) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    rec["mmsi"],
                    rec["timestamp_s"],
                    rec["lon"],
                    rec["lat"],
                    rec["sog_knots"],
                    rec["cog_deg"],
                    rec.get("ship_name", ""),
                ),
            )
            if self.total_pings % 500 == 0:
                cutoff = time.time() - self.retention_days * 86400.0
                conn.execute("DELETE FROM ais_pings WHERE ts_utc < ?", (cutoff,))

    def query_ais_at_utc(
        self,
        bbox: Tuple[float, float, float, float],
        target_utc_ts: float,
        window_sec: float = 600.0,
    ) -> List[Dict[str, Any]]:
        """
        Query saved real AIS pings closest to a satellite overpass UTC timestamp
        inside (west, south, east, north) for true dark-vessel correlation.
        """
        if self.db_path is None or not self.db_path.exists():
            return []
        w, s, e, n = bbox
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT mmsi, ts_utc, lon, lat, sog, cog, name
                FROM ais_pings
                WHERE ts_utc BETWEEN ? AND ?
                  AND lon BETWEEN ? AND ?
                  AND lat BETWEEN ? AND ?
                ORDER BY ABS(ts_utc - ?) ASC
                """,
                (target_utc_ts - window_sec, target_utc_ts + window_sec, w, e, s, n, target_utc_ts),
            ).fetchall()

        # Keep single closest ping per MMSI
        seen: Dict[str, Dict[str, Any]] = {}
        for mmsi, ts, lon, lat, sog, cog, name in rows:
            if mmsi not in seen:
                seen[mmsi] = {
                    "mmsi": str(mmsi),
                    "timestamp_s": float(ts),
                    "lon": float(lon),
                    "lat": float(lat),
                    "sog_knots": float(sog),
                    "cog_deg": float(cog),
                    "ship_name": str(name or ""),
                }
        return list(seen.values())

    def ingest_message(self, msg: Dict[str, Any], now_ts: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """
        Parse a single aisstream.io JSON message, update the live vessel table,
        and run the Joseph-form CV Kalman spoofing gate in real time.
        """
        if msg.get("MessageType") != "PositionReport":
            return None
        pr = (msg.get("Message") or {}).get("PositionReport") or {}
        meta = msg.get("MetaData") or {}

        mmsi = str(meta.get("MMSI") or pr.get("UserID") or "").strip()
        lat = pr.get("Latitude", meta.get("latitude"))
        lon = pr.get("Longitude", meta.get("longitude"))
        if not mmsi or lat is None or lon is None:
            return None
        lat_f, lon_f = float(lat), float(lon)
        if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
            return None

        sog = float(pr.get("Sog", 0.0) or 0.0)
        cog = float(pr.get("Cog", 0.0) or 0.0)
        ship_name = str(meta.get("ShipName", "") or "").strip()
        ts = float(now_ts if now_ts is not None else time.time())
        x_m, y_m = _lonlat_to_local_m(lon_f, lat_f)

        rec = {
            "mmsi": mmsi,
            "ship_name": ship_name or f"MMSI-{mmsi}",
            "lon": round(lon_f, 6),
            "lat": round(lat_f, 6),
            "x_m": x_m,
            "y_m": y_m,
            "sog_knots": round(sog, 2),
            "cog_deg": round(cog, 1),
            "timestamp_s": ts,
            "status": "WHITE_SHIPPING",
        }

        with self._lock:
            self.total_pings += 1
            if mmsi in self._kf_state:
                x_prev, P_prev, ts_prev = self._kf_state[mmsi]
                dt = max(1.0, ts - ts_prev)
                x_pred, P_pred = self._kf.predict(x_prev, P_prev, dt)
                z = np.array([x_m, y_m], dtype=np.float64)
                x_post, P_post, d2 = self._kf.update(x_pred, P_pred, z)
                dist_m = math.hypot(x_m - float(x_prev[0]), y_m - float(x_prev[1]))
                implied_kn = (dist_m / dt) / KNOTS_TO_MPS

                if d2 > self.chi2_gate or implied_kn > self.max_speed_knots:
                    rec["status"] = "SPOOF_ALERT"
                    alert = {
                        "mmsi": mmsi,
                        "ship_name": rec["ship_name"],
                        "lon": rec["lon"],
                        "lat": rec["lat"],
                        "timestamp_s": ts,
                        "mahalanobis_d2": round(float(d2), 2),
                        "implied_speed_knots": round(float(implied_kn), 2),
                        "reason": "teleportation_speed" if implied_kn > self.max_speed_knots else "kalman_innovation_gate",
                    }
                    self._spoof_alerts.append(alert)
                    self._spoof_alerts = self._spoof_alerts[-100:]
                    self._kf_state[mmsi] = (x_pred, P_pred, ts)
                else:
                    self._kf_state[mmsi] = (x_post, P_post, ts)
            else:
                sog_mps = sog * KNOTS_TO_MPS
                cog_rad = math.radians(cog)
                x0 = np.array([x_m, y_m, sog_mps * math.sin(cog_rad), sog_mps * math.cos(cog_rad)], dtype=np.float64)
                P0 = np.diag([3600.0, 3600.0, 25.0, 25.0]).astype(np.float64)
                self._kf_state[mmsi] = (x0, P0, ts)

            self._vessels[mmsi] = rec
            self._persist_ping(rec)
        return rec

    def get_snapshot(
        self,
        bbox: Optional[Tuple[float, float, float, float]] = None,
        max_age_sec: float = 1800.0,
    ) -> Dict[str, Any]:
        """Return live positive white-shipping & negative spoof/STS GeoJSON layers."""
        now = time.time()
        with self._lock:
            active = [
                v for v in self._vessels.values()
                if (now - float(v["timestamp_s"])) <= max_age_sec
            ]
            spoofs = [
                a for a in self._spoof_alerts
                if (now - float(a["timestamp_s"])) <= max_age_sec
            ]
            psd_fail = self._kf.psd_failures
            total_pings = self.total_pings
            connected = self.connected
            last_error = self.last_error

        if bbox is not None:
            w, s, e, n = bbox
            active = [v for v in active if w <= v["lon"] <= e and s <= v["lat"] <= n]
            spoofs = [a for a in spoofs if w <= a["lon"] <= e and s <= a["lat"] <= n]

        # Real-time close-proximity loitering / STS pairs (< 350 m, >= 1 slow vessel < 3 kn)
        sts_pairs: List[Dict[str, Any]] = []
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                vi, vj = active[i], active[j]
                d_m = math.hypot(vi["x_m"] - vj["x_m"], vi["y_m"] - vj["y_m"])
                if d_m <= 350.0 and (vi["sog_knots"] < 3.0 or vj["sog_knots"] < 3.0):
                    sts_pairs.append(
                        {
                            "mmsi_pair": f"{vi['mmsi']} / {vj['mmsi']}",
                            "lon": round(0.5 * (vi["lon"] + vj["lon"]), 6),
                            "lat": round(0.5 * (vi["lat"] + vj["lat"]), 6),
                            "separation_m": round(d_m, 1),
                        }
                    )

        def _to_fc(items: List[Dict[str, Any]], kind: str) -> Dict[str, Any]:
            feats = []
            for it in items:
                props = {k: v for k, v in it.items() if k not in ("x_m", "y_m")}
                props["layer_kind"] = kind
                feats.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [it["lon"], it["lat"]]},
                        "properties": props,
                    }
                )
            return {"type": "FeatureCollection", "features": feats}

        return {
            "configured": bool(self.api_key),
            "connected": connected,
            "last_error": last_error,
            "total_pings": total_pings,
            "active_vessels": len(active),
            "live_spoof_count": len(spoofs),
            "live_sts_count": len(sts_pairs),
            "kalman_psd_failures": psd_fail,
            "layers": {
                "live_ships": _to_fc(active, "live_white_shipping"),
                "live_spoofs": _to_fc(spoofs, "live_ais_spoof"),
                "live_sts": _to_fc(sts_pairs, "live_sts_proximity"),
            },
        }

    def start(self) -> bool:
        if not self.api_key:
            self.last_error = "AISSTREAM_API_KEY not set in environment or .env"
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="aisstream-ws", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        self.connected = False

    def _run_loop(self) -> None:
        asyncio.run(self._ws_worker())

    async def _ws_worker(self) -> None:
        import websockets

        backoff = 2.0
        sub_msg = json.dumps(
            {
                "APIKey": self.api_key,
                "BoundingBoxes": INDIA_EEZ_BBOX_AISSTREAM,
                "FilterMessageTypes": ["PositionReport"],
            }
        )
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(AISSTREAM_WS_URL, ping_interval=20, ping_timeout=20) as ws:
                    await ws.send(sub_msg)
                    self.connected = True
                    self.last_error = None
                    backoff = 2.0
                    async for raw in ws:
                        if self._stop_event.is_set():
                            break
                        try:
                            self.ingest_message(json.loads(raw))
                        except Exception:
                            continue
            except Exception as e:
                self.connected = False
                self.last_error = f"{type(e).__name__}: {e}"
                await asyncio.sleep(min(60.0, backoff))
                backoff *= 2.0
