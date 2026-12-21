"""RADAR-HSI v3.0 — Maritime Behaviour Anomalies, Ranked VOI Queue & Track Store.

Implements deterministic, analyst-auditable building blocks aligned with coastal
maritime security analytics workflows (modelled on DISC 14, PS 82):
  1. Loitering detection (low speed + tight spatial radius + sustained dwell).
  2. EEZ / IMBL boundary-crossing detection (polygon incursion / crossing transitions).
  3. Ranked Vessels-of-Interest (VOI) triage with structured evidence strings.
  4. SQLite WAL-mode track store benchmarked at 350,000 (3.5 lakh) track scale.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class TrackPoint:
    """Single geo-referenced vessel observation."""

    t_sec: float
    lat: float
    lon: float
    speed_kn: float = 0.0
    heading_deg: float = 0.0


@dataclass
class VesselRecord:
    """Track-level summary fed into anomaly rules and VOI ranking."""

    vessel_id: str
    points: List[TrackPoint] = field(default_factory=list)
    is_dark: bool = False
    dark_duration_min: float = 0.0
    ais_spoof_flag: bool = False
    sts_partner_id: Optional[str] = None
    sar_length_m: Optional[float] = None
    source: str = "sar_cfar"


@dataclass
class VOIAlert:
    """Ranked vessel of interest with auditable evidence strings."""

    vessel_id: str
    risk_score: float
    severity: str
    anomalies: List[str]
    evidence: List[str]
    source: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vessel_id": self.vessel_id,
            "risk_score": round(self.risk_score, 2),
            "severity": self.severity,
            "anomalies": self.anomalies,
            "evidence": self.evidence,
            "source": self.source,
        }


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS-84 points in meters."""
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def point_in_polygon(lat: float, lon: float, polygon: Sequence[Tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check on (lat, lon) ring."""
    if len(polygon) < 3:
        return False
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        yi, xi = polygon[i]
        yj, xj = polygon[j]
        intersects = ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) + 1e-15) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def detect_loitering(
    points: Sequence[TrackPoint],
    max_speed_kn: float = 1.5,
    max_radius_m: float = 500.0,
    min_dwell_min: float = 30.0,
) -> Tuple[bool, Optional[str]]:
    """Flag sustained low-speed station-keeping within a tight radius."""
    if len(points) < 2:
        return False, None
    ordered = sorted(points, key=lambda p: p.t_sec)
    dwell_min = (ordered[-1].t_sec - ordered[0].t_sec) / 60.0
    if dwell_min < min_dwell_min:
        return False, None
    mean_spd = sum(p.speed_kn for p in ordered) / len(ordered)
    if mean_spd > max_speed_kn:
        return False, None
    c_lat = sum(p.lat for p in ordered) / len(ordered)
    c_lon = sum(p.lon for p in ordered) / len(ordered)
    max_disp_m = max(_haversine_m(c_lat, c_lon, p.lat, p.lon) for p in ordered)
    if max_disp_m <= max_radius_m:
        msg = (
            f"Loitering: {dwell_min:.0f} min dwell, "
            f"mean speed {mean_spd:.2f} kn, radius {max_disp_m:.0f} m"
        )
        return True, msg
    return False, None


def detect_boundary_crossings(
    points: Sequence[TrackPoint],
    zone_polygon: Sequence[Tuple[float, float]],
    zone_name: str = "EEZ/IMBL buffer",
) -> Tuple[bool, Optional[str]]:
    """Flag a vessel crossing into or operating inside a restricted maritime polygon."""
    if not points or len(zone_polygon) < 3:
        return False, None
    ordered = sorted(points, key=lambda p: p.t_sec)
    states = [point_in_polygon(p.lat, p.lon, zone_polygon) for p in ordered]
    incursions = sum(1 for i in range(1, len(states)) if (not states[i - 1]) and states[i])
    if incursions > 0:
        return True, f"Boundary crossing: {incursions} entry event(s) into {zone_name}"
    if any(states):
        return True, f"Boundary incursion: track observed inside {zone_name}"
    return False, None


def _severity_label(score: float) -> str:
    if score >= 70.0:
        return "CRITICAL"
    if score >= 45.0:
        return "HIGH"
    if score >= 20.0:
        return "MEDIUM"
    return "LOW"


def rank_vessels_of_interest(
    vessels: Sequence[VesselRecord],
    restricted_zones: Optional[Dict[str, Sequence[Tuple[float, float]]]] = None,
    loiter_speed_kn: float = 1.5,
    loiter_radius_m: float = 500.0,
    loiter_dwell_min: float = 30.0,
) -> List[VOIAlert]:
    """Deterministically score and rank vessels with auditable evidence strings."""
    zones = restricted_zones or {}
    alerts: List[VOIAlert] = []

    for v in vessels:
        score = 0.0
        anomalies: List[str] = []
        evidence: List[str] = []

        if v.is_dark:
            score += 35.0
            anomalies.append("dark_vessel")
            if v.dark_duration_min > 0:
                evidence.append(f"Dark vessel: AIS absent for {v.dark_duration_min:.0f} min")
            else:
                evidence.append("Dark vessel: SAR hull detected without matching AIS")

        if v.ais_spoof_flag:
            score += 30.0
            anomalies.append("ais_spoof")
            evidence.append("AIS spoofing: kinematic Mahalanobis gate violation")

        if v.sts_partner_id:
            score += 20.0
            anomalies.append("sts_transfer")
            evidence.append(f"Possible offshore STS transfer near {v.sts_partner_id}")

        is_loiter, loiter_msg = detect_loitering(
            v.points,
            max_speed_kn=loiter_speed_kn,
            max_radius_m=loiter_radius_m,
            min_dwell_min=loiter_dwell_min,
        )
        if is_loiter and loiter_msg:
            score += 15.0
            anomalies.append("loitering")
            evidence.append(loiter_msg)

        for z_name, z_poly in zones.items():
            crossed, cross_msg = detect_boundary_crossings(v.points, z_poly, zone_name=z_name)
            if crossed and cross_msg:
                score += 25.0
                anomalies.append("boundary_crossing")
                evidence.append(cross_msg)

        if v.sar_length_m is not None and v.sar_length_m >= 100.0 and v.is_dark:
            score += 5.0
            evidence.append(f"Large uncooperative hull: estimated length {v.sar_length_m:.0f} m")

        score = min(100.0, score)
        alerts.append(
            VOIAlert(
                vessel_id=v.vessel_id,
                risk_score=score,
                severity=_severity_label(score),
                anomalies=anomalies,
                evidence=evidence or ["Nominal track — no rule triggers"],
                source=v.source,
            )
        )

    alerts.sort(key=lambda a: (-a.risk_score, a.vessel_id))
    return alerts


class MaritimeTrackStore:
    """Indexed SQLite WAL-mode track store for coastal MDA scale testing."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vessel_id TEXT NOT NULL,
                t_sec REAL NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                speed_kn REAL NOT NULL,
                risk_score REAL NOT NULL DEFAULT 0.0,
                is_dark INTEGER NOT NULL DEFAULT 0,
                anomalies_json TEXT NOT NULL DEFAULT '[]'
            )
            """
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tracks_risk_time ON tracks(risk_score DESC, t_sec DESC)"
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_tracks_geo ON tracks(lat, lon)")
        self.conn.commit()

    def bulk_insert(
        self,
        rows: Iterable[Tuple[str, float, float, float, float, float, int, str]],
        batch_size: int = 25_000,
    ) -> int:
        """Insert track rows in batches and return total rows inserted."""
        sql = (
            "INSERT INTO tracks "
            "(vessel_id, t_sec, lat, lon, speed_kn, risk_score, is_dark, anomalies_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        )
        inserted = 0
        buf: List[Tuple[str, float, float, float, float, float, int, str]] = []
        for row in rows:
            buf.append(row)
            if len(buf) >= batch_size:
                self.conn.executemany(sql, buf)
                inserted += len(buf)
                buf.clear()
        if buf:
            self.conn.executemany(sql, buf)
            inserted += len(buf)
        self.conn.commit()
        return inserted

    def query_top_voi(self, min_risk: float = 45.0, limit: int = 50) -> List[Dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT vessel_id, t_sec, lat, lon, speed_kn, risk_score, is_dark, anomalies_json
            FROM tracks
            WHERE risk_score >= ?
            ORDER BY risk_score DESC, t_sec DESC
            LIMIT ?
            """,
            (min_risk, limit),
        )
        out: List[Dict[str, Any]] = []
        for r in cur.fetchall():
            out.append(
                {
                    "vessel_id": r[0],
                    "t_sec": r[1],
                    "lat": r[2],
                    "lon": r[3],
                    "speed_kn": r[4],
                    "risk_score": r[5],
                    "is_dark": bool(r[6]),
                    "anomalies": json.loads(r[7]),
                }
            )
        return out

    def count_tracks(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0])

    def close(self) -> None:
        self.conn.close()


def benchmark_track_store(n_tracks: int = 350_000, db_path: str | Path = ":memory:") -> Dict[str, Any]:
    """Benchmark SQLite WAL store at target PS 82 scale (~3.5 lakh tracks)."""
    store = MaritimeTrackStore(db_path)
    t0 = time.perf_counter()

    def _gen() -> Iterable[Tuple[str, float, float, float, float, float, int, str]]:
        for i in range(n_tracks):
            dark = 1 if (i % 50 == 0) else 0
            risk = 85.0 if (i % 500 == 0) else (55.0 if dark else 10.0)
            anom = '["dark_vessel"]' if dark else "[]"
            yield (
                f"V-{i % 50000:05d}",
                1_700_000_000.0 + float(i % 86400),
                18.5 + (i % 200) * 0.005,
                72.0 + ((i // 200) % 200) * 0.005,
                float(i % 18),
                risk,
                dark,
                anom,
            )

    inserted = store.bulk_insert(_gen(), batch_size=25_000)
    ingest_s = time.perf_counter() - t0

    tq = time.perf_counter()
    top = store.query_top_voi(min_risk=70.0, limit=50)
    query_ms = (time.perf_counter() - tq) * 1000.0
    total = store.count_tracks()
    store.close()

    return {
        "n_tracks": total,
        "inserted": inserted,
        "ingest_s": round(ingest_s, 3),
        "ingest_tracks_per_s": round(inserted / max(1e-9, ingest_s), 0),
        "top_voi_query_ms": round(query_ms, 2),
        "top_voi_returned": len(top),
    }


if __name__ == "__main__":
    print(json.dumps(benchmark_track_store(350_000), indent=2))
