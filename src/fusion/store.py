"""Unified SQLite WAL store for fusion contacts, asset tasks, and analyst feedback."""
from __future__ import annotations

import csv
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "outputs" / "fusion" / "fusion_events.sqlite"
VALID_DECISIONS = ("ACCEPT_CUE", "CONFIRM_TARGET", "DISMISS_FA", "TRACK")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class FusionStore:
    """WAL-mode SQLite persistence backing the interdiction dashboard and feedback loop."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS contacts (
                packet_id TEXT PRIMARY KEY,
                t_obs_utc TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                p_vessel REAL NOT NULL,
                p_lo REAL NOT NULL,
                p_hi REAL NOT NULL,
                voi_score REAL NOT NULL,
                priority_tier TEXT NOT NULL,
                provenance TEXT NOT NULL,
                corridor_flags_json TEXT NOT NULL,
                packet_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN'
            );

            CREATE INDEX IF NOT EXISTS idx_contacts_voi ON contacts (voi_score DESC);
            CREATE INDEX IF NOT EXISTS idx_contacts_status ON contacts (status);
            CREATE INDEX IF NOT EXISTS idx_contacts_prov ON contacts (provenance);

            CREATE TABLE IF NOT EXISTS asset_tasks (
                task_id TEXT PRIMARY KEY,
                packet_id TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                tier TEXT NOT NULL,
                assigned_utc TEXT NOT NULL,
                eta_utc TEXT,
                packet_bytes INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'ASSIGNED',
                FOREIGN KEY (packet_id) REFERENCES contacts (packet_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS analyst_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                packet_id TEXT NOT NULL,
                decision TEXT NOT NULL CHECK(decision IN ('ACCEPT_CUE','CONFIRM_TARGET','DISMISS_FA','TRACK')),
                operator_note TEXT DEFAULT '',
                decided_utc TEXT NOT NULL,
                FOREIGN KEY (packet_id) REFERENCES contacts (packet_id) ON DELETE CASCADE
            );
            """
        )
        self.conn.commit()

    def upsert_contact(self, packet: dict[str, Any], status: str = "OPEN") -> None:
        c = packet["contact"]
        ci = c["p_vessel_ci95"]
        self.conn.execute(
            """
            INSERT INTO contacts (
                packet_id, t_obs_utc, lat, lon, p_vessel, p_lo, p_hi,
                voi_score, priority_tier, provenance, corridor_flags_json,
                packet_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(packet_id) DO UPDATE SET
                t_obs_utc=excluded.t_obs_utc,
                lat=excluded.lat,
                lon=excluded.lon,
                p_vessel=excluded.p_vessel,
                p_lo=excluded.p_lo,
                p_hi=excluded.p_hi,
                voi_score=excluded.voi_score,
                priority_tier=excluded.priority_tier,
                provenance=excluded.provenance,
                corridor_flags_json=excluded.corridor_flags_json,
                packet_json=excluded.packet_json
            """,
            (
                packet["packet_id"],
                c["t_obs_utc"],
                float(c["lat"]),
                float(c["lon"]),
                float(c["p_vessel"]),
                float(ci[0]),
                float(ci[1]),
                float(packet["voi_score"]),
                packet["priority_tier"],
                packet["provenance"],
                json.dumps(packet.get("corridor_flags", [])),
                json.dumps(packet, separators=(",", ":")),
                status,
            ),
        )
        self.conn.commit()

    def list_contacts(
        self,
        *,
        status: str | None = None,
        provenance: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if provenance:
            clauses.append("provenance = ?")
            params.append(provenance)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT packet_json, status FROM contacts {where} ORDER BY voi_score DESC LIMIT ?"
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            pkt = json.loads(r["packet_json"])
            pkt["_status"] = r["status"]
            out.append(pkt)
        return out

    def get_packet(self, packet_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT packet_json, status FROM contacts WHERE packet_id = ?", (packet_id,)
        ).fetchone()
        if not row:
            return None
        pkt = json.loads(row["packet_json"])
        pkt["_status"] = row["status"]
        return pkt

    def add_asset_task(
        self,
        *,
        task_id: str,
        packet_id: str,
        asset_id: str,
        tier: str,
        packet_bytes: int,
        eta_utc: str | None = None,
        status: str = "ASSIGNED",
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO asset_tasks (task_id, packet_id, asset_id, tier, assigned_utc, eta_utc, packet_bytes, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                asset_id=excluded.asset_id,
                tier=excluded.tier,
                eta_utc=excluded.eta_utc,
                packet_bytes=excluded.packet_bytes,
                status=excluded.status
            """,
            (task_id, packet_id, asset_id, tier, _utc_now_iso(), eta_utc, int(packet_bytes), status),
        )
        self.conn.commit()

    def list_asset_tasks(self, packet_id: str | None = None) -> list[dict[str, Any]]:
        if packet_id:
            rows = self.conn.execute(
                "SELECT * FROM asset_tasks WHERE packet_id = ? ORDER BY assigned_utc DESC", (packet_id,)
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM asset_tasks ORDER BY assigned_utc DESC").fetchall()
        return [dict(r) for r in rows]

    def record_feedback(
        self, packet_id: str, decision: str, operator_note: str = ""
    ) -> dict[str, Any]:
        if decision not in VALID_DECISIONS:
            raise ValueError(f"Invalid decision {decision!r}; expected one of {VALID_DECISIONS}")
        now = _utc_now_iso()
        cur = self.conn.execute(
            """
            INSERT INTO analyst_feedback (packet_id, decision, operator_note, decided_utc)
            VALUES (?, ?, ?, ?)
            """,
            (packet_id, decision, operator_note, now),
        )
        status_map = {
            "ACCEPT_CUE": "CUED_AIR",
            "CONFIRM_TARGET": "CONFIRMED_HANDOFF",
            "DISMISS_FA": "DISMISSED_FA",
            "TRACK": "TRACKING",
        }
        self.conn.execute(
            "UPDATE contacts SET status = ? WHERE packet_id = ?",
            (status_map[decision], packet_id),
        )
        self.conn.commit()
        return {
            "id": int(cur.lastrowid),
            "packet_id": packet_id,
            "decision": decision,
            "status": status_map[decision],
            "operator_note": operator_note,
            "decided_utc": now,
        }

    def list_feedback(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM analyst_feedback ORDER BY id DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def export_hard_negatives(self, out_csv: str | Path) -> int:
        """Export all DISMISS_FA verdicts so human feedback feeds back into CNN retraining."""
        rows = self.conn.execute(
            """
            SELECT c.packet_id, c.lat, c.lon, c.t_obs_utc, c.p_vessel, c.provenance,
                   f.operator_note, f.decided_utc
            FROM analyst_feedback f
            JOIN contacts c ON c.packet_id = f.packet_id
            WHERE f.decision = 'DISMISS_FA'
            ORDER BY f.id ASC
            """
        ).fetchall()
        p = Path(out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["packet_id", "lat", "lon", "t_obs_utc", "p_vessel", "provenance", "operator_note", "decided_utc"]
            )
            for r in rows:
                writer.writerow(
                    [
                        r["packet_id"],
                        r["lat"],
                        r["lon"],
                        r["t_obs_utc"],
                        r["p_vessel"],
                        r["provenance"],
                        r["operator_note"],
                        r["decided_utc"],
                    ]
                )
        return len(rows)

    def summary_counts(self) -> dict[str, Any]:
        total = int(self.conn.execute("SELECT COUNT(*) FROM contacts").fetchone()[0])
        fb_count = int(self.conn.execute("SELECT COUNT(*) FROM analyst_feedback").fetchone()[0])
        task_count = int(self.conn.execute("SELECT COUNT(*) FROM asset_tasks").fetchone()[0])
        prov_rows = self.conn.execute(
            "SELECT provenance, COUNT(*) AS cnt FROM contacts GROUP BY provenance"
        ).fetchall()
        by_prov = {r["provenance"]: int(r["cnt"]) for r in prov_rows}
        bytes_sum = int(
            self.conn.execute(
                "SELECT COALESCE(SUM(json_extract(packet_json, '$.packet_size_bytes')), 0) FROM contacts"
            ).fetchone()[0]
        )
        return {
            "total_contacts": total,
            "by_provenance": by_prov,
            "total_tasks": task_count,
            "feedback_count": fb_count,
            "total_kb_transmitted": round(bytes_sum / 1024.0, 2),
        }

    def close(self) -> None:
        self.conn.close()
