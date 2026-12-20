from __future__ import annotations

import json
import logging
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.config import resolve_path


_LOGGER = logging.getLogger("radar_hsi.prod")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _LOGGER.addHandler(_handler)
    _LOGGER.setLevel(logging.INFO)


def structured_log(event: str, level: str = "INFO", **fields: Any) -> None:
    """Emit structured JSON operational log line for cloud/container log aggregators."""
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "service": "radar-hsi-v2",
        "event": event,
        **fields,
    }
    line = json.dumps(payload, default=str)
    if level == "ERROR":
        _LOGGER.error(line)
    elif level == "WARNING":
        _LOGGER.warning(line)
    else:
        _LOGGER.info(line)


def evict_raw_port_scratch(cfg: Dict[str, Any], port_slug: str) -> Dict[str, Any]:
    """
    Stateless crop-and-evict storage hygiene: remove ephemeral raw Bhoonidhi
    ZIPs / extracted rasters and processed NPZ cache for `port_slug` after
    compact vector GeoJSONs & metrics.json (~200 KB) have been persisted.
    """
    raw_dir = resolve_path(cfg, cfg["paths"]["data_raw"]) / port_slug
    proc_npz = resolve_path(cfg, cfg["paths"]["data_processed"]) / f"{port_slug}.npz"

    freed_bytes = 0
    removed_paths: List[str] = []

    if raw_dir.exists():
        for p in raw_dir.rglob("*"):
            if p.is_file():
                freed_bytes += p.stat().st_size
        shutil.rmtree(raw_dir, ignore_errors=True)
        removed_paths.append(str(raw_dir))

    if proc_npz.exists():
        freed_bytes += proc_npz.stat().st_size
        proc_npz.unlink(missing_ok=True)
        removed_paths.append(str(proc_npz))

    freed_mb = round(freed_bytes / (1024.0 * 1024.0), 2)
    structured_log("evict_raw_scratch", port=port_slug, freed_mb=freed_mb, removed=len(removed_paths))
    return {"port": port_slug, "freed_mb": freed_mb, "removed_paths": removed_paths}


class PortJobManager:
    """Thread-safe async background job queue for non-blocking EO port execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.total_submitted = 0
        self.total_succeeded = 0
        self.total_failed = 0

    def submit(
        self,
        city: str,
        fn: Callable[[], Dict[str, Any]],
        dry_run: bool = False,
        cleanup_raw: bool = False,
    ) -> Dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        rec: Dict[str, Any] = {
            "job_id": job_id,
            "city": city,
            "dry_run": dry_run,
            "cleanup_raw": cleanup_raw,
            "status": "queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "elapsed_s": None,
            "result_slug": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = rec
            self.total_submitted += 1

        def _worker() -> None:
            t0 = time.monotonic()
            with self._lock:
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["started_at"] = datetime.now(timezone.utc).isoformat()
            structured_log("job_started", job_id=job_id, city=city, dry_run=dry_run, cleanup_raw=cleanup_raw)
            try:
                res = fn()
                slug = (res.get("port") or {}).get("slug") or res.get("slug")
                with self._lock:
                    self._jobs[job_id]["status"] = "succeeded"
                    self._jobs[job_id]["result_slug"] = slug
                    self._jobs[job_id]["elapsed_s"] = round(time.monotonic() - t0, 2)
                    self._jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()
                    self.total_succeeded += 1
                structured_log("job_succeeded", job_id=job_id, city=city, slug=slug, elapsed_s=self._jobs[job_id]["elapsed_s"])
            except Exception as e:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["error"] = f"{type(e).__name__}: {e}"
                    self._jobs[job_id]["elapsed_s"] = round(time.monotonic() - t0, 2)
                    self._jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()
                    self.total_failed += 1
                structured_log("job_failed", level="ERROR", job_id=job_id, city=city, error=str(e))

        threading.Thread(target=_worker, name=f"radar-hsi-job-{job_id}", daemon=True).start()
        return dict(rec)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            return dict(rec) if rec else None

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            vals = list(self._jobs.values())
        return vals[-limit:][::-1]


def run_overpass_sync_cycle(
    cfg: Dict[str, Any],
    ports: Optional[List[str]] = None,
    cleanup_raw: bool = True,
) -> Dict[str, Any]:
    """
    Production overpass sync worker: checks ISRO Bhoonidhi STAC for newer
    EOS-04 SAR granule IDs across all registered ports, skips already-up-to-date
    ports, runs full v2.0 pipeline only when a new overpass arrives, and evicts
    raw scratch to keep persistent disk footprint minimal.
    """
    from src.data.bhoonidhi import (
        BHOONIDHI_BASE_URL,
        BhoonidhiClient,
        discover_port_granules,
        resolve_bhoonidhi_credentials,
    )
    from src.data.port_resolver import list_registered_ports, resolve_port_aoi
    from src.pipeline import stage_port_run

    root = Path(cfg["_project_root"])
    out_root = resolve_path(cfg, cfg["paths"]["outputs_dir"])
    uid, pwd = resolve_bhoonidhi_credentials(project_root=root)
    bcfg = cfg.get("bhoonidhi", {})
    client = BhoonidhiClient(
        uid,
        pwd,
        base_url=bcfg.get("base_url", BHOONIDHI_BASE_URL),
        request_delay_sec=float(bcfg.get("request_delay_sec", 6.5)),
    )

    target_ports = [resolve_port_aoi(p, allow_nominatim=False) for p in ports] if ports else list_registered_ports()
    report: Dict[str, Any] = {"updated": [], "up_to_date": [], "errors": {}}

    for port in target_ports:
        try:
            disc = discover_port_granules(client, port.bbox, include_liss4=False)
            latest_sar_id = (disc.get("granules") or {}).get("sar", {}).get("id")
            metrics_p = out_root / port.slug / "metrics.json"
            existing_sar_id = None
            if metrics_p.exists():
                existing = json.loads(metrics_p.read_text(encoding="utf-8"))
                existing_sar_id = (existing.get("granules") or {}).get("sar", {}).get("id")

            if latest_sar_id and latest_sar_id == existing_sar_id:
                structured_log("port_up_to_date", port=port.slug, sar_id=latest_sar_id)
                report["up_to_date"].append(port.slug)
                continue

            structured_log("port_new_overpass", port=port.slug, old_sar=existing_sar_id, new_sar=latest_sar_id)
            stage_port_run(
                cfg,
                city_or_port=port.slug,
                cue_liss4=False,
                allow_nominatim=False,
                use_latest=True,
                cleanup_raw=cleanup_raw,
            )
            report["updated"].append(port.slug)
        except Exception as e:
            structured_log("port_sync_error", level="ERROR", port=port.slug, error=str(e))
            report["errors"][port.slug] = f"{type(e).__name__}: {e}"

    return report
