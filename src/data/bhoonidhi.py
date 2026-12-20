from __future__ import annotations

import getpass
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


BHOONIDHI_BASE_URL = "https://bhoonidhi-api.nrsc.gov.in"


def load_dotenv_file(env_path: Path) -> Dict[str, str]:
    """Minimal zero-dependency .env parser for local BHOONIDHI_* credentials."""
    vals: Dict[str, str] = {}
    if not env_path.exists():
        return vals
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def resolve_bhoonidhi_credentials(
    user_id: Optional[str] = None,
    password: Optional[str] = None,
    prompt: bool = False,
    project_root: Optional[Path] = None,
) -> Tuple[str, str]:
    """
    Resolve ISRO Bhoonidhi credentials in priority order without copying secrets:
      1. Explicit CLI arguments (--bhoonidhi-user / --bhoonidhi-password)
      2. Environment variables (BHOONIDHI_USER_ID / BHOONIDHI_PASSWORD)
      3. Local ./.env file
      4. Read-only sibling ../LUMEN/.env fallback
      5. Interactive getpass prompt (if prompt=True)
    """
    root = (project_root or Path.cwd()).resolve()
    local_env = load_dotenv_file(root / ".env")
    lumen_env = load_dotenv_file(root.parent / "LUMEN" / ".env")
    lumen10_env = load_dotenv_file(root.parent / "10_NMC_LUMEN" / ".env")
    shvaas_env = load_dotenv_file(root.parent / "12_SHVAAS" / ".env")

    uid = (
        user_id
        or os.environ.get("BHOONIDHI_USER_ID")
        or local_env.get("BHOONIDHI_USER_ID")
        or shvaas_env.get("BHOONIDHI_USER_ID")
        or lumen10_env.get("BHOONIDHI_USER_ID")
        or lumen_env.get("BHOONIDHI_USER_ID")
    )
    pwd = (
        password
        or os.environ.get("BHOONIDHI_PASSWORD")
        or local_env.get("BHOONIDHI_PASSWORD")
        or shvaas_env.get("BHOONIDHI_PASSWORD")
        or lumen10_env.get("BHOONIDHI_PASSWORD")
        or lumen_env.get("BHOONIDHI_PASSWORD")
    )

    if prompt and (not uid or not pwd):
        uid = uid or input("ISRO Bhoonidhi User ID: ").strip()
        pwd = pwd or getpass.getpass("ISRO Bhoonidhi Password: ").strip()

    if not uid or not pwd:
        raise ValueError(
            "ISRO Bhoonidhi credentials required. Provide via --bhoonidhi-user/--bhoonidhi-password, "
            "BHOONIDHI_USER_ID/BHOONIDHI_PASSWORD env vars, ./.env, or ../LUMEN/.env."
        )
    return uid, pwd


class BhoonidhiClient:
    """Polite STAC + download client for ISRO NRSC Bhoonidhi API."""

    def __init__(
        self,
        user_id: str,
        password: str,
        base_url: str = BHOONIDHI_BASE_URL,
        request_delay_sec: float = 6.5,
        max_retries: int = 4,
        timeout_sec: int = 60,
    ) -> None:
        self.user_id = user_id
        self.password = password
        self.base_url = base_url.rstrip("/")
        self.request_delay_sec = request_delay_sec
        self.max_retries = max_retries
        self.timeout_sec = timeout_sec
        self._token: Optional[str] = None
        self._last_dl_ts: float = 0.0

    def authenticate(self, force_refresh: bool = False) -> str:
        """Authenticate against /auth/token and cache the JWT token for the session."""
        if self._token and not force_refresh:
            return self._token
        url = f"{self.base_url}/auth/token"
        payload = json.dumps(
            {"userId": self.user_id, "password": self.password, "grant_type": "password"}
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "RADAR-HSI/0.2"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Bhoonidhi authentication failed (HTTP {e.code}): {body}") from e

        token = data.get("access_token") or data.get("accessToken") or data.get("token")
        if not token:
            raise RuntimeError(f"Bhoonidhi auth succeeded but no token returned: {list(data.keys())}")
        self._token = token
        return token

    def search_online_scenes(
        self,
        collection: str,
        bbox: Tuple[float, float, float, float],
        datetime_range: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Query /data/search strictly filtered to Online='Y' downloadable granules."""
        token = self.authenticate()
        body: Dict[str, Any] = {
            "collections": [collection],
            "bbox": list(bbox),
            "filter": {"args": [{"property": "Online"}, "Y"], "op": "eq"},
            "filter-lang": "cql2-json",
            "limit": limit,
        }
        if datetime_range:
            body["datetime"] = datetime_range

        req = urllib.request.Request(
            f"{self.base_url}/data/search",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "*/*",
                "User-Agent": "RADAR-HSI/0.2",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        feats = data.get("features") or []
        for f in feats:
            f.setdefault("collection", collection)
        return feats

    def download_product(
        self,
        product_id: str,
        collection: str,
        out_zip_path: Path,
    ) -> Path:
        """
        Download a single Bhoonidhi product sequentially with polite inter-request sleep,
        atomic .part staging, Range resume, exponential backoff on 429/transient errors,
        and ZIP integrity verification.
        """
        out_zip_path = Path(out_zip_path)
        if out_zip_path.exists():
            try:
                with zipfile.ZipFile(out_zip_path, "r") as zf:
                    if zf.namelist():
                        return out_zip_path
            except zipfile.BadZipFile:
                out_zip_path.unlink(missing_ok=True)

        out_zip_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = out_zip_path.with_suffix(out_zip_path.suffix + ".part")
        qs = urllib.parse.urlencode({"id": product_id, "collection": collection})
        url = f"{self.base_url}/download?{qs}"

        # Enforce polite sequential spacing between downloads
        elapsed = time.monotonic() - self._last_dl_ts
        if self._last_dl_ts > 0 and elapsed < self.request_delay_sec:
            time.sleep(self.request_delay_sec - elapsed)

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            token = self.authenticate(force_refresh=(attempt > 1 and isinstance(last_err, urllib.error.HTTPError) and last_err.code == 401))
            existing = part_path.stat().st_size if part_path.exists() else 0
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "*/*",
                "User-Agent": "RADAR-HSI/0.2",
            }
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (existing > 0 and status == 206) else "wb"
                    with open(part_path, mode) as f:
                        while True:
                            chunk = resp.read(524288)
                            if not chunk:
                                break
                            f.write(chunk)
                self._last_dl_ts = time.monotonic()

                with zipfile.ZipFile(part_path, "r") as zf:
                    if not zf.namelist():
                        raise RuntimeError("Downloaded ZIP archive is empty.")
                part_path.replace(out_zip_path)
                return out_zip_path
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (402, 403, 404, 424):
                    raise RuntimeError(
                        f"Bhoonidhi rejected download for {collection}/{product_id} (HTTP {e.code})"
                    ) from e
                backoff = min(60.0, (2 ** attempt) * 3.0)
                print(f"  [Bhoonidhi retry {attempt}/{self.max_retries}] HTTP {e.code}; waiting {backoff:.0f}s...")
                time.sleep(backoff)
            except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, OSError, zipfile.BadZipFile) as e:
                last_err = e
                if isinstance(e, zipfile.BadZipFile):
                    part_path.unlink(missing_ok=True)
                backoff = min(45.0, (2 ** attempt) * 2.5)
                print(f"  [Bhoonidhi retry {attempt}/{self.max_retries}] {type(e).__name__}: {e}; waiting {backoff:.0f}s...")
                time.sleep(backoff)

        raise RuntimeError(
            f"Bhoonidhi download failed after {self.max_retries} attempts for {collection}/{product_id}: {last_err}"
        )


def download_aoi_granules(
    cfg: Dict[str, Any],
    aoi_name: str,
    user_id: Optional[str] = None,
    password: Optional[str] = None,
    prompt: bool = False,
) -> Dict[str, Path]:
    """Download and extract all configured granules sequentially for an AOI."""
    aoi_cfg = cfg["aois"][aoi_name]
    raw_dir = Path(cfg["_project_root"]) / cfg["paths"]["data_raw"] / aoi_name
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Check if all ZIPs already exist locally before prompting/authenticating
    granules = aoi_cfg["granules"]
    zip_paths = {role: raw_dir / f"{role}_{spec['id']}.zip" for role, spec in granules.items()}
    need_dl = [r for r, p in zip_paths.items() if not p.exists()]

    if need_dl:
        uid, pwd = resolve_bhoonidhi_credentials(
            user_id=user_id,
            password=password,
            prompt=prompt,
            project_root=Path(cfg["_project_root"]),
        )
        bcfg = cfg.get("bhoonidhi", {})
        client = BhoonidhiClient(
            uid,
            pwd,
            base_url=bcfg.get("base_url", BHOONIDHI_BASE_URL),
            request_delay_sec=float(bcfg.get("request_delay_sec", 6.5)),
            max_retries=int(bcfg.get("max_retries", 4)),
            timeout_sec=int(bcfg.get("timeout_sec", 60)),
        )
        for role in need_dl:
            spec = granules[role]
            print(f"[Download] {aoi_name} | {role}: {spec['collection']} / {spec['id']} ...")
            client.download_product(spec["id"], spec["collection"], zip_paths[role])
            print(f"  -> Saved {zip_paths[role].name} ({zip_paths[role].stat().st_size / 1e6:.1f} MB)")

    import shutil

    extracted_dirs: Dict[str, Path] = {}
    for role, zp in zip_paths.items():
        ex_dir = raw_dir / role
        marker = ex_dir / ".granule_id"
        expected_id = str(granules[role]["id"])
        current_id = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
        if (not ex_dir.exists()) or (not any(ex_dir.iterdir())) or (current_id != expected_id):
            if ex_dir.exists():
                shutil.rmtree(ex_dir)
            ex_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(ex_dir)
            marker.write_text(expected_id, encoding="utf-8")
        extracted_dirs[role] = ex_dir
    return extracted_dirs


def _parse_feature_datetime(feat: Dict[str, Any]) -> Optional[float]:
    """Parse STAC feature datetime to POSIX timestamp (seconds)."""
    from datetime import datetime, timezone

    props = feat.get("properties") or {}
    raw = props.get("datetime") or props.get("start_datetime") or props.get("DOP") or ""
    if not raw:
        return None
    s = str(raw).strip().replace("Z", "+00:00")
    for fmt in (None, "%d-%b-%Y", "%Y-%m-%d", "%Y%m%d"):
        try:
            if fmt is None:
                dt = datetime.fromisoformat(s)
            else:
                dt = datetime.strptime(s[:11], fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return None


def _bbox_iou_fraction(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    """Fraction of target bbox `a` covered by candidate bbox `b`."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    return float(inter / area_a)


def _feature_bbox(feat: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    bb = feat.get("bbox")
    if isinstance(bb, (list, tuple)) and len(bb) >= 4:
        return (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
    return None


def select_best_granule_pair(
    sar_features: List[Dict[str, Any]],
    rrs_features: List[Dict[str, Any]],
    chl_features: List[Dict[str, Any]],
    tsm_features: List[Dict[str, Any]],
    target_bbox: Tuple[float, float, float, float],
    max_gap_days_steps: Tuple[int, ...] = (14, 30, 60, 120),
) -> Dict[str, Any]:
    """
    Rank and select the LATEST sovereign EOS-04 SAR + EOS-06 OCM-3 (RRS/CHL/TSM)
    granule bundle with strong bbox overlap and minimal temporal gap, with graceful
    degradation if only one sensor has Online='Y' granules.
    """
    def _cov(feat: Dict[str, Any]) -> float:
        bb = _feature_bbox(feat)
        return _bbox_iou_fraction(target_bbox, bb) if bb else 0.25

    def _ts(feat: Dict[str, Any]) -> float:
        return _parse_feature_datetime(feat) or 0.0

    def _prioritize_latest(feats: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not feats:
            return []
        # Keep granules with meaningful AOI overlap (>= 30% of max available overlap), then sort LATEST first
        max_cov = max(_cov(f) for f in feats)
        min_cov = max(0.15, 0.35 * max_cov)
        good = [f for f in feats if _cov(f) >= min_cov] or feats
        return sorted(good, key=lambda f: (_ts(f), _cov(f)), reverse=True)

    sar_sorted = _prioritize_latest(sar_features)
    rrs_sorted = _prioritize_latest(rrs_features)

    def _match_ocm_companion(rrs_feat: Dict[str, Any], comp_feats: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not comp_feats:
            return None
        rrs_ts = _parse_feature_datetime(rrs_feat)
        rrs_id = str(rrs_feat.get("id", ""))
        rrs_prefix = "_".join(rrs_id.split("_")[:4])
        for f in comp_feats:
            if rrs_prefix and rrs_prefix in str(f.get("id", "")):
                return f
        if rrs_ts is not None:
            return min(
                comp_feats,
                key=lambda f: abs((_parse_feature_datetime(f) or 0.0) - rrs_ts),
            )
        return comp_feats[0]

    best_sar: Optional[Dict[str, Any]] = None
    best_rrs: Optional[Dict[str, Any]] = None
    best_gap_days: Optional[float] = None

    if sar_sorted and rrs_sorted:
        # Strongly favor the most recent SAR + OCM-3 pair within progressive gap windows
        max_ts = max(max(_ts(f) for f in sar_sorted), max(_ts(f) for f in rrs_sorted), 1.0)
        for max_gap in max_gap_days_steps:
            candidates: List[Tuple[float, float, Dict[str, Any], Dict[str, Any]]] = []
            for sf in sar_sorted[:20]:
                s_ts = _parse_feature_datetime(sf)
                s_cov = _cov(sf)
                for rf in rrs_sorted[:20]:
                    r_ts = _parse_feature_datetime(rf)
                    r_cov = _cov(rf)
                    gap_d = abs(s_ts - r_ts) / 86400.0 if (s_ts is not None and r_ts is not None) else 999.0
                    if gap_d <= max_gap:
                        age_days = max(0.0, (max_ts - (s_ts or 0.0)) / 86400.0)
                        # Recency first, then small temporal gap, then overlap
                        score = -0.02 * age_days - 0.01 * gap_d + 0.5 * (s_cov + r_cov)
                        candidates.append((score, gap_d, sf, rf))
            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                _, best_gap_days, best_sar, best_rrs = candidates[0]
                break

        if best_sar is None:
            best_sar = sar_sorted[0]
            best_rrs = rrs_sorted[0]
            s_ts = _parse_feature_datetime(best_sar)
            r_ts = _parse_feature_datetime(best_rrs)
            if s_ts is not None and r_ts is not None:
                best_gap_days = abs(s_ts - r_ts) / 86400.0
    elif sar_sorted:
        best_sar = sar_sorted[0]
    elif rrs_sorted:
        best_rrs = rrs_sorted[0]

    granules: Dict[str, Dict[str, str]] = {}
    if best_sar is not None:
        granules["sar"] = {
            "collection": str(best_sar.get("collection", "EOS-04_SAR-MRS_L2B")),
            "id": str(best_sar["id"]),
        }
    if best_rrs is not None:
        granules["ocm_rrs"] = {
            "collection": str(best_rrs.get("collection", "EOS-06_OCM-LAC_L2C-RRS")),
            "id": str(best_rrs["id"]),
        }
        chl = _match_ocm_companion(best_rrs, chl_features)
        tsm = _match_ocm_companion(best_rrs, tsm_features)
        if chl is not None:
            granules["ocm_chl"] = {
                "collection": str(chl.get("collection", "EOS-06_OCM-LAC_L2C-CHL")),
                "id": str(chl["id"]),
            }
        if tsm is not None:
            granules["ocm_tsm"] = {
                "collection": str(tsm.get("collection", "EOS-06_OCM-LAC_L2C-TSM")),
                "id": str(tsm["id"]),
            }

    mode = (
        "dual_sensor"
        if ("sar" in granules and "ocm_rrs" in granules)
        else ("sar_only" if "sar" in granules else ("ocm_only" if "ocm_rrs" in granules else "none"))
    )
    return {
        "mode": mode,
        "temporal_gap_days": None if best_gap_days is None else round(float(best_gap_days), 2),
        "granules": granules,
        "counts": {
            "sar_online": len(sar_features),
            "ocm_rrs_online": len(rrs_features),
            "ocm_chl_online": len(chl_features),
            "ocm_tsm_online": len(tsm_features),
        },
    }


def discover_port_granules(
    client: BhoonidhiClient,
    bbox: Tuple[float, float, float, float],
    datetime_range: Optional[str] = None,
    limit: int = 50,
    include_liss4: bool = False,
) -> Dict[str, Any]:
    """
    Live sovereign Bhoonidhi STAC discovery for any Indian port bounding box.
    Queries EOS-04 SAR MRS L2B + EOS-06 OCM-3 L2C (RRS/CHL/TSM) and optionally
    ResourceSat-2A LISS-4 catalog scenes for tip-and-cue.
    """
    sar_feats = client.search_online_scenes("EOS-04_SAR-MRS_L2B", bbox, datetime_range=datetime_range, limit=limit)
    rrs_feats = client.search_online_scenes("EOS-06_OCM-LAC_L2C-RRS", bbox, datetime_range=datetime_range, limit=limit)
    chl_feats = client.search_online_scenes("EOS-06_OCM-LAC_L2C-CHL", bbox, datetime_range=datetime_range, limit=limit)
    tsm_feats = client.search_online_scenes("EOS-06_OCM-LAC_L2C-TSM", bbox, datetime_range=datetime_range, limit=limit)

    bundle = select_best_granule_pair(sar_feats, rrs_feats, chl_feats, tsm_feats, target_bbox=bbox)
    if include_liss4:
        liss4_feats: List[Dict[str, Any]] = []
        for col in ("ResourceSat-2A_LISS4-FMX_L2", "RS2A_LISS4_FMX_L2", "IRS-R2A_LISS4_FMX"):
            try:
                liss4_feats = client.search_online_scenes(col, bbox, datetime_range=datetime_range, limit=10)
                if liss4_feats:
                    break
            except Exception:
                continue
        bundle["liss4_candidates"] = [
            {
                "id": str(f.get("id", "")),
                "collection": str(f.get("collection", "")),
                "datetime": (f.get("properties") or {}).get("datetime"),
                "bbox": _feature_bbox(f),
            }
            for f in liss4_feats[:5]
        ]
    return bundle


def download_dynamic_port_granules(
    cfg: Dict[str, Any],
    port_slug: str,
    granules: Dict[str, Dict[str, str]],
    user_id: Optional[str] = None,
    password: Optional[str] = None,
    prompt: bool = False,
) -> Dict[str, Path]:
    """Download and extract dynamically discovered Bhoonidhi granules for a port."""
    raw_dir = Path(cfg["_project_root"]) / cfg["paths"]["data_raw"] / port_slug
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_paths = {role: raw_dir / f"{role}_{spec['id']}.zip" for role, spec in granules.items()}
    need_dl = [r for r, p in zip_paths.items() if not p.exists()]

    if need_dl:
        uid, pwd = resolve_bhoonidhi_credentials(
            user_id=user_id,
            password=password,
            prompt=prompt,
            project_root=Path(cfg["_project_root"]),
        )
        bcfg = cfg.get("bhoonidhi", {})
        client = BhoonidhiClient(
            uid,
            pwd,
            base_url=bcfg.get("base_url", BHOONIDHI_BASE_URL),
            request_delay_sec=float(bcfg.get("request_delay_sec", 6.5)),
            max_retries=int(bcfg.get("max_retries", 4)),
            timeout_sec=int(bcfg.get("timeout_sec", 60)),
        )
        for role in need_dl:
            spec = granules[role]
            print(f"[Download] {port_slug} | {role}: {spec['collection']} / {spec['id']} ...")
            client.download_product(spec["id"], spec["collection"], zip_paths[role])
            print(f"  -> Saved {zip_paths[role].name} ({zip_paths[role].stat().st_size / 1e6:.1f} MB)")

    import shutil

    extracted_dirs: Dict[str, Path] = {}
    for role, zp in zip_paths.items():
        ex_dir = raw_dir / role
        marker = ex_dir / ".granule_id"
        expected_id = str(granules[role]["id"])
        current_id = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
        if (not ex_dir.exists()) or (not any(ex_dir.iterdir())) or (current_id != expected_id):
            if ex_dir.exists():
                shutil.rmtree(ex_dir)
            ex_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(ex_dir)
            marker.write_text(expected_id, encoding="utf-8")
        extracted_dirs[role] = ex_dir
    return extracted_dirs
