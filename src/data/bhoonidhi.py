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

    uid = (
        user_id
        or os.environ.get("BHOONIDHI_USER_ID")
        or local_env.get("BHOONIDHI_USER_ID")
        or lumen_env.get("BHOONIDHI_USER_ID")
    )
    pwd = (
        password
        or os.environ.get("BHOONIDHI_PASSWORD")
        or local_env.get("BHOONIDHI_PASSWORD")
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

    extracted_dirs: Dict[str, Path] = {}
    for role, zp in zip_paths.items():
        ex_dir = raw_dir / role
        if not ex_dir.exists() or not any(ex_dir.iterdir()):
            ex_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(ex_dir)
        extracted_dirs[role] = ex_dir
    return extracted_dirs
