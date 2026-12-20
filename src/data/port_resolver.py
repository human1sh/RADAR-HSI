from __future__ import annotations

import json
import math
import re
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


# Approximate Indian mainland coastline polyline points (lon, lat) for coastal proximity & side detection.
_WEST_COAST_ANCHORS: List[Tuple[float, float]] = [
    (68.96, 22.24),  # Okha / Dwarka
    (70.22, 22.98),  # Kandla
    (70.80, 20.90),  # Veraval
    (72.83, 18.95),  # Mumbai
    (73.30, 16.99),  # Ratnagiri
    (73.81, 15.40),  # Goa / Mormugao
    (74.12, 14.81),  # Karwar
    (74.82, 12.91),  # Mangaluru
    (75.78, 11.25),  # Kozhikode
    (76.26, 9.96),   # Kochi
    (76.95, 8.48),   # Thiruvananthapuram / Vizhinjam
    (77.55, 8.08),   # Kanyakumari
]

_EAST_COAST_ANCHORS: List[Tuple[float, float]] = [
    (77.55, 8.08),   # Kanyakumari
    (78.15, 8.76),   # Thoothukudi (Tuticorin)
    (79.84, 10.76),  # Nagapattinam
    (79.83, 11.93),  # Puducherry
    (80.29, 13.08),  # Chennai
    (80.15, 14.44),  # Krishnapatnam
    (82.24, 16.96),  # Kakinada
    (83.30, 17.69),  # Visakhapatnam
    (84.90, 19.26),  # Gopalpur
    (86.67, 20.26),  # Paradip
    (87.02, 20.80),  # Dhamra
    (88.07, 22.02),  # Haldia / Sagar Island
]

_ISLAND_ANCHORS: List[Tuple[float, float]] = [
    (92.74, 11.67),  # Port Blair (Andaman)
    (93.83, 7.00),   # Great Nicobar / Campbell Bay
    (72.64, 10.57),  # Kavaratti (Lakshadweep)
]


@dataclass(frozen=True)
class PortAOI:
    slug: str
    label: str
    coast: str  # "west" | "east" | "island"
    command: str
    port_type: str  # "civil" | "military" | "civil_military"
    center_lon: float
    center_lat: float
    bbox: Tuple[float, float, float, float]  # (west, south, east, north)
    utm_epsg: int
    source: str  # "registry" | "nominatim"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d


def compute_utm_epsg(lon: float, lat: float) -> int:
    """Compute WGS84 UTM EPSG code from (lon, lat)."""
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return (32600 if lat >= 0.0 else 32700) + zone


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def classify_indian_coast(lon: float, lat: float, max_coastal_dist_km: float = 110.0) -> Tuple[str, str, float]:
    """
    Classify a coordinate into ('west' | 'east' | 'island'), naval command, and
    minimum distance (km) to the nearest Indian coastline anchor.
    Raises ValueError if the location is inland (farther than max_coastal_dist_km).
    """
    d_west = min(_haversine_km(lon, lat, a[0], a[1]) for a in _WEST_COAST_ANCHORS)
    d_east = min(_haversine_km(lon, lat, a[0], a[1]) for a in _EAST_COAST_ANCHORS)
    d_isl = min(_haversine_km(lon, lat, a[0], a[1]) for a in _ISLAND_ANCHORS)

    best_dist = min(d_west, d_east, d_isl)
    if best_dist > max_coastal_dist_km:
        raise ValueError(
            f"Location ({lat:.3f}N, {lon:.3f}E) is ~{best_dist:.0f} km from Indian coastline anchors "
            f"(limit {max_coastal_dist_km:.0f} km). RADAR-HSI is a maritime/coastal corridor engine; "
            f"please supply an Indian coastal city or port (e.g., Mumbai, Karwar, Kochi, Visakhapatnam, Chennai, Paradip)."
        )

    if d_isl <= d_west and d_isl <= d_east:
        cmd = "Andaman & Nicobar Command (ANC)" if lon > 85.0 else "Southern Naval Command (SNC)"
        return "island", cmd, d_isl
    if d_west <= d_east:
        cmd = "Southern Naval Command (SNC)" if lat < 12.2 else "Western Naval Command (WNC)"
        return "west", cmd, d_west
    return "east", "Eastern Naval Command (ENC)", d_east


def build_seaward_bbox(
    lon: float,
    lat: float,
    coast: str,
    half_width_deg: float = 0.45,
    half_height_deg: float = 0.45,
    seaward_shift_deg: float = 0.25,
) -> Tuple[float, float, float, float]:
    """
    Project a coastal city's bounding box seaward so the AOI covers the offshore
    port approach & shipping lane rather than inland urban sprawl.
    """
    if coast == "west":
        c_lon = lon - seaward_shift_deg
    elif coast == "east":
        c_lon = lon + seaward_shift_deg
    else:
        c_lon = lon

    west = round(c_lon - half_width_deg, 4)
    east = round(c_lon + half_width_deg, 4)
    south = round(lat - half_height_deg, 4)
    north = round(lat + half_height_deg, 4)
    return (west, south, east, north)


def slugify_port_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return s or "custom_port"


def load_port_registry(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    path = registry_path or (Path(__file__).resolve().parents[2] / "configs" / "ports.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_registered_ports(registry_path: Optional[Path] = None) -> List[PortAOI]:
    reg = load_port_registry(registry_path)
    out: List[PortAOI] = []
    for slug, spec in reg.get("ports", {}).items():
        center = spec["center"]
        bbox = tuple(float(v) for v in spec["bbox"])
        out.append(
            PortAOI(
                slug=slug,
                label=spec["label"],
                coast=spec["coast"],
                command=spec["command"],
                port_type=spec["port_type"],
                center_lon=float(center[0]),
                center_lat=float(center[1]),
                bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                utm_epsg=int(spec["utm_epsg"]),
                source="registry",
            )
        )
    return out


def _geocode_nominatim_india(query: str, timeout_sec: int = 15) -> Tuple[float, float, str]:
    qs = urllib.parse.urlencode(
        {"q": query, "countrycodes": "in", "format": "json", "limit": 3}
    )
    url = f"https://nominatim.openstreetmap.org/search?{qs}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "RADAR-HSI/2.0 (Sovereign Maritime EO Engine)"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    if not items:
        raise ValueError(f"Could not geocode Indian coastal city/port '{query}' via Nominatim.")
    top = items[0]
    return float(top["lon"]), float(top["lat"]), str(top.get("display_name", query))


def resolve_port_aoi(
    city_or_port: str,
    registry_path: Optional[Path] = None,
    allow_nominatim: bool = True,
    max_coastal_dist_km: float = 110.0,
) -> PortAOI:
    """
    Resolve any Indian coastal city or civil/military port into a PortAOI with
    seaward-shifted bbox and auto-UTM EPSG.
    """
    q = city_or_port.strip().lower()
    if not q:
        raise ValueError("City or port name cannot be empty.")

    reg = load_port_registry(registry_path)
    ports = reg.get("ports", {})

    # 1. Exact slug or alias match
    for slug, spec in ports.items():
        aliases = [slug.lower(), spec["label"].lower()] + [a.lower() for a in spec.get("aliases", [])]
        if q == slug.lower() or q in aliases or any(q == a for a in aliases):
            center = spec["center"]
            bbox = tuple(float(v) for v in spec["bbox"])
            return PortAOI(
                slug=slug,
                label=spec["label"],
                coast=spec["coast"],
                command=spec["command"],
                port_type=spec["port_type"],
                center_lon=float(center[0]),
                center_lat=float(center[1]),
                bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                utm_epsg=int(spec["utm_epsg"]),
                source="registry",
            )

    # 2. Substring match on registry aliases (e.g., "vizag port" -> visakhapatnam)
    for slug, spec in ports.items():
        aliases = [slug.lower()] + [a.lower() for a in spec.get("aliases", [])]
        if any(a in q or q in a for a in aliases if len(a) >= 4):
            center = spec["center"]
            bbox = tuple(float(v) for v in spec["bbox"])
            return PortAOI(
                slug=slug,
                label=spec["label"],
                coast=spec["coast"],
                command=spec["command"],
                port_type=spec["port_type"],
                center_lon=float(center[0]),
                center_lat=float(center[1]),
                bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                utm_epsg=int(spec["utm_epsg"]),
                source="registry",
            )

    if not allow_nominatim:
        raise ValueError(
            f"Port '{city_or_port}' not found in local registry and allow_nominatim=False. "
            f"Registered ports: {sorted(ports.keys())}"
        )

    # 3. Dynamic Nominatim geocode + coastal proximity validation + seaward bbox projection
    lon, lat, display_name = _geocode_nominatim_india(city_or_port)
    coast, command, _ = classify_indian_coast(lon, lat, max_coastal_dist_km=max_coastal_dist_km)
    sc = reg.get("seaward_corridor", {})
    bbox = build_seaward_bbox(
        lon,
        lat,
        coast=coast,
        half_width_deg=float(sc.get("half_width_deg", 0.45)),
        half_height_deg=float(sc.get("half_height_deg", 0.45)),
        seaward_shift_deg=float(sc.get("seaward_shift_deg", 0.25)),
    )
    utm_epsg = compute_utm_epsg(lon, lat)
    short_name = display_name.split(",")[0].strip()
    return PortAOI(
        slug=slugify_port_name(short_name),
        label=f"{short_name} Coastal Corridor ({coast.title()} Coast)",
        coast=coast,
        command=command,
        port_type="civil",
        center_lon=lon,
        center_lat=lat,
        bbox=bbox,
        utm_epsg=utm_epsg,
        source="nominatim",
    )
