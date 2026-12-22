"""Sovereign environment context adapter (INSAT-3DR cloud mask + INCOIS/IMD sea-state).

Operational mode plugs into authorized MOSDAC (INSAT-3DR/3DS) and INCOIS/IMD feeds.
Offline / demo mode uses deterministic Indian-Ocean seasonal climatology priors so the
dashboard and packet builder remain 100% functional on air-gapped defence networks.
"""
from __future__ import annotations

import math
from typing import Any


def _seasonal_monsoon_prior(lat: float, lon: float, month: int) -> tuple[float, float, float]:
    """Return (cloud_cover_0_1, wind_kts, wave_height_m) approximate Indian Ocean prior.

    Clearly tagged CLIMATOLOGY_PRIOR — replaced by live INSAT-3DR / INCOIS feeds in trial.
    """
    is_sw_monsoon = month in (6, 7, 8, 9)
    is_ne_monsoon = month in (10, 11, 12)
    is_arabian = lon < 77.5
    is_bay_or_andaman = lon >= 77.5

    if is_sw_monsoon:
        if is_arabian:
            return (0.78, 22.0, 2.8)
        return (0.72, 18.0, 2.2)
    if is_ne_monsoon:
        if is_bay_or_andaman:
            return (0.58 if lat < 15.0 else 0.42, 15.0, 1.6)
        return (0.28, 11.0, 1.1)
    # Pre-monsoon / inter-monsoon
    return (0.32, 10.0, 1.0)


def assess_environment(
    lat: float,
    lon: float,
    *,
    month: int = 12,
    cloud_cover_override: float | None = None,
    wind_kts_override: float | None = None,
    wave_height_m_override: float | None = None,
    current_kts: float = 1.2,
) -> dict[str, Any]:
    """Compute cloud-gating decision, clutter-adjusted CFAR z, and drift-speed bound.

    Returns:
        dict with:
          - source: "CLIMATOLOGY_PRIOR" | "LIVE_OVERRIDE"
          - insat_cloud_cover: float [0, 1]
          - optical_liss4_status: "OK" | "CLOUD_BLOCKED"
          - wind_kts: float
          - wave_height_m: float
          - suggested_cfar_z: float (raises threshold in high sea-state clutter)
          - effective_max_speed_kts: float (vessel cruise bound + surface current)
          - note: concise human-readable evidence string
    """
    base_cloud, base_wind, base_wave = _seasonal_monsoon_prior(lat, lon, month)
    is_override = any(v is not None for v in (cloud_cover_override, wind_kts_override, wave_height_m_override))

    cloud = max(0.0, min(1.0, base_cloud if cloud_cover_override is None else float(cloud_cover_override)))
    wind_kts = max(0.0, base_wind if wind_kts_override is None else float(wind_kts_override))
    wave_m = max(0.0, base_wave if wave_height_m_override is None else float(wave_height_m_override))

    # Gate LISS-4 optical tasking BEFORE spending satellite slew/downlink budget
    optical_status = "CLOUD_BLOCKED" if cloud >= 0.55 else "OK"

    # Raise CA-CFAR z threshold smoothly in rough sea-state to suppress wave-crest FAs
    clutter_bump = 0.0
    if wave_m > 1.5:
        clutter_bump += min(1.0, (wave_m - 1.5) * 0.45)
    if wind_kts > 16.0:
        clutter_bump += min(0.6, (wind_kts - 16.0) * 0.05)
    suggested_z = round(5.5 + clutter_bump, 2)

    # Effective drift bound adds conservative surface-current leeway (capped sensibly)
    eff_speed = round(14.0 + min(3.5, max(0.0, float(current_kts))) * math.cos(0.0), 1)

    source = "LIVE_OVERRIDE" if is_override else "CLIMATOLOGY_PRIOR"
    note = (
        f"Env ({source}): cloud={cloud:.0%} -> LISS-4 {optical_status}; "
        f"wind={wind_kts:.0f} kts, wave={wave_m:.1f} m -> CFAR z={suggested_z:.2f}"
    )

    return {
        "source": source,
        "insat_cloud_cover": round(cloud, 2),
        "optical_liss4_status": optical_status,
        "wind_kts": round(wind_kts, 1),
        "wave_height_m": round(wave_m, 1),
        "suggested_cfar_z": suggested_z,
        "effective_max_speed_kts": eff_speed,
        "sovereign_feed_target": "INSAT-3DR (MOSDAC) + INCOIS/IMD sea-state",
        "note": note,
    }
