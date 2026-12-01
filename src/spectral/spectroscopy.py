from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.spatial import ConvexHull
from scipy.ndimage import uniform_filter


def adaptive_local_destripe(cube: np.ndarray, window: int = 31, stripe_threshold: float = 0.02) -> np.ndarray:
    """
    Spatially adaptive moving-window column moment matching (W = window).
    Destripes pushbroom cross-track stripes relative to the local horizontal neighborhood
    rather than global scene statistics, preserving natural coastal/plume gradients.
    Input shape: (C, H, W).
    """
    C, H, W = cube.shape
    out = cube.copy().astype(np.float32)
    half_w = max(3, window // 2)

    for b in range(C):
        band = out[b]
        valid = np.isfinite(band)
        if not valid.any():
            continue
        col_valid = np.any(valid, axis=0)
        col_means = np.zeros(W, dtype=np.float64)
        col_stds = np.ones(W, dtype=np.float64)
        for c in range(W):
            if col_valid[c]:
                vals = band[valid[:, c], c]
                col_means[c] = float(np.mean(vals))
                col_stds[c] = max(float(np.std(vals)), 1e-6)

        for c in range(W):
            if not col_valid[c]:
                continue
            c0, c1 = max(0, c - half_w), min(W, c + half_w + 1)
            nbr_mask = col_valid[c0:c1]
            if np.sum(nbr_mask) < 3:
                continue
            loc_mean = float(np.median(col_means[c0:c1][nbr_mask]))
            loc_std = float(np.median(col_stds[c0:c1][nbr_mask]))
            rel_dev = abs(col_means[c] - loc_mean) / (abs(loc_mean) + 1e-6)
            if rel_dev > stripe_threshold:
                v = valid[:, c]
                band[v, c] = ((band[v, c] - col_means[c]) * (loc_std / col_stds[c]) + loc_mean)

        out[b] = np.where(valid, np.maximum(band, 0.0), np.nan)
    return out


def continuum_removal_1d(spectrum: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
    """
    Compute upper-convex-hull continuum removal R_cr = R / R_hull for a single 1D spectrum.
    Returns values in (0, 1], where 1 - R_cr gives absorption band depth.
    """
    n = len(spectrum)
    if n < 3 or not np.all(np.isfinite(spectrum)):
        return np.ones(n, dtype=np.float32)

    # Construct upper hull over (wavelength, reflectance) points
    pts = np.column_stack([wavelengths.astype(np.float64), spectrum.astype(np.float64)])
    # Mirror trick or direct Andrew's monotone chain for upper hull
    upper: list[int] = []
    for i in range(n):
        while len(upper) >= 2:
            p1 = pts[upper[-2]]
            p2 = pts[upper[-1]]
            p3 = pts[i]
            # Cross product > 0 means p2 is strictly below segment p1-p3 -> pop p2
            cross = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
            if cross >= 0:
                upper.pop()
            else:
                break
        upper.append(i)

    hull_w = pts[upper, 0]
    hull_r = pts[upper, 1]
    continuum = np.interp(wavelengths.astype(np.float64), hull_w, hull_r)
    cr = np.divide(spectrum, continuum, out=np.ones(n, dtype=np.float64), where=continuum > 1e-8)
    return np.clip(cr, 0.0, 1.0).astype(np.float32)


def compute_continuum_removed_cube(
    rrs_cube: np.ndarray,
    wavelengths: np.ndarray,
    ocean_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply continuum removal across all valid ocean pixels in (C, H, W).
    Returns:
      - cr_cube: (C, H, W) continuum-removed reflectance
      - max_depth_map: (H, W) maximum absorption depth (1 - min(R_cr))
      - band_center_nm: (H, W) wavelength of deepest absorption feature
    """
    C, H, W = rrs_cube.shape
    cr_cube = np.full((C, H, W), np.nan, dtype=np.float32)
    max_depth = np.full((H, W), np.nan, dtype=np.float32)
    band_center = np.full((H, W), np.nan, dtype=np.float32)

    valid_coords = np.argwhere(ocean_mask & np.all(np.isfinite(rrs_cube), axis=0))
    for r, c in valid_coords:
        spec = rrs_cube[:, r, c]
        cr = continuum_removal_1d(spec, wavelengths)
        cr_cube[:, r, c] = cr
        depths = 1.0 - cr
        idx_max = int(np.argmax(depths))
        max_depth[r, c] = float(depths[idx_max])
        band_center[r, c] = float(wavelengths[idx_max])

    return cr_cube, max_depth, band_center


def _nearest_band(rrs_cube: np.ndarray, wavelengths: np.ndarray, target_nm: float) -> Tuple[np.ndarray, float]:
    idx = int(np.argmin(np.abs(wavelengths - target_nm)))
    return rrs_cube[idx], float(wavelengths[idx])


def compute_marine_spectral_indices(
    rrs_cube: np.ndarray,
    wavelengths: np.ndarray,
    ocean_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute physical coastal/ocean-color spectral indices from OCM-3 R_rs(lambda):
      - flh: Fluorescence Line Height around 681 nm relative to 670/710 baseline
      - trichodesmium_idx: 566 nm bloom peak above 555/620 baseline
      - turbidity_ratio: 620 nm / 555 nm suspended sediment & coastal turbidity ratio
      - oc4_log_ratio: max(Rrs(443,490,510)) / Rrs(555) blue-green chlorophyll ratio
    """
    b443, _ = _nearest_band(rrs_cube, wavelengths, 443.0)
    b490, _ = _nearest_band(rrs_cube, wavelengths, 490.0)
    b510, _ = _nearest_band(rrs_cube, wavelengths, 510.0)
    b555, _ = _nearest_band(rrs_cube, wavelengths, 555.0)
    b566, w566 = _nearest_band(rrs_cube, wavelengths, 566.0)
    b620, w620 = _nearest_band(rrs_cube, wavelengths, 620.0)
    b670, w670 = _nearest_band(rrs_cube, wavelengths, 670.0)
    b681, w681 = _nearest_band(rrs_cube, wavelengths, 681.0)
    b710, w710 = _nearest_band(rrs_cube, wavelengths, 710.0)

    eps = 1e-6
    # FLH = R(681) - [R(670) + (R(710) - R(670)) * (681 - 670) / (710 - 670)]
    denom_flh = max(eps, w710 - w670)
    baseline_681 = b670 + (b710 - b670) * ((w681 - w670) / denom_flh)
    flh = np.where(ocean_mask, b681 - baseline_681, np.nan).astype(np.float32)

    # Trichodesmium 566 nm peak over 555-620 baseline
    denom_tri = max(eps, w620 - 555.0)
    base_566 = b555 + (b620 - b555) * ((w566 - 555.0) / denom_tri)
    tricho = np.where(ocean_mask, b566 - base_566, np.nan).astype(np.float32)

    turbidity = np.where(ocean_mask, b620 / np.maximum(b555, 1e-4), np.nan).astype(np.float32)

    blue_max = np.maximum(np.maximum(b443, b490), b510)
    oc4_ratio = np.where(
        ocean_mask,
        np.log10(np.clip(blue_max / np.maximum(b555, 1e-4), 1e-2, 100.0)),
        np.nan,
    ).astype(np.float32)

    return {
        "flh": flh,
        "trichodesmium_idx": tricho,
        "turbidity_ratio": turbidity,
        "oc4_log_ratio": oc4_ratio,
    }
