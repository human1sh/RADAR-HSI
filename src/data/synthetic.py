from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
from rasterio.transform import Affine, from_origin


DEFAULT_OCM3_WAVELENGTHS_NM = np.array(
    [412.0, 443.0, 490.0, 510.0, 555.0, 566.0, 620.0, 670.0, 681.0, 710.0, 780.0, 870.0, 1010.0],
    dtype=np.float32,
)


@dataclass
class MaritimeSceneData:
    """Co-registered multi-sensor ISRO EOS-04 SAR + EOS-06 OCM-3 maritime scene bundle."""

    aoi_name: str
    utm_epsg: int
    sar_hh_db: np.ndarray
    sar_hv_db: np.ndarray
    sar_transform: Affine
    ocean_mask_sar: np.ndarray
    split_map_sar: np.ndarray
    ocm_rrs: np.ndarray
    ocm_wavelengths_nm: np.ndarray
    ocm_chl: np.ndarray
    ocm_tsm: np.ndarray
    ocm_transform: Affine
    ocean_mask_ocm: np.ndarray
    split_map_ocm: np.ndarray
    sar_gsd_m: float = 20.0
    ocm_gsd_m: float = 360.0
    metadata: Dict[str, Any] = field(default_factory=dict)


def build_macro_block_splits(
    ocean_mask: np.ndarray,
    n_blocks: int = 5,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> np.ndarray:
    """
    Partition an ocean raster into an n_blocks x n_blocks spatial grid and assign
    non-empty ocean blocks to train (1), val (2), or test (3) with zero overlap.
    """
    h, w = ocean_mask.shape
    split_map = np.zeros((h, w), dtype=np.int32)
    row_edges = np.linspace(0, h, n_blocks + 1, dtype=int)
    col_edges = np.linspace(0, w, n_blocks + 1, dtype=int)

    valid_blocks = []
    for br in range(n_blocks):
        for bc in range(n_blocks):
            r0, r1 = row_edges[br], row_edges[br + 1]
            c0, c1 = col_edges[bc], col_edges[bc + 1]
            if ocean_mask[r0:r1, c0:c1].any():
                valid_blocks.append((bc, br, r0, r1, c0, c1))

    if not valid_blocks:
        return split_map

    # Stratify along coastal-to-offshore column order (shuffle rows within each column)
    # so train, val, and test each span coastal turbid and open-ocean regimes with zero block overlap.
    rng = np.random.default_rng(seed)
    by_col: Dict[int, list] = {}
    for blk in valid_blocks:
        by_col.setdefault(blk[0], []).append(blk)
    ordered_blocks = []
    for bc in sorted(by_col.keys()):
        col_blks = by_col[bc]
        perm = rng.permutation(len(col_blks))
        ordered_blocks.extend(col_blks[i] for i in perm)

    pattern = [1, 1, 2, 1, 3]  # 60% train, 20% val, 20% test
    for idx_pos, (_, _, r0, r1, c0, c1) in enumerate(ordered_blocks):
        code = pattern[idx_pos % len(pattern)]
        blk_mask = ocean_mask[r0:r1, c0:c1]
        split_map[r0:r1, c0:c1][blk_mask] = code

    return split_map


def make_synthetic_maritime_scene(
    aoi_name: str = "synthetic_mumbai",
    h_ocm: int = 40,
    w_ocm: int = 40,
    scale_factor: int = 6,
    n_bands: int = 13,
    seed: int = 42,
) -> MaritimeSceneData:
    """
    Generate a physically motivated synthetic EOS-04 Dual-Pol SAR + EOS-06 OCM-3 scene
    with coastline, bright dual-pol ships, dark oil slick, low-wind Bragg patch,
    chlorophyll bloom, turbid coastal plume, and ground-truth CHL/TSM maps.
    """
    rng = np.random.default_rng(seed)
    sar_gsd_m = 20.0
    ocm_gsd_m = sar_gsd_m * scale_factor
    h_sar = h_ocm * scale_factor
    w_sar = w_ocm * scale_factor

    utm_epsg = 32643
    origin_x, origin_y = 200000.0, 2140000.0
    sar_transform = from_origin(origin_x, origin_y, sar_gsd_m, sar_gsd_m)
    ocm_transform = from_origin(origin_x, origin_y, ocm_gsd_m, ocm_gsd_m)

    # 1. Coastline on the eastern margin (last ~18% of columns)
    yy_sar, xx_sar = np.mgrid[0:h_sar, 0:w_sar]
    coast_col = int(0.82 * w_sar) + (6.0 * np.sin(yy_sar / 25.0)).astype(int)
    land_mask_sar = xx_sar >= coast_col
    ocean_mask_sar = ~land_mask_sar

    yy_ocm, xx_ocm = np.mgrid[0:h_ocm, 0:w_ocm]
    coast_col_ocm = int(0.82 * w_ocm) + (1.0 * np.sin(yy_ocm / 4.0)).astype(int)
    ocean_mask_ocm = xx_ocm < coast_col_ocm

    # 2. Dual-Pol SAR background ocean (-14 dB HH, -22 dB HV) + speckle
    speckle_hh = rng.gamma(shape=4.0, scale=0.25, size=(h_sar, w_sar)).astype(np.float32)
    speckle_hv = rng.gamma(shape=4.0, scale=0.25, size=(h_sar, w_sar)).astype(np.float32)
    hh_db = -14.0 + 10.0 * np.log10(np.clip(speckle_hh, 0.05, 5.0))
    hv_db = -22.5 + 10.0 * np.log10(np.clip(speckle_hv, 0.05, 5.0))

    # Land backscatter is brighter
    hh_db[land_mask_sar] = -6.5 + rng.normal(0.0, 1.5, size=land_mask_sar.sum())
    hv_db[land_mask_sar] = -13.0 + rng.normal(0.0, 1.5, size=land_mask_sar.sum())

    # 3. Inject dark oil slick (sharp -5.5 dB drop inside moderate-wind ocean)
    slick_r, slick_c = int(0.32 * h_sar), int(0.30 * w_sar)
    dist_slick = ((yy_sar - slick_r) / 10.0) ** 2 + ((xx_sar - slick_c) / 18.0) ** 2
    slick_mask = (dist_slick <= 1.0) & ocean_mask_sar
    hh_db[slick_mask] -= 5.8
    hv_db[slick_mask] -= 2.5

    # 4. Inject calm low-wind Bragg lookalike patch (broad gradual drop down to -21 dB)
    calm_r, calm_c = int(0.70 * h_sar), int(0.26 * w_sar)
    dist_calm = np.sqrt(((yy_sar - calm_r) / 18.0) ** 2 + ((xx_sar - calm_c) / 22.0) ** 2)
    calm_drop = 6.5 * np.exp(-0.8 * (dist_calm ** 2))
    hh_db[ocean_mask_sar] -= calm_drop[ocean_mask_sar]

    # 5. Inject 12 dual-pol ships across valid ocean
    gt_vessels = []
    ship_centers = [
        (int(0.18 * h_sar), int(0.18 * w_sar)),
        (int(0.24 * h_sar), int(0.55 * w_sar)),
        (int(0.42 * h_sar), int(0.22 * w_sar)),
        (int(0.45 * h_sar), int(0.60 * w_sar)),
        (int(0.55 * h_sar), int(0.45 * w_sar)),
        (int(0.62 * h_sar), int(0.65 * w_sar)),
        (int(0.76 * h_sar), int(0.52 * w_sar)),
        (int(0.84 * h_sar), int(0.20 * w_sar)),
        (int(0.88 * h_sar), int(0.62 * w_sar)),
        (int(0.14 * h_sar), int(0.68 * w_sar)),
        (int(0.35 * h_sar), int(0.70 * w_sar)),
        (int(0.66 * h_sar), int(0.14 * w_sar)),
    ]
    for sr, sc in ship_centers:
        if 4 <= sr < h_sar - 4 and 4 <= sc < coast_col.min() - 4:
            hh_db[sr - 1 : sr + 2, sc - 2 : sc + 3] = 2.5 + rng.normal(0.0, 0.8, (3, 5))
            hv_db[sr - 1 : sr + 2, sc - 2 : sc + 3] = -5.5 + rng.normal(0.0, 0.8, (3, 5))
            gt_vessels.append((sr, sc))

    # 6. Build 13-band OCM-3 R_rs cube via linear mixing of 4 physical endmembers
    wavelengths = DEFAULT_OCM3_WAVELENGTHS_NM[:n_bands].copy()
    w_norm = (wavelengths - 412.0) / max(1.0, float(wavelengths[-1] - 412.0))

    # Endmembers: Clear Water, Chlorophyll Bloom (443 abs + 681 FLH peak), Turbid Sediment (566-620 peak), Surface Film
    em_clear = 0.012 * np.exp(-3.2 * w_norm) + 0.0005
    em_chl = 0.004 * np.exp(-1.5 * w_norm) + 0.0035 * np.exp(-((wavelengths - 555.0) / 35.0) ** 2)
    # Add chlorophyll fluorescence peak around 681 nm and absorption dip near 443 & 670 nm
    em_chl += 0.0022 * np.exp(-((wavelengths - 681.0) / 10.0) ** 2)
    em_chl -= 0.0018 * np.exp(-((wavelengths - 443.0) / 15.0) ** 2)
    em_chl = np.clip(em_chl, 0.0002, 0.05)

    em_tsm = 0.003 + 0.014 * np.exp(-((wavelengths - 600.0) / 85.0) ** 2)
    em_film = 0.006 + 0.003 * w_norm + 0.002 * np.exp(-((wavelengths - 710.0) / 45.0) ** 2)
    E = np.stack([em_clear, em_chl, em_tsm, em_film], axis=0).astype(np.float32)  # (4, C)

    # Spatial abundance fields on OCM grid
    a_tsm = np.exp(-((xx_ocm - coast_col_ocm) / 7.5) ** 2) * 0.75
    bloom_r, bloom_c = int(0.55 * h_ocm), int(0.45 * w_ocm)
    a_chl = 0.65 * np.exp(-(((yy_ocm - bloom_r) / 9.0) ** 2 + ((xx_ocm - bloom_c) / 9.0) ** 2))

    # Film abundance localized at slick_r // scale_factor, slick_c // scale_factor
    sr_ocm, sc_ocm = slick_r // scale_factor, slick_c // scale_factor
    a_film = 0.70 * np.exp(-(((yy_ocm - sr_ocm) / 2.2) ** 2 + ((xx_ocm - sc_ocm) / 3.0) ** 2))

    a_clear = np.clip(1.0 - (a_chl + a_tsm + a_film), 0.05, 1.0)
    abund = np.stack([a_clear, a_chl, a_tsm, a_film], axis=0)
    abund = abund / np.sum(abund, axis=0, keepdims=True)  # (4, H_ocm, W_ocm)

    ocm_rrs = np.einsum("ec,ehw->chw", E, abund).astype(np.float32)
    ocm_rrs += rng.normal(0.0, 1.5e-4, size=ocm_rrs.shape).astype(np.float32)
    ocm_rrs = np.clip(ocm_rrs, 1e-4, 0.2)
    ocm_rrs[:, ~ocean_mask_ocm] = np.nan

    # Matching physical CHL (mg/m^3) & TSM (g/m^3) ground truth
    ocm_chl = (0.4 + 12.0 * abund[1] + rng.normal(0.0, 0.15, (h_ocm, w_ocm))).astype(np.float32)
    ocm_tsm = (0.8 + 25.0 * abund[2] + rng.normal(0.0, 0.25, (h_ocm, w_ocm))).astype(np.float32)
    ocm_chl = np.clip(ocm_chl, 0.05, 50.0)
    ocm_tsm = np.clip(ocm_tsm, 0.10, 80.0)
    ocm_chl[~ocean_mask_ocm] = np.nan
    ocm_tsm[~ocean_mask_ocm] = np.nan

    split_map_ocm = build_macro_block_splits(ocean_mask_ocm, n_blocks=5, seed=seed)
    split_map_sar = np.repeat(np.repeat(split_map_ocm, scale_factor, axis=0), scale_factor, axis=1)
    split_map_sar[~ocean_mask_sar] = 0

    return MaritimeSceneData(
        aoi_name=aoi_name,
        utm_epsg=utm_epsg,
        sar_hh_db=hh_db.astype(np.float32),
        sar_hv_db=hv_db.astype(np.float32),
        sar_transform=sar_transform,
        ocean_mask_sar=ocean_mask_sar,
        split_map_sar=split_map_sar,
        ocm_rrs=ocm_rrs,
        ocm_wavelengths_nm=wavelengths,
        ocm_chl=ocm_chl,
        ocm_tsm=ocm_tsm,
        ocm_transform=ocm_transform,
        ocean_mask_ocm=ocean_mask_ocm,
        split_map_ocm=split_map_ocm,
        sar_gsd_m=sar_gsd_m,
        ocm_gsd_m=ocm_gsd_m,
        metadata={
            "synthetic": True,
            "gt_vessels_rc": gt_vessels,
            "slick_rc": (slick_r, slick_c),
            "calm_rc": (calm_r, calm_c),
        },
    )
