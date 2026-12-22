"""Shared maritime scene container and leak-free spatial macro-block splitter."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np
from rasterio.transform import Affine

DEFAULT_OCM3_WAVELENGTHS_NM = np.array(
    [412.0, 443.0, 490.0, 510.0, 555.0, 566.0, 620.0, 670.0, 681.0, 710.0, 780.0, 870.0, 1010.0],
    dtype=np.float32,
)


@dataclass
class MaritimeSceneData:
    """Co-registered multi-sensor maritime scene bundle (real SAR + optional auxiliary rasters)."""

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
    """Partition an ocean raster into n_blocks x n_blocks non-overlapping spatial blocks (1=train, 2=val, 3=test)."""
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
