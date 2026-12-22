from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import netCDF4 as nc
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window, from_bounds
from scipy.ndimage import binary_erosion

from src.data.scene_schema import DEFAULT_OCM3_WAVELENGTHS_NM, MaritimeSceneData, build_macro_block_splits


def parse_sar_calibration_constants(xml_path: Path) -> Dict[str, float]:
    """Parse HH and HV CalibrationConstant (dB) from EOS-04 product.xml."""
    constants = {"HH": 69.261856, "HV": 69.261856}
    if not xml_path.exists():
        return constants
    try:
        root = ET.parse(xml_path).getroot()
        for elem in root.iter("CalibrationConstant"):
            pol = (elem.attrib.get("pol") or "").upper()
            if pol in constants and elem.text:
                constants[pol] = float(elem.text.strip())
    except Exception:
        pass
    return constants


def parse_ocm_wavelength_nm(long_name: str, fallback_idx: int) -> float:
    """Extract central wavelength in nm from OCM-3 NetCDF variable long_name."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*nm", long_name or "", re.IGNORECASE)
    if m:
        return float(m.group(1))
    if fallback_idx < len(DEFAULT_OCM3_WAVELENGTHS_NM):
        return float(DEFAULT_OCM3_WAVELENGTHS_NM[fallback_idx])
    return 555.0


def _locate_granule_subdir(role_dir: Path) -> Path:
    if not role_dir.exists():
        raise FileNotFoundError(f"Missing extracted granule directory: {role_dir}")
    subdirs = [p for p in role_dir.iterdir() if p.is_dir()]
    return subdirs[0] if subdirs else role_dir


def _reproject_nc_variable_to_utm(
    nc_path: Path,
    var_names: List[str],
    bbox: Tuple[float, float, float, float],
    utm_epsg: int,
    dst_shape: Tuple[int, int],
    dst_transform: Affine,
    min_val: float,
    max_val: float,
    clamp_neg_to: Optional[float] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Slice a lat/lon CF-1.7 NetCDF variable over buffered AOI bbox and reproject
    via bilinear resampling onto the target UTM grid.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    pad = 0.15
    with nc.Dataset(nc_path, "r") as ds:
        lat = np.asarray(ds["latitude"][:], dtype=np.float64)
        lon = np.asarray(ds["longitude"][:], dtype=np.float64)

        lat_asc = bool(lat[1] > lat[0])
        lat_mask = (lat >= min_lat - pad) & (lat <= max_lat + pad)
        lon_mask = (lon >= min_lon - pad) & (lon <= max_lon + pad)
        if not lat_mask.any() or not lon_mask.any():
            raise ValueError(f"AOI bbox {bbox} falls outside NetCDF domain {nc_path}")

        r_idx = np.where(lat_mask)[0]
        c_idx = np.where(lon_mask)[0]
        r0, r1 = int(r_idx[0]), int(r_idx[-1]) + 1
        c0, c1 = int(c_idx[0]), int(c_idx[-1]) + 1

        lat_sub = lat[r0:r1]
        lon_sub = lon[c0:c1]
        if lat_asc:
            lat_sub = lat_sub[::-1]

        d_lat = abs(float(np.median(np.diff(lat))))
        d_lon = abs(float(np.median(np.diff(lon))))
        src_transform = from_origin(float(lon_sub[0]) - d_lon / 2.0, float(lat_sub[0]) + d_lat / 2.0, d_lon, d_lat)

        out_bands = []
        long_names = []
        H_dst, W_dst = dst_shape

        for vn in var_names:
            var = ds[vn]
            long_names.append(str(getattr(var, "long_name", vn)))
            arr = np.ma.filled(var[r0:r1, c0:c1], np.nan).astype(np.float32)
            if lat_asc:
                arr = arr[::-1, :]
            arr[(arr <= -900.0) | (arr < min_val) | (arr > max_val)] = np.nan
            if clamp_neg_to is not None:
                arr = np.where(np.isfinite(arr) & (arr < clamp_neg_to), clamp_neg_to, arr)

            dst = np.full((H_dst, W_dst), np.nan, dtype=np.float32)
            reproject(
                source=arr,
                destination=dst,
                src_transform=src_transform,
                src_crs="EPSG:4326",
                dst_transform=dst_transform,
                dst_crs=f"EPSG:{utm_epsg}",
                resampling=Resampling.bilinear,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )
            out_bands.append(dst)

    return np.stack(out_bands, axis=0).astype(np.float32), long_names


def _read_sar_band_to_utm(
    tif_path: Path,
    k_db: float,
    utm_epsg: int,
    dst_shape: Tuple[int, int],
    dst_transform: Affine,
    utm_bounds: Tuple[float, float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Memory-safe windowed read of an EOS-04 SAR GeoTIFF over AOI UTM bounds,
    reprojected to dst_shape/dst_transform and calibrated to sigma0_dB.
    """
    H_dst, W_dst = dst_shape
    x_min, y_min, x_max, y_max = utm_bounds
    pad_m = 500.0

    with rasterio.open(tif_path) as src:
        win = from_bounds(x_min - pad_m, y_min - pad_m, x_max + pad_m, y_max + pad_m, src.transform)
        win = win.round_offsets().round_lengths()
        col_off = max(0, int(win.col_off))
        row_off = max(0, int(win.row_off))
        col_end = min(src.width, int(win.col_off + win.width))
        row_end = min(src.height, int(win.row_off + win.height))
        if col_end <= col_off or row_end <= row_off:
            raise ValueError(f"AOI UTM bounds {utm_bounds} do not overlap SAR raster {tif_path}")

        clipped_win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
        src_arr = src.read(1, window=clipped_win).astype(np.float32)
        win_transform = src.window_transform(clipped_win)
        src_crs = src.crs

    dst_dn = np.zeros((H_dst, W_dst), dtype=np.float32)
    reproject(
        source=src_arr,
        destination=dst_dn,
        src_transform=win_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=f"EPSG:{utm_epsg}",
        resampling=Resampling.bilinear,
        src_nodata=0.0,
        dst_nodata=0.0,
    )
    valid = dst_dn > 1.0
    sigma_db = np.where(valid, 20.0 * np.log10(np.maximum(dst_dn, 1.0)) - k_db, -45.0).astype(np.float32)
    return sigma_db, valid


def load_real_maritime_scene(
    cfg: Dict[str, Any],
    aoi_name: str,
    force_reprocess: bool = False,
) -> MaritimeSceneData:
    """
    Load and co-register real ISRO EOS-04 Dual-Pol SAR (HH/HV) and EOS-06 OCM-3
    (10-band R_rs + L2C-CHL + L2C-TSM) onto a common UTM grid with leak-free
    5x5 spatial macro-block splits. Caches result in data/processed/{aoi_name}/.
    """
    root = Path(cfg["_project_root"])
    proc_dir = root / cfg["paths"]["data_processed"] / aoi_name
    cache_npz = proc_dir / "scene.npz"
    manifest_path = proc_dir / "manifest.json"
    aoi_cfg = cfg["aois"][aoi_name]

    if cache_npz.exists() and manifest_path.exists() and not force_reprocess:
        z = np.load(cache_npz)
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        return MaritimeSceneData(
            aoi_name=aoi_name,
            utm_epsg=int(meta["utm_epsg"]),
            sar_hh_db=z["sar_hh_db"],
            sar_hv_db=z["sar_hv_db"],
            sar_transform=Affine(*meta["sar_transform"]),
            ocean_mask_sar=z["ocean_mask_sar"],
            split_map_sar=z["split_map_sar"],
            ocm_rrs=z["ocm_rrs"],
            ocm_wavelengths_nm=z["ocm_wavelengths_nm"],
            ocm_chl=z["ocm_chl"],
            ocm_tsm=z["ocm_tsm"],
            ocm_transform=Affine(*meta["ocm_transform"]),
            ocean_mask_ocm=z["ocean_mask_ocm"],
            split_map_ocm=z["split_map_ocm"],
            sar_gsd_m=float(meta["sar_gsd_m"]),
            ocm_gsd_m=float(meta["ocm_gsd_m"]),
            metadata=meta,
        )

    raw_dir = root / cfg["paths"]["data_raw"] / aoi_name
    sar_dir = _locate_granule_subdir(raw_dir / "sar")
    rrs_dir = _locate_granule_subdir(raw_dir / "ocm_rrs")
    chl_dir = _locate_granule_subdir(raw_dir / "ocm_chl")
    tsm_dir = _locate_granule_subdir(raw_dir / "ocm_tsm")

    bbox = tuple(float(x) for x in aoi_cfg["bbox"])
    utm_epsg = int(aoi_cfg["utm_epsg"])
    gcfg = cfg["grid"]
    sar_gsd_m = float(gcfg["sar_gsd_m"])
    ocm_gsd_m = float(gcfg["ocm_gsd_m"])
    scale_factor = max(1, int(round(ocm_gsd_m / sar_gsd_m)))
    ocm_gsd_m = sar_gsd_m * scale_factor

    # Project 4 WGS84 corners to UTM to construct aligned coarse/fine grid
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    xs, ys = tr.transform(
        [bbox[0], bbox[2], bbox[0], bbox[2]],
        [bbox[1], bbox[1], bbox[3], bbox[3]],
    )
    x_min, x_max = float(min(xs)), float(max(xs))
    y_min, y_max = float(min(ys)), float(max(ys))

    W_ocm = max(16, int(np.floor((x_max - x_min) / ocm_gsd_m)))
    H_ocm = max(16, int(np.floor((y_max - y_min) / ocm_gsd_m)))
    W_sar = W_ocm * scale_factor
    H_sar = H_ocm * scale_factor

    x_end = x_min + W_ocm * ocm_gsd_m
    y_bot = y_max - H_ocm * ocm_gsd_m
    utm_bounds = (x_min, y_bot, x_end, y_max)

    ocm_transform = from_origin(x_min, y_max, ocm_gsd_m, ocm_gsd_m)
    sar_transform = from_origin(x_min, y_max, sar_gsd_m, sar_gsd_m)

    # 1. Calibrate & reproject EOS-04 SAR HH and HV
    k_consts = parse_sar_calibration_constants(sar_dir / "product.xml")
    sar_hh_db, valid_hh = _read_sar_band_to_utm(
        sar_dir / "scene_HH" / "imagery_HH.tif", k_consts["HH"], utm_epsg, (H_sar, W_sar), sar_transform, utm_bounds
    )
    sar_hv_db, valid_hv = _read_sar_band_to_utm(
        sar_dir / "scene_HV" / "imagery_HV.tif", k_consts["HV"], utm_epsg, (H_sar, W_sar), sar_transform, utm_bounds
    )
    sar_valid = valid_hh & valid_hv

    # 2. Reproject EOS-06 OCM-3 RRS, CHL, and TSM onto UTM OCM grid
    rrs_nc = rrs_dir / "BAND.nc"
    with nc.Dataset(rrs_nc, "r") as ds:
        rrs_vars = sorted([k for k in ds.variables if k.startswith("RRS")])
    ocm_rrs, long_names = _reproject_nc_variable_to_utm(
        rrs_nc, rrs_vars, bbox, utm_epsg, (H_ocm, W_ocm), ocm_transform, min_val=-0.005, max_val=0.20, clamp_neg_to=1e-5
    )
    wavelengths_nm = np.array(
        [parse_ocm_wavelength_nm(ln, idx) for idx, ln in enumerate(long_names)], dtype=np.float32
    )

    chl_arr, _ = _reproject_nc_variable_to_utm(
        chl_dir / "BAND.nc", ["CL-a"], bbox, utm_epsg, (H_ocm, W_ocm), ocm_transform, min_val=0.0, max_val=200.0
    )
    tsm_arr, _ = _reproject_nc_variable_to_utm(
        tsm_dir / "BAND.nc", ["TSM"], bbox, utm_epsg, (H_ocm, W_ocm), ocm_transform, min_val=0.0, max_val=500.0
    )
    ocm_chl = chl_arr[0]
    ocm_tsm = tsm_arr[0]

    # 3. Build joint ocean masks + coastal buffer erosion on SAR grid
    # Note: NRSC L2C-TSM is only populated in turbid coastal waters (> 2 mg/L), so do not
    # require finite TSM for open-ocean shipping lanes; use RRS + CHL + SAR overlap.
    sar_any_in_ocm = sar_valid.reshape(H_ocm, scale_factor, W_ocm, scale_factor).mean(axis=(1, 3)) > 0.5
    ocean_mask_ocm = (
        np.all(np.isfinite(ocm_rrs), axis=0)
        & np.isfinite(ocm_chl)
        & sar_any_in_ocm
    )

    ocean_up = np.repeat(np.repeat(ocean_mask_ocm, scale_factor, axis=0), scale_factor, axis=1)
    coast_px = max(1, int(round(float(gcfg.get("coast_buffer_m", 300.0)) / sar_gsd_m)))
    ocean_mask_sar = binary_erosion(ocean_up & sar_valid, iterations=coast_px)

    # 4. Leak-free 5x5 spatial macro-block splits
    n_blocks = int(gcfg.get("macro_blocks_n", 5))
    sr_cfg = gcfg.get("split_ratios", {})
    seed = int(cfg["project"].get("seed", 42))
    split_map_ocm = build_macro_block_splits(
        ocean_mask_ocm,
        n_blocks=n_blocks,
        train_ratio=float(sr_cfg.get("train", 0.60)),
        val_ratio=float(sr_cfg.get("val", 0.20)),
        seed=seed,
    )
    split_map_sar = np.repeat(np.repeat(split_map_ocm, scale_factor, axis=0), scale_factor, axis=1)
    split_map_sar[~ocean_mask_sar] = 0

    meta = {
        "aoi_name": aoi_name,
        "label": aoi_cfg.get("label", aoi_name),
        "bbox": list(bbox),
        "utm_epsg": utm_epsg,
        "sar_gsd_m": sar_gsd_m,
        "ocm_gsd_m": ocm_gsd_m,
        "scale_factor": scale_factor,
        "sar_shape": [H_sar, W_sar],
        "ocm_shape": [H_ocm, W_ocm],
        "sar_transform": list(sar_transform)[:6],
        "ocm_transform": list(ocm_transform)[:6],
        "k_hh_db": k_consts["HH"],
        "k_hv_db": k_consts["HV"],
        "n_ocm_bands": int(len(wavelengths_nm)),
        "ocm_wavelengths_nm": wavelengths_nm.tolist(),
        "valid_ocean_ocm_px": int(ocean_mask_ocm.sum()),
        "valid_ocean_ocm_pct": round(float(ocean_mask_ocm.mean() * 100.0), 2),
        "valid_ocean_sar_px": int(ocean_mask_sar.sum()),
        "valid_ocean_sar_pct": round(float(ocean_mask_sar.mean() * 100.0), 2),
        "ocean_area_km2": round(float(ocean_mask_sar.sum() * (sar_gsd_m ** 2) / 1e6), 2),
        "synthetic": False,
    }

    proc_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_npz,
        sar_hh_db=sar_hh_db,
        sar_hv_db=sar_hv_db,
        ocean_mask_sar=ocean_mask_sar,
        split_map_sar=split_map_sar,
        ocm_rrs=ocm_rrs,
        ocm_wavelengths_nm=wavelengths_nm,
        ocm_chl=ocm_chl,
        ocm_tsm=ocm_tsm,
        ocean_mask_ocm=ocean_mask_ocm,
        split_map_ocm=split_map_ocm,
    )
    manifest_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return MaritimeSceneData(
        aoi_name=aoi_name,
        utm_epsg=utm_epsg,
        sar_hh_db=sar_hh_db,
        sar_hv_db=sar_hv_db,
        sar_transform=sar_transform,
        ocean_mask_sar=ocean_mask_sar,
        split_map_sar=split_map_sar,
        ocm_rrs=ocm_rrs,
        ocm_wavelengths_nm=wavelengths_nm,
        ocm_chl=ocm_chl,
        ocm_tsm=ocm_tsm,
        ocm_transform=ocm_transform,
        ocean_mask_ocm=ocean_mask_ocm,
        split_map_ocm=split_map_ocm,
        sar_gsd_m=sar_gsd_m,
        ocm_gsd_m=ocm_gsd_m,
        metadata=meta,
    )
