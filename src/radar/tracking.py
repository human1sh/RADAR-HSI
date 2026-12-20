from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment


KNOTS_TO_MPS = 0.514444


class JosephCVKalmanFilter:
    """
    4-state Constant-Velocity Kalman Filter [x, y, vx, vy]^T using the
    numerically stable Joseph-form covariance update for maritime track
    filtering and Mahalanobis kinematic spoofing detection.
    """

    def __init__(
        self,
        process_accel_std: float = 0.05,
        meas_pos_std_m: float = 60.0,
    ) -> None:
        self.q_accel = float(process_accel_std)
        self.r_pos = float(meas_pos_std_m)
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.R = np.eye(2, dtype=np.float64) * (self.r_pos ** 2)
        self.I4 = np.eye(4, dtype=np.float64)
        self.psd_failures = 0

    def transition(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        dt = max(1e-3, float(dt))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = self.q_accel ** 2
        Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        return F, Q

    def predict(
        self, x: np.ndarray, P: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        F, Q = self.transition(dt)
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        P_pred = 0.5 * (P_pred + P_pred.T)
        return x_pred, P_pred

    def update(
        self, x_pred: np.ndarray, P_pred: np.ndarray, z: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Joseph-form measurement update returning (x_post, P_post, mahalanobis_d2)."""
        y = z - (self.H @ x_pred)
        S = self.H @ P_pred @ self.H.T + self.R
        S = 0.5 * (S + S.T)
        S_inv = np.linalg.inv(S)
        d2 = float(y.T @ S_inv @ y)

        K = P_pred @ self.H.T @ S_inv
        x_post = x_pred + K @ y
        IKH = self.I4 - K @ self.H
        P_post = IKH @ P_pred @ IKH.T + K @ self.R @ K.T
        P_post = 0.5 * (P_post + P_post.T)

        eig_min = float(np.linalg.eigvalsh(P_post).min())
        if eig_min < -1e-9:
            self.psd_failures += 1
        return x_post, P_post, d2


def load_ais_tracks(
    path: str | Path,
    utm_epsg: int = 32643,
) -> List[Dict[str, Any]]:
    """
    Load real or archived AIS pings from CSV or GeoJSON into UTM coordinates.
    Expected fields: mmsi, timestamp_s, (x_m, y_m) OR (lon, lat), sog_knots, cog_deg.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"AIS track file not found: {p}")

    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    records: List[Dict[str, Any]] = []

    if p.suffix.lower() in (".geojson", ".json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        feats = data.get("features", data if isinstance(data, list) else [])
        for f in feats:
            props = f.get("properties", f) if isinstance(f, dict) else {}
            geom = f.get("geometry", {}) if isinstance(f, dict) else {}
            coords = geom.get("coordinates") if isinstance(geom, dict) else None
            if coords and len(coords) >= 2:
                lon, lat = float(coords[0]), float(coords[1])
                x_m, y_m = to_utm.transform(lon, lat)
            elif "x_m" in props and "y_m" in props:
                x_m, y_m = float(props["x_m"]), float(props["y_m"])
            else:
                lon, lat = float(props["lon"]), float(props["lat"])
                x_m, y_m = to_utm.transform(lon, lat)
            records.append(
                {
                    "mmsi": str(props.get("mmsi", "000000000")),
                    "timestamp_s": float(props.get("timestamp_s", 0.0)),
                    "x_m": float(x_m),
                    "y_m": float(y_m),
                    "sog_knots": float(props.get("sog_knots", 0.0)),
                    "cog_deg": float(props.get("cog_deg", 0.0)),
                }
            )
    else:
        with open(p, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "x_m" in row and "y_m" in row and row["x_m"] != "":
                    x_m, y_m = float(row["x_m"]), float(row["y_m"])
                else:
                    lon, lat = float(row["lon"]), float(row["lat"])
                    x_m, y_m = to_utm.transform(lon, lat)
                records.append(
                    {
                        "mmsi": str(row.get("mmsi", "000000000")),
                        "timestamp_s": float(row.get("timestamp_s", 0.0)),
                        "x_m": float(x_m),
                        "y_m": float(y_m),
                        "sog_knots": float(row.get("sog_knots", 0.0)),
                        "cog_deg": float(row.get("cog_deg", 0.0)),
                    }
                )
    return records


def detect_ais_spoofing(
    ais_pings: List[Dict[str, Any]],
    max_speed_knots: float = 45.0,
    chi2_gate: float = 13.8155,  # chi2(df=2, p=0.999)
    meas_pos_std_m: float = 60.0,
) -> Dict[str, Any]:
    """
    Run Joseph-form CV Kalman filtering per MMSI track to flag kinematic AIS
    spoofing / GPS teleportation events.
    """
    by_mmsi: Dict[str, List[Dict[str, Any]]] = {}
    for ping in ais_pings:
        by_mmsi.setdefault(str(ping["mmsi"]), []).append(ping)

    kf = JosephCVKalmanFilter(process_accel_std=0.05, meas_pos_std_m=meas_pos_std_m)
    spoof_alerts: List[Dict[str, Any]] = []
    n_transitions = 0

    for mmsi, pts in by_mmsi.items():
        pts_sorted = sorted(pts, key=lambda r: float(r["timestamp_s"]))
        if len(pts_sorted) < 2:
            continue

        p0 = pts_sorted[0]
        sog0 = float(p0.get("sog_knots", 0.0)) * KNOTS_TO_MPS
        cog0 = math.radians(float(p0.get("cog_deg", 0.0)))
        x = np.array(
            [float(p0["x_m"]), float(p0["y_m"]), sog0 * math.sin(cog0), sog0 * math.cos(cog0)],
            dtype=np.float64,
        )
        P = np.diag([meas_pos_std_m ** 2, meas_pos_std_m ** 2, 25.0, 25.0]).astype(np.float64)

        for prev, curr in zip(pts_sorted[:-1], pts_sorted[1:]):
            dt = max(1.0, float(curr["timestamp_s"]) - float(prev["timestamp_s"]))
            n_transitions += 1
            x_pred, P_pred = kf.predict(x, P, dt)
            z = np.array([float(curr["x_m"]), float(curr["y_m"])], dtype=np.float64)
            x_post, P_post, d2 = kf.update(x_pred, P_pred, z)

            dist_m = math.hypot(float(curr["x_m"]) - float(prev["x_m"]), float(curr["y_m"]) - float(prev["y_m"]))
            implied_knots = (dist_m / dt) / KNOTS_TO_MPS
            is_spoof = (d2 > chi2_gate) or (implied_knots > max_speed_knots)
            if is_spoof:
                spoof_alerts.append(
                    {
                        "mmsi": mmsi,
                        "timestamp_s": float(curr["timestamp_s"]),
                        "x_m": float(curr["x_m"]),
                        "y_m": float(curr["y_m"]),
                        "mahalanobis_d2": round(d2, 2),
                        "implied_speed_knots": round(implied_knots, 2),
                        "reason": "teleportation_speed" if implied_knots > max_speed_knots else "kalman_innovation_gate",
                    }
                )
                # Do not corrupt filter state with a teleported spoof ping
                x, P = x_pred, P_pred
            else:
                x, P = x_post, P_post

    return {
        "n_tracks": len(by_mmsi),
        "n_transitions": n_transitions,
        "n_spoof_alerts": len(spoof_alerts),
        "psd_failures": kf.psd_failures,
        "spoof_alerts": spoof_alerts,
    }


def detect_sts_transfers(
    vessels: List[Dict[str, Any]],
    ocean_mask: Optional[np.ndarray] = None,
    sar_transform: Any = None,
    gsd_m: float = 20.0,
    max_pair_dist_m: float = 350.0,
    min_offshore_m: float = 3000.0,
) -> List[Dict[str, Any]]:
    """
    Detect potential illicit offshore Ship-to-Ship (STS) transfer / loitering
    hull pairs: inter-hull distance <= max_pair_dist_m, distance from coast > min_offshore_m,
    and at least one vessel dark or slow (< 3 knots).
    """
    if len(vessels) < 2:
        return []

    coast_dist_map: Optional[np.ndarray] = None
    if ocean_mask is not None:
        coast_dist_map = distance_transform_edt(ocean_mask.astype(bool)) * float(gsd_m)

    def _offshore_dist_m(v: Dict[str, Any]) -> float:
        if coast_dist_map is None:
            return float(v.get("offshore_m", min_offshore_m + 500.0))
        r = int(round(v.get("row", -1)))
        c = int(round(v.get("col", -1)))
        if r < 0 or c < 0:
            if sar_transform is not None:
                inv = ~sar_transform
                cf, rf = inv * (float(v["x_m"]), float(v["y_m"]))
                r, c = int(round(rf)), int(round(cf))
        if 0 <= r < coast_dist_map.shape[0] and 0 <= c < coast_dist_map.shape[1]:
            return float(coast_dist_map[r, c])
        return 0.0

    coords = np.array([[float(v["x_m"]), float(v["y_m"])] for v in vessels], dtype=np.float64)
    offshore = np.array([_offshore_dist_m(v) for v in vessels], dtype=np.float64)

    clusters: List[Dict[str, Any]] = []
    n = len(vessels)
    for i in range(n):
        if offshore[i] < min_offshore_m:
            continue
        for j in range(i + 1, n):
            if offshore[j] < min_offshore_m:
                continue
            d_m = float(np.linalg.norm(coords[i] - coords[j]))
            if d_m > max_pair_dist_m:
                continue
            dark_i = bool(vessels[i].get("is_dark", False))
            dark_j = bool(vessels[j].get("is_dark", False))
            sog_i = float(vessels[i].get("sog_knots", 0.0))
            sog_j = float(vessels[j].get("sog_knots", 0.0))
            if not (dark_i or dark_j or sog_i < 3.0 or sog_j < 3.0):
                continue
            cx = 0.5 * (coords[i, 0] + coords[j, 0])
            cy = 0.5 * (coords[i, 1] + coords[j, 1])
            snr = max(float(vessels[i].get("peak_snr_db", 6.0)), float(vessels[j].get("peak_snr_db", 6.0)))
            clusters.append(
                {
                    "sts_id": len(clusters) + 1,
                    "vessel_indices": [i, j],
                    "x_m": float(cx),
                    "y_m": float(cy),
                    "separation_m": round(d_m, 1),
                    "offshore_m": round(float(min(offshore[i], offshore[j])), 1),
                    "dark_count": int(dark_i) + int(dark_j),
                    "peak_snr_db": round(snr, 2),
                }
            )
    return clusters


def associate_multi_epoch_vessels(
    epoch1_vessels: List[Dict[str, Any]],
    epoch2_vessels: List[Dict[str, Any]],
    dt_sec: float,
    max_gate_m: float = 3000.0,
) -> Dict[str, Any]:
    """
    Associate SAR vessel detections across two epochs using Joseph-form CV Kalman
    prediction and optimal Hungarian assignment.
    """
    if not epoch1_vessels or not epoch2_vessels:
        return {"n_matched": 0, "matches": [], "new_tracks": len(epoch2_vessels), "lost_tracks": len(epoch1_vessels)}

    kf = JosephCVKalmanFilter()
    preds = []
    for v in epoch1_vessels:
        vx = float(v.get("vx_mps", 0.0))
        vy = float(v.get("vy_mps", 0.0))
        x0 = np.array([float(v["x_m"]), float(v["y_m"]), vx, vy], dtype=np.float64)
        P0 = np.diag([900.0, 900.0, 25.0, 25.0])
        xp, _ = kf.predict(x0, P0, dt_sec)
        preds.append(xp[:2])
    preds_arr = np.asarray(preds, dtype=np.float64)
    obs_arr = np.array([[float(v["x_m"]), float(v["y_m"])] for v in epoch2_vessels], dtype=np.float64)

    cost = np.linalg.norm(preds_arr[:, None, :] - obs_arr[None, :, :], axis=2)
    r_ind, c_ind = linear_sum_assignment(cost)

    matches = []
    for r, c in zip(r_ind, c_ind):
        if cost[r, c] <= max_gate_m:
            matches.append({"epoch1_idx": int(r), "epoch2_idx": int(c), "distance_m": round(float(cost[r, c]), 1)})

    return {
        "n_matched": len(matches),
        "matches": matches,
        "new_tracks": len(epoch2_vessels) - len(matches),
        "lost_tracks": len(epoch1_vessels) - len(matches),
    }
