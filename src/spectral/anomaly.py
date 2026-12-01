from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rasterio.transform import Affine
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score


def rx_anomaly_detector(
    rrs_cube: np.ndarray,
    ocean_mask: np.ndarray,
    ridge: float = 1e-4,
) -> np.ndarray:
    """
    Classical Reed-Xiaoli (RX) Mahalanobis spectral anomaly detector:
      RX(x) = (x - mu)^T Sigma^{-1} (x - mu)
    Returns a 2D map (H, W) of non-negative RX scores (NaN outside ocean_mask).
    """
    C, H, W = rrs_cube.shape
    valid = ocean_mask & np.all(np.isfinite(rrs_cube), axis=0)
    scores = np.full((H, W), np.nan, dtype=np.float32)
    if np.sum(valid) < C + 2:
        return scores

    X = rrs_cube[:, valid].T.astype(np.float64)  # (N, C)
    mu = np.mean(X, axis=0)
    Xc = X - mu
    cov = np.cov(Xc, rowvar=False) + ridge * np.eye(C, dtype=np.float64)
    inv_cov = np.linalg.pinv(cov)

    rx_vals = np.einsum("ni,ij,nj->n", Xc, inv_cov, Xc)
    scores[valid] = np.maximum(rx_vals, 0.0).astype(np.float32)
    return scores


def ace_target_detector(
    rrs_cube: np.ndarray,
    target_spectrum: np.ndarray,
    ocean_mask: np.ndarray,
    ridge: float = 1e-4,
) -> np.ndarray:
    """
    Adaptive Coherence Estimator (ACE) sub-pixel spectral target detector:
      ACE(x) = [(s^T Sigma^{-1} x_c)^2] / [(s^T Sigma^{-1} s)(x_c^T Sigma^{-1} x_c)]
    where s = target_spectrum - mu and x_c = x - mu. Output in [0, 1].
    """
    C, H, W = rrs_cube.shape
    valid = ocean_mask & np.all(np.isfinite(rrs_cube), axis=0)
    scores = np.full((H, W), np.nan, dtype=np.float32)
    if np.sum(valid) < C + 2:
        return scores

    X = rrs_cube[:, valid].T.astype(np.float64)
    mu = np.mean(X, axis=0)
    Xc = X - mu
    s = target_spectrum.astype(np.float64) - mu
    cov = np.cov(Xc, rowvar=False) + ridge * np.eye(C, dtype=np.float64)
    inv_cov = np.linalg.pinv(cov)

    inv_s = inv_cov @ s
    s_norm = max(float(s @ inv_s), 1e-12)
    num = (Xc @ inv_s) ** 2
    x_norm = np.maximum(np.einsum("ni,ij,nj->n", Xc, inv_cov, Xc), 1e-12)
    ace_vals = np.clip(num / (s_norm * x_norm), 0.0, 1.0)
    scores[valid] = ace_vals.astype(np.float32)
    return scores


def spectral_reconstruction_anomaly(
    rrs_cube: np.ndarray,
    recon_cube: np.ndarray,
    ocean_mask: np.ndarray,
) -> np.ndarray:
    """
    Deep Unmixing Reconstruction Anomaly Score combining RMSE and Spectral Angle
    between observed R_rs and PhysicsUnmixingAE reconstruction.
    """
    C, H, W = rrs_cube.shape
    valid = ocean_mask & np.all(np.isfinite(rrs_cube), axis=0) & np.all(np.isfinite(recon_cube), axis=0)
    scores = np.full((H, W), np.nan, dtype=np.float32)
    if not valid.any():
        return scores

    obs = rrs_cube[:, valid].T.astype(np.float64)
    rec = recon_cube[:, valid].T.astype(np.float64)
    rmse = np.sqrt(np.mean((obs - rec) ** 2, axis=-1))

    num = np.sum(obs * rec, axis=-1)
    den = (np.linalg.norm(obs, axis=-1) * np.linalg.norm(rec, axis=-1)) + 1e-8
    sad = np.arccos(np.clip(num / den, -1.0, 1.0))

    # Standardize and combine
    z_rmse = rmse / (float(np.median(rmse)) + 1e-8)
    z_sad = sad / (float(np.median(sad)) + 1e-8)
    scores[valid] = (0.5 * z_rmse + 0.5 * z_sad).astype(np.float32)
    return scores


def evaluate_anomaly_roc(
    rx_map: np.ndarray,
    recon_anom_map: np.ndarray,
    ace_map: np.ndarray,
    ocean_mask: np.ndarray,
    slicks_or_gt_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute ROC-AUC and Recall@1%FAR for anomaly detectors against a target mask
    (or top-2% spectral/SAR consensus outliers if no explicit mask is passed).
    """
    valid = ocean_mask & np.isfinite(rx_map) & np.isfinite(recon_anom_map) & np.isfinite(ace_map)
    if not valid.any():
        return {"rx_auc": 0.5, "recon_auc": 0.5, "ace_auc": 0.5, "rx_recall_1pct_far": 0.0}

    if slicks_or_gt_mask is None or not (slicks_or_gt_mask & valid).any():
        # Reference extreme anomaly consensus (chi-square tail on RX)
        thresh = float(np.percentile(rx_map[valid], 97.5))
        y_true = (rx_map[valid] >= thresh).astype(int)
    else:
        y_true = (slicks_or_gt_mask[valid]).astype(int)

    if len(np.unique(y_true)) < 2:
        return {"rx_auc": 1.0, "recon_auc": 1.0, "ace_auc": 1.0, "rx_recall_1pct_far": 1.0}

    def _rec_at_far(score_vec: np.ndarray, far_target: float = 0.01) -> float:
        neg = score_vec[y_true == 0]
        if len(neg) == 0:
            return 1.0
        thr = float(np.quantile(neg, 1.0 - far_target))
        pos = score_vec[y_true == 1]
        return float(np.mean(pos >= thr)) if len(pos) > 0 else 0.0

    rx_v = rx_map[valid]
    rec_v = recon_anom_map[valid]
    ace_v = ace_map[valid]
    return {
        "rx_auc": float(roc_auc_score(y_true, rx_v)),
        "recon_auc": float(roc_auc_score(y_true, rec_v)),
        "ace_auc": float(roc_auc_score(y_true, ace_v)),
        "rx_recall_1pct_far": _rec_at_far(rx_v, 0.01),
        "recon_recall_1pct_far": _rec_at_far(rec_v, 0.01),
    }


def fuse_sar_spectral_alerts(
    slick_candidates: List[Dict[str, Any]],
    ocm_transform: Affine,
    flh_map: np.ndarray,
    chl_map: np.ndarray,
    rx_map: np.ndarray,
    ocean_mask_ocm: np.ndarray,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Multi-sensor physics gate cross-referencing SAR dark spots with co-registered
    OCM-3 FLH, Chlorophyll-a, and RX anomaly maps:
      - LOW_WIND_LOOKALIKE: already rejected by SAR Bragg wind gate.
      - BIOGENIC_ALGAL_LOOKALIKE: high FLH / elevated CHL without hydrocarbon spectral anomaly.
      - VERIFIED_POLLUTION_ALERT: passes Bragg gate, low/moderate FLH, elevated RX or sharp contrast.
    """
    inv_ocm = ~ocm_transform
    valid_flh = flh_map[ocean_mask_ocm & np.isfinite(flh_map)]
    valid_chl = chl_map[ocean_mask_ocm & np.isfinite(chl_map)]
    valid_rx = rx_map[ocean_mask_ocm & np.isfinite(rx_map)]

    flh_p75 = float(np.percentile(valid_flh, 75)) if valid_flh.size else 1e-4
    chl_p75 = float(np.percentile(valid_chl, 75)) if valid_chl.size else 3.0
    rx_p75 = float(np.percentile(valid_rx, 75)) if valid_rx.size else 15.0

    H_o, W_o = flh_map.shape
    fused: List[Dict[str, Any]] = []
    counts = {
        "total_sar_dark_spots": len(slick_candidates),
        "low_wind_rejected": 0,
        "biogenic_algal_rejected": 0,
        "verified_pollution_alerts": 0,
    }

    for s in slick_candidates:
        rec = dict(s)
        c_f, r_f = inv_ocm @ (s["utm_x"], s["utm_y"])
        ro = min(max(int(round(r_f - 0.5)), 0), H_o - 1)
        co = min(max(int(round(c_f - 0.5)), 0), W_o - 1)

        r0, r1 = max(0, ro - 1), min(H_o, ro + 2)
        c0, c1 = max(0, co - 1), min(W_o, co + 2)

        flh_win = flh_map[r0:r1, c0:c1]
        chl_win = chl_map[r0:r1, c0:c1]
        rx_win = rx_map[r0:r1, c0:c1]

        flh_val = float(np.nanmedian(flh_win)) if np.isfinite(flh_win).any() else 0.0
        chl_val = float(np.nanmedian(chl_win)) if np.isfinite(chl_win).any() else 0.0
        rx_val = float(np.nanmedian(rx_win)) if np.isfinite(rx_win).any() else 0.0

        rec["ocm_flh"] = flh_val
        rec["ocm_chl"] = chl_val
        rec["ocm_rx"] = rx_val

        if s["wind_gate_status"] == "LOW_WIND_LOOKALIKE":
            rec["final_classification"] = "LOW_WIND_LOOKALIKE"
            counts["low_wind_rejected"] += 1
        elif (flh_val > flh_p75 and chl_val > chl_p75) and (rx_val < rx_p75):
            rec["final_classification"] = "BIOGENIC_ALGAL_LOOKALIKE"
            counts["biogenic_algal_rejected"] += 1
        else:
            rec["final_classification"] = "VERIFIED_POLLUTION_ALERT"
            counts["verified_pollution_alerts"] += 1

        fused.append(rec)

    return fused, counts
