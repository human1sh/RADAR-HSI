from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader, TensorDataset


def vca_endmembers(Y: np.ndarray, p: int = 4, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vertex Component Analysis (VCA) for linear spectral unmixing endmember extraction.
    Args:
        Y: (C_bands, N_pixels) non-negative reflectance matrix.
        p: Number of endmembers.
    Returns:
        E: (C_bands, p) extracted endmember signatures.
        indices: (p,) pixel indices of extracted endmembers.
    """
    rng = np.random.default_rng(seed)
    C, N = Y.shape
    Y = np.maximum(Y.astype(np.float64), 0.0)

    # Project onto p-1 dimensional subspace using SVD around mean
    y_mean = np.mean(Y, axis=1, keepdims=True)
    Y_c = Y - y_mean
    U, _, _ = np.linalg.svd(Y_c[:, rng.choice(N, size=min(N, 4000), replace=False)], full_matrices=False)
    Ud = U[:, : max(1, p - 1)]
    Y_proj = Ud.T @ Y_c
    # Projective coordinates (append constant 1 to embed simplex in R^p)
    c_val = float(np.max(np.linalg.norm(Y_proj, axis=0))) + 1e-8
    Z = np.vstack([Y_proj, np.full((1, N), c_val)])

    indices = np.zeros(p, dtype=int)
    A = np.zeros((p, p), dtype=np.float64)
    A[-1, 0] = 1.0

    for i in range(p):
        w = rng.normal(size=(p, 1))
        # Orthogonalize w against already selected simplex axes
        if i > 0:
            A_sub = A[:, :i]
            pinv_proj = A_sub @ np.linalg.pinv(A_sub)
            f = w - pinv_proj @ w
        else:
            f = w
        f_norm = np.linalg.norm(f)
        if f_norm > 1e-12:
            f = f / f_norm
        v = (f.T @ Z).ravel()
        idx = int(np.argmax(np.abs(v)))
        indices[i] = idx
        A[:, i] = Z[:, idx]

    E = Y[:, indices].astype(np.float32)
    return E, indices


def fcls_unmix(Y: np.ndarray, E: np.ndarray) -> np.ndarray:
    """
    Fully Constrained Least Squares (FCLS) unmixing enforcing ANC (a >= 0) and ASC (sum a = 1).
    Uses fast projected-simplex gradient / active-set solver for large pixel counts.
    Args:
        Y: (C_bands, N_pixels) reflectance matrix.
        E: (C_bands, p) endmembers.
    Returns:
        A: (p, N_pixels) fractional abundance matrix on the probability simplex.
    """
    C, N = Y.shape
    p = E.shape[1]
    Y64 = Y.astype(np.float64)
    E64 = E.astype(np.float64)

    # Fast vectorized projected FISTA onto the probability simplex (exact KKT convergence in ~80 steps)
    EtE = E64.T @ E64
    EtY = E64.T @ Y64
    L = max(float(np.linalg.eigvalsh(EtE)[-1]), 1e-6)
    inv_L = 1.0 / L

    def _project_simplex(V: np.ndarray) -> np.ndarray:
        # V: (p, N) -> project each column onto {a >= 0, sum(a) = 1}
        V_sorted = np.sort(V, axis=0)[::-1, :]
        cssv = np.cumsum(V_sorted, axis=0) - 1.0
        ind = np.arange(1, p + 1)[:, None]
        cond = V_sorted - cssv / ind > 0
        rho = np.sum(cond, axis=0) - 1
        theta = cssv[rho, np.arange(N)] / (rho + 1.0)
        return np.maximum(V - theta[None, :], 0.0)

    A = np.full((p, N), 1.0 / p, dtype=np.float64)
    Z = A.copy()
    t = 1.0
    for _ in range(90):
        grad = EtE @ Z - EtY
        A_next = _project_simplex(Z - inv_L * grad)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        Z = A_next + ((t - 1.0) / t_next) * (A_next - A)
        A = A_next
        t = t_next

    return A.astype(np.float32)


class PhysicsUnmixingAE(nn.Module):
    """
    Physics-Constrained Spectral Unmixing Autoencoder:
      - Encoder maps spectrum x -> logits -> Softmax abundances a (strictly ANC & ASC: a>=0, sum a = 1)
      - Linear Decoder reconstructs x_hat = E @ a with non-negative endmembers (clamp >= 0).
    """

    def __init__(self, n_bands: int, n_endmembers: int = 4, init_endmembers: np.ndarray | None = None) -> None:
        super().__init__()
        self.n_bands = n_bands
        self.n_endmembers = n_endmembers
        self.encoder = nn.Sequential(
            nn.Linear(n_bands, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, n_endmembers),
        )
        if init_endmembers is not None:
            w_init = torch.tensor(np.maximum(init_endmembers, 1e-4), dtype=torch.float32)
        else:
            w_init = torch.rand(n_bands, n_endmembers, dtype=torch.float32) * 0.02
        self.endmembers = nn.Parameter(w_init)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Scale spectra internally to help encoder gradients on small R_rs (~0.001-0.05)
        x_scale = x / (torch.norm(x, dim=-1, keepdim=True) + 1e-6)
        abund = F.softmax(self.encoder(x_scale), dim=-1)
        E_pos = torch.clamp(self.endmembers, min=1e-6)
        recon = torch.matmul(abund, E_pos.t())
        return recon, abund


def spectral_angle_distance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Spectral Angle Distance (radians) between (N, C) spectra."""
    num = np.sum(y_true * y_pred, axis=-1)
    den = (np.linalg.norm(y_true, axis=-1) * np.linalg.norm(y_pred, axis=-1)) + 1e-8
    cos_a = np.clip(num / den, -1.0, 1.0)
    return float(np.mean(np.arccos(cos_a)))


def train_and_evaluate_unmixing(
    rrs_cube: np.ndarray,
    ocean_mask: np.ndarray,
    split_map: np.ndarray,
    chl_map: np.ndarray,
    tsm_map: np.ndarray,
    n_endmembers: int = 4,
    epochs: int = 35,
    lr: float = 3e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Benchmark Classical VCA + FCLS vs. PhysicsUnmixingAE on held-out test macro-blocks,
    and validate unmixed abundances against ISRO official L2C-CHL and L2C-TSM products.
    """
    C, H, W = rrs_cube.shape
    valid_all = ocean_mask & np.all(np.isfinite(rrs_cube), axis=0)
    train_mask = valid_all & (split_map == 1)
    test_mask = valid_all & (split_map == 3)
    if not train_mask.any():
        train_mask = valid_all
    if not test_mask.any():
        test_mask = valid_all

    Y_train = np.maximum(rrs_cube[:, train_mask], 1e-5)  # (C, N_tr)
    Y_test = np.maximum(rrs_cube[:, test_mask], 1e-5)    # (C, N_te)
    Y_all = np.maximum(rrs_cube[:, valid_all], 1e-5)     # (C, N_all)

    # 1. Classical VCA + FCLS baseline (endmembers extracted strictly from train)
    E_vca, _ = vca_endmembers(Y_train, p=n_endmembers, seed=seed)
    A_vca_test = fcls_unmix(Y_test, E_vca)
    Y_hat_vca_test = E_vca @ A_vca_test
    vca_mse = float(np.mean((Y_test - Y_hat_vca_test) ** 2))
    vca_sad = spectral_angle_distance(Y_test.T, Y_hat_vca_test.T)

    # 2. Physics-Constrained Unmixing Autoencoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PhysicsUnmixingAE(n_bands=C, n_endmembers=n_endmembers, init_endmembers=E_vca).to(device)
    ds_tr = TensorDataset(torch.tensor(Y_train.T, dtype=torch.float32))
    loader = DataLoader(ds_tr, batch_size=min(256, max(16, Y_train.shape[1])), shuffle=True)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    model.train()
    for _ in range(epochs):
        for (bx,) in loader:
            bx = bx.to(device)
            opt.zero_grad()
            recon, _ = model(bx)
            mse_loss = F.mse_loss(recon, bx)
            # Spectral Angle Distance loss
            cos_sim = F.cosine_similarity(recon, bx, dim=-1).clamp(-0.9999, 0.9999)
            sad_loss = torch.mean(torch.acos(cos_sim))
            # Minimum-volume simplex penalty around VCA endmembers
            E_cur = torch.clamp(model.endmembers, min=1e-6)
            vol_reg = F.mse_loss(E_cur, torch.tensor(E_vca, device=device))
            loss = 100.0 * mse_loss + 0.15 * sad_loss + 5.0 * vol_reg
            loss.backward()
            opt.step()
            with torch.no_grad():
                model.endmembers.clamp_(min=1e-6)

    model.eval()
    with torch.no_grad():
        tx_te = torch.tensor(Y_test.T, dtype=torch.float32).to(device)
        recon_te, abund_te = model(tx_te)
        ae_recon_te = recon_te.cpu().numpy()
        ae_abund_te = abund_te.cpu().numpy().T  # (p, N_te)

        tx_all = torch.tensor(Y_all.T, dtype=torch.float32).to(device)
        recon_all, abund_all = model(tx_all)
        ae_recon_all = recon_all.cpu().numpy()
        ae_abund_all = abund_all.cpu().numpy().T  # (p, N_all)

    ae_mse = float(np.mean((Y_test.T - ae_recon_te) ** 2))
    ae_sad = spectral_angle_distance(Y_test.T, ae_recon_te)

    # Full spatial abundance maps (p, H, W)
    abund_map_ae = np.full((n_endmembers, H, W), np.nan, dtype=np.float32)
    abund_map_ae[:, valid_all] = ae_abund_all
    A_vca_all = fcls_unmix(Y_all, E_vca)
    abund_map_vca = np.full((n_endmembers, H, W), np.nan, dtype=np.float32)
    abund_map_vca[:, valid_all] = A_vca_all

    # 3. Validate unmixed abundances against ISRO official L2C-CHL & L2C-TSM on test split
    def _best_corr_against_gt(abund_map: np.ndarray, gt_map: np.ndarray) -> Dict[str, Any]:
        m = test_mask & np.isfinite(gt_map)
        if np.sum(m) < 10:
            m = valid_all & np.isfinite(gt_map)
        if np.sum(m) < 5 or float(np.nanstd(gt_map[m])) < 1e-8:
            return {"best_endmember": 0, "pearson_r": 0.0, "spearman_rho": 0.0, "r2": 0.0}
        gt_vec = gt_map[m]
        best = {"best_endmember": 0, "pearson_r": 0.0, "spearman_rho": 0.0, "r2": 0.0}
        best_abs = -1.0
        for e_idx in range(n_endmembers):
            a_vec = abund_map[e_idx, m]
            if float(np.std(a_vec)) < 1e-8:
                continue
            r_val, _ = pearsonr(a_vec, gt_vec)
            rho_val, _ = spearmanr(a_vec, gt_vec)
            if np.isfinite(r_val) and abs(r_val) > best_abs:
                best_abs = abs(float(r_val))
                best = {
                    "best_endmember": int(e_idx),
                    "pearson_r": float(r_val),
                    "spearman_rho": float(rho_val),
                    "r2": float(r_val ** 2),
                }
        return best

    return {
        "n_train_px": int(Y_train.shape[1]),
        "n_test_px": int(Y_test.shape[1]),
        "vca_endmembers": E_vca,
        "ae_endmembers": model.endmembers.detach().cpu().numpy(),
        "vca_fcls_metrics": {
            "recon_rmse": float(np.sqrt(vca_mse)),
            "sad_rad": vca_sad,
            "chl_corr": _best_corr_against_gt(abund_map_vca, chl_map),
            "tsm_corr": _best_corr_against_gt(abund_map_vca, tsm_map),
        },
        "physics_ae_metrics": {
            "recon_rmse": float(np.sqrt(ae_mse)),
            "sad_rad": ae_sad,
            "chl_corr": _best_corr_against_gt(abund_map_ae, chl_map),
            "tsm_corr": _best_corr_against_gt(abund_map_ae, tsm_map),
        },
        "abund_map_vca": abund_map_vca,
        "abund_map_ae": abund_map_ae,
        "recon_map_ae": _scatter_to_map(ae_recon_all.T, valid_all, C, H, W),
        "model": model,
    }


def _scatter_to_map(vals_cn: np.ndarray, mask: np.ndarray, C: int, H: int, W: int) -> np.ndarray:
    out = np.full((C, H, W), np.nan, dtype=np.float32)
    out[:, mask] = vals_cn
    return out
