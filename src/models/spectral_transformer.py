from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, TensorDataset


REGIME_NAMES = [
    "Open Oligotrophic Ocean",
    "Productive / Algal Shelf",
    "High-Turbidity Coastal / Port Channel",
    "Spectral Anomaly / Surface Film",
]


class MaritimeSpectralTransformer(nn.Module):
    """
    Compact Spectral-Spatial Transformer (~80K params) with a Differentiable
    Band Selection Gate for onboard CubeSat / patrol-aircraft band pruning.
    Input: (B, C_bands, patch_size, patch_size) normalized R_rs patches.
    """

    def __init__(
        self,
        n_bands: int = 13,
        patch_size: int = 5,
        num_classes: int = 4,
        d_model: int = 48,
        nhead: int = 4,
    ) -> None:
        super().__init__()
        self.n_bands = n_bands
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.d_model = d_model

        # Differentiable per-band importance logits (learned band selector)
        self.band_logits = nn.Parameter(torch.zeros(n_bands))

        # Spatial-spectral patch tokenizer: each band's (P x P) spatial window -> d_model token
        self.band_embed = nn.Linear(patch_size * patch_size, d_model)
        self.band_pos = nn.Parameter(torch.randn(1, n_bands + 1, d_model) * 0.02)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.15,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(d_model, num_classes),
        )

    def get_band_weights(self) -> torch.Tensor:
        return torch.sigmoid(self.band_logits)

    def forward(
        self,
        x: torch.Tensor,
        band_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: (B, C, P, P)
        B, C, P, _ = x.shape
        gates = self.get_band_weights().view(1, C, 1, 1)
        if band_mask is not None:
            gates = gates * band_mask.view(1, C, 1, 1)
        x_gated = x * gates

        # Reshape to (B, C, P*P) -> (B, C, d_model)
        tokens = self.band_embed(x_gated.reshape(B, C, P * P))
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, tokens], dim=1) + self.band_pos[:, : C + 1, :]
        encoded = self.encoder(seq)
        cls_feat = self.norm(encoded[:, 0, :])
        return self.head(cls_feat)


def derive_maritime_regime_labels(
    chl_map: np.ndarray,
    tsm_map: np.ndarray,
    rx_map: np.ndarray,
    ocean_mask: np.ndarray,
    physical_thresholds: bool = False,
) -> np.ndarray:
    """
    Construct 4 physical maritime water/hazard regime labels from ISRO official
    EOS-06 L2C-CHL, L2C-TSM, and RX spectral anomaly maps:
      0: Open Oligotrophic Ocean (low CHL, low TSM)
      1: Productive / Algal Shelf (elevated CHL)
      2: High-Turbidity Coastal / Port Channel (elevated TSM)
      3: Spectral Anomaly / Surface Film (top RX tail)

    When physical_thresholds=True (v2.0 cross-biome mode), uses fixed physical
    Case-1/Case-2 ocean-color boundaries instead of per-scene percentiles so
    labels remain consistent across West Coast, East Coast, and Andaman waters.
    """
    H, W = ocean_mask.shape
    labels = np.full((H, W), -1, dtype=np.int64)
    # NRSC L2C-TSM omits open ocean (< 2 mg/L); treat non-finite TSM on valid ocean as low turbidity (0.5 mg/L)
    tsm_filled = np.where(np.isfinite(tsm_map), tsm_map, 0.5)
    valid = ocean_mask & np.isfinite(chl_map) & np.isfinite(rx_map)
    if not valid.any():
        return labels

    rx_p95 = float(np.percentile(rx_map[valid], 95.0))
    if physical_thresholds:
        chl_cut = 0.40
        tsm_cut = 5.0
    else:
        chl_med = float(np.median(chl_map[valid]))
        tsm_fin = tsm_map[valid & np.isfinite(tsm_map)]
        tsm_thr = float(np.percentile(tsm_fin, 35)) if tsm_fin.size > 10 else 2.0
        chl_cut = max(chl_med, float(np.percentile(chl_map[valid], 65)))
        tsm_cut = max(tsm_thr, 2.0)

    # Default open ocean
    labels[valid] = 0
    # Productive / algal shelf
    labels[valid & (chl_map > chl_cut)] = 1
    # High-turbidity coastal / port channel
    labels[valid & (tsm_filled > tsm_cut)] = 2
    # Spectral anomaly / surface film (highest priority)
    labels[valid & (rx_map >= rx_p95)] = 3
    return labels


def normalize_rrs_physics_invariant(
    rrs_cube: np.ndarray,
    ref_rrs: float = 0.005,
    rrs_floor: float = 1e-4,
    rrs_ceil: float = 0.04,
) -> np.ndarray:
    """
    Scene-independent, physics-anchored spectral-shape normalization for OCM-3
    R_rs(lambda) cubes (C, H, W). Normalizes each pixel's log10 reflectance
    relative to its own band-mean reflectance so blue/green/red spectral slopes
    remain invariant to cross-biome solar-zenith and atmospheric brightness shifts.
    """
    arr = rrs_cube.astype(np.float32)
    arr = np.where(np.isfinite(arr), arr, ref_rrs)
    clipped = np.clip(arr, rrs_floor, rrs_ceil)
    log_rrs = np.log10(clipped)
    pix_mean = np.mean(log_rrs, axis=0, keepdims=True)
    out = np.clip((log_rrs - pix_mean) / 0.5, -3.0, 3.0)
    return out.astype(np.float32)


def extract_ocm_patches(
    rrs_cube: np.ndarray,
    labels_map: np.ndarray,
    split_map: np.ndarray,
    patch_size: int = 5,
    normalization: str = "scene_quantile",
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Extract (N, C, patch_size, patch_size) OCM-3 patches strictly grouped by
    macro-block split_map (1=train, 2=val, 3=test) with zero cross-split leakage.
    """
    C, H, W = rrs_cube.shape
    half = patch_size // 2

    valid_global = np.all(np.isfinite(rrs_cube), axis=0)
    if normalization == "physics_invariant":
        filled = normalize_rrs_physics_invariant(rrs_cube)
    else:
        # Legacy v1.0 per-band scene-quantile standardization
        filled = rrs_cube.copy().astype(np.float32)
        for b in range(C):
            med = float(np.nanmedian(filled[b][valid_global])) if valid_global.any() else 0.0
            scale = (
                float(np.nanpercentile(filled[b][valid_global], 98))
                - float(np.nanpercentile(filled[b][valid_global], 2))
                if valid_global.any()
                else 1.0
            )
            scale = max(scale, 1e-4)
            band = np.where(np.isfinite(filled[b]), filled[b], med)
            filled[b] = np.clip((band - med) / scale, -3.0, 3.0)

    padded = np.pad(filled, ((0, 0), (half, half), (half, half)), mode="reflect")
    splits: Dict[str, Tuple[List[np.ndarray], List[int]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }
    code_to_name = {1: "train", 2: "val", 3: "test"}

    # Guard band: only take centers whose entire patch sits inside the same split or valid ocean
    for r in range(H):
        for c in range(W):
            lbl = int(labels_map[r, c])
            sc = int(split_map[r, c])
            if lbl < 0 or sc not in code_to_name or not valid_global[r, c]:
                continue
            r0, r1 = max(0, r - half), min(H, r + half + 1)
            c0, c1 = max(0, c - half), min(W, c + half + 1)
            win_splits = split_map[r0:r1, c0:c1]
            # Strict guard-band check: reject border patches touching another non-zero split
            other = (win_splits > 0) & (win_splits != sc)
            if other.any():
                continue
            patch = padded[:, r : r + patch_size, c : c + patch_size]
            sname = code_to_name[sc]
            splits[sname][0].append(patch)
            splits[sname][1].append(lbl)

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for sname, (xs, ys) in splits.items():
        if xs:
            out[sname] = (np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64))
        else:
            out[sname] = (
                np.zeros((0, C, patch_size, patch_size), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
    return out


class SpectralTransformerTrainer:
    """Trainer, evaluator, and top-K band selection ablation runner."""

    def __init__(
        self,
        model: Optional[MaritimeSpectralTransformer] = None,
        lr: float = 2e-3,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = (model or MaritimeSpectralTransformer()).to(self.device)
        self.lr = lr

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 20,
        batch_size: int = 128,
        sparsity_weight: float = 0.02,
    ) -> List[float]:
        if len(X_train) == 0:
            return []
        # Class-weighted cross-entropy for imbalanced hazard/film classes
        counts = np.bincount(y_train, minlength=self.model.num_classes).astype(np.float32)
        weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1.0), 0.0)
        if weights.sum() > 0:
            weights = weights / weights.mean()
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=self.device))

        ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.int64))
        loader = DataLoader(ds, batch_size=min(batch_size, len(X_train)), shuffle=True)
        opt = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        losses: List[float] = []
        self.model.train()
        for _ in range(epochs):
            ep_loss = 0.0
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                logits = self.model(bx)
                ce = criterion(logits, by)
                l1_gate = torch.mean(self.model.get_band_weights())
                loss = ce + sparsity_weight * l1_gate
                loss.backward()
                opt.step()
                ep_loss += float(loss.item()) * len(bx)
            sched.step()
            losses.append(ep_loss / len(X_train))
        return losses

    def predict(self, X: np.ndarray, band_mask: Optional[np.ndarray] = None) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0,), dtype=np.int64)
        self.model.eval()
        bm = None
        if band_mask is not None:
            bm = torch.tensor(band_mask, dtype=torch.float32, device=self.device)
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                bx = torch.tensor(X[i : i + 256], dtype=torch.float32, device=self.device)
                p = torch.argmax(self.model(bx, band_mask=bm), dim=-1).cpu().numpy()
                preds.append(p)
        return np.concatenate(preds)

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        band_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        if len(X) == 0:
            return {"accuracy": 0.0, "kappa": 0.0, "f1_macro": 0.0}
        preds = self.predict(X, band_mask=band_mask)
        present_labels = sorted(set(np.asarray(y, dtype=int).tolist()))
        return {
            "accuracy": float(accuracy_score(y, preds)),
            "kappa": float(cohen_kappa_score(y, preds, labels=present_labels)),
            "f1_macro": float(f1_score(y, preds, labels=present_labels, average="macro", zero_division=0)),
        }

    def run_band_selection_ablation(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        wavelengths_nm: np.ndarray,
        k_list: List[int] = [4, 6, 8],
    ) -> Dict[str, Any]:
        """Compare top-K learned bands vs. uniform band subsampling vs. all bands."""
        with torch.no_grad():
            imp = self.model.get_band_weights().detach().cpu().numpy()
        n_bands = len(imp)
        ranked_idx = np.argsort(-imp)

        results: Dict[str, Any] = {
            "band_importance": imp.tolist(),
            "wavelengths_nm": wavelengths_nm.tolist(),
            "ranked_bands_nm": [float(wavelengths_nm[i]) for i in ranked_idx],
            "all_bands": self.evaluate(X_test, y_test),
            "top_k_learned": {},
            "top_k_uniform": {},
        }

        for k in k_list:
            if k >= n_bands:
                continue
            mask_learned = np.zeros(n_bands, dtype=np.float32)
            mask_learned[ranked_idx[:k]] = 1.0
            results["top_k_learned"][str(k)] = {
                "selected_nm": [float(wavelengths_nm[i]) for i in sorted(ranked_idx[:k])],
                **self.evaluate(X_test, y_test, band_mask=mask_learned),
            }

            uni_idx = np.linspace(0, n_bands - 1, k, dtype=int)
            mask_uni = np.zeros(n_bands, dtype=np.float32)
            mask_uni[uni_idx] = 1.0
            results["top_k_uniform"][str(k)] = {
                "selected_nm": [float(wavelengths_nm[i]) for i in uni_idx],
                **self.evaluate(X_test, y_test, band_mask=mask_uni),
            }

        return results

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "n_bands": self.model.n_bands,
                "patch_size": self.model.patch_size,
                "num_classes": self.model.num_classes,
                "d_model": self.model.d_model,
            },
            p,
        )
        return p

    @classmethod
    def load(cls, path: str | Path, device: Optional[str] = None) -> "SpectralTransformerTrainer":
        ckpt = torch.load(path, map_location=device or "cpu", weights_only=True)
        model = MaritimeSpectralTransformer(
            n_bands=int(ckpt["n_bands"]),
            patch_size=int(ckpt["patch_size"]),
            num_classes=int(ckpt["num_classes"]),
            d_model=int(ckpt.get("d_model", 48)),
        )
        model.load_state_dict(ckpt["state_dict"])
        return cls(model=model, device=device)
