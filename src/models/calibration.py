"""Uncertainty calibration (ECE, Temperature Scaling) and cross-biome spectral adaptation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CalibrationReport:
    ece: float
    mce: float
    brier: float
    accuracy: float
    bin_conf: np.ndarray
    bin_acc: np.ndarray
    bin_counts: np.ndarray


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> CalibrationReport:
    """Compute Expected Calibration Error (ECE), MCE, and Brier score for multiclass or binary probs."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probs.ndim == 1:
        probs = np.stack([1.0 - probs, probs], axis=1)

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    n = len(labels)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_conf = np.zeros(n_bins, dtype=np.float64)
    bin_acc = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        bin_counts[i] = cnt
        if cnt > 0:
            c_mean = float(np.mean(confidences[mask]))
            a_mean = float(np.mean(accuracies[mask]))
            bin_conf[i] = c_mean
            bin_acc[i] = a_mean
            gap = abs(a_mean - c_mean)
            ece += (cnt / max(n, 1)) * gap
            mce = max(mce, gap)

    one_hot = np.eye(probs.shape[1], dtype=np.float64)[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return CalibrationReport(
        ece=float(ece),
        mce=float(mce),
        brier=brier,
        accuracy=float(np.mean(accuracies)),
        bin_conf=bin_conf,
        bin_acc=bin_acc,
        bin_counts=bin_counts,
    )


class TemperatureScaler(nn.Module):
    """Post-hoc 1-parameter temperature scaling (Guo et al.) preserving argmax accuracy."""

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(max(init_temp, 1e-3))), dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / torch.exp(self.log_temp)

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray, max_iter: int = 80) -> float:
        logits_t = torch.tensor(val_logits, dtype=torch.float32)
        labels_t = torch.tensor(val_labels, dtype=torch.long)
        opt = torch.optim.LBFGS([self.log_temp], lr=0.05, max_iter=max_iter)

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            loss = F.cross_entropy(self.forward(logits_t), labels_t)
            loss.backward()
            return loss

        opt.step(_closure)
        return self.temperature


class BiomeAdaptiveNormalizer:
    """Unsupervised test-time spectral-baseline alignment across coastal water biomes."""

    def __init__(self) -> None:
        self.src_median: np.ndarray | None = None
        self.src_iqr: np.ndarray | None = None

    def fit_source(self, x_src: np.ndarray) -> "BiomeAdaptiveNormalizer":
        """Fit per-band median and IQR on source-biome patches (N, C, H, W) or (N, C)."""
        arr = np.asarray(x_src, dtype=np.float64)
        axes = (0, 2, 3) if arr.ndim == 4 else (0,)
        q25 = np.percentile(arr, 25, axis=axes)
        q50 = np.percentile(arr, 50, axis=axes)
        q75 = np.percentile(arr, 75, axis=axes)
        self.src_median = q50
        self.src_iqr = np.maximum(q75 - q25, 1e-6)
        return self

    def adapt_target(self, x_tgt: np.ndarray) -> np.ndarray:
        """Align target-biome spectral distribution to source-biome median/IQR without labels."""
        if self.src_median is None or self.src_iqr is None:
            raise RuntimeError("Call fit_source() before adapt_target().")
        arr = np.asarray(x_tgt, dtype=np.float64)
        axes = (0, 2, 3) if arr.ndim == 4 else (0,)
        t_q25 = np.percentile(arr, 25, axis=axes)
        t_q50 = np.percentile(arr, 50, axis=axes)
        t_q75 = np.percentile(arr, 75, axis=axes)
        t_iqr = np.maximum(t_q75 - t_q25, 1e-6)

        if arr.ndim == 4:
            shape = (1, -1, 1, 1)
        else:
            shape = (1, -1)
        normed = (arr - t_q50.reshape(shape)) / t_iqr.reshape(shape)
        aligned = normed * self.src_iqr.reshape(shape) + self.src_median.reshape(shape)
        return aligned.astype(np.float32)
