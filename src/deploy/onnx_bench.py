from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score


def _benchmark_ort_session(
    onnx_path: Path,
    sample_x: np.ndarray,
    warmup: int = 5,
    runs: int = 30,
) -> Dict[str, Any]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    single = sample_x[:1].astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {in_name: single})

    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {in_name: single})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Full batch inference for accuracy/drift check
    preds = []
    for i in range(0, len(sample_x), 256):
        out = sess.run(None, {in_name: sample_x[i : i + 256].astype(np.float32)})[0]
        preds.append(out)
    outputs = np.concatenate(preds, axis=0)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    return {
        "outputs": outputs,
        "mean_ms": mean_ms,
        "p95_ms": p95_ms,
        "fps": 1000.0 / max(mean_ms, 1e-6),
        "size_kb": onnx_path.stat().st_size / 1024.0,
    }


def export_and_benchmark_model(
    model: nn.Module,
    sample_X: np.ndarray,
    y_true: np.ndarray,
    out_dir: str | Path,
    model_name: str,
    task_type: str = "multiclass",
    opset: int = 17,
    drift_max_f1: float = 0.02,
    warmup: int = 5,
    runs: int = 30,
) -> Dict[str, Any]:
    """
    Export a PyTorch model to single-file FP32 ONNX + Dynamic INT8 ONNX,
    benchmark CPU inference latency, and enforce an F1 drift guardrail (<= 0.02).
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fp32_path = out_path / f"{model_name}_fp32.onnx"
    int8_path = out_path / f"{model_name}_int8.onnx"

    model_cpu = model.to("cpu").eval()
    dummy = torch.tensor(sample_X[:1], dtype=torch.float32)

    # PyTorch CPU reference timing & predictions
    with torch.no_grad():
        for _ in range(warmup):
            _ = model_cpu(dummy)
        pt_lat = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model_cpu(dummy)
            pt_lat.append((time.perf_counter() - t0) * 1000.0)

        pt_outs = []
        for i in range(0, len(sample_X), 256):
            pt_outs.append(model_cpu(torch.tensor(sample_X[i : i + 256], dtype=torch.float32)).numpy())
        pt_logits = np.concatenate(pt_outs, axis=0)

    # Export single-file FP32 ONNX (dynamo=False avoids external data & keeps opset clean)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(fp32_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )

    # Quantize to Dynamic INT8
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    ort_fp32 = _benchmark_ort_session(fp32_path, sample_X, warmup=warmup, runs=runs)
    ort_int8 = _benchmark_ort_session(int8_path, sample_X, warmup=warmup, runs=runs)

    def _compute_f1(logits: np.ndarray) -> float:
        if task_type == "binary":
            preds = (1.0 / (1.0 + np.exp(-logits)) >= 0.5).astype(int)
            return float(f1_score(y_true, preds, zero_division=0))
        preds = np.argmax(logits, axis=-1)
        present_labels = sorted(set(np.asarray(y_true, dtype=int).tolist()))
        return float(f1_score(y_true, preds, labels=present_labels, average="macro", zero_division=0))

    pt_f1 = _compute_f1(pt_logits)
    fp32_f1 = _compute_f1(ort_fp32["outputs"])
    int8_f1 = _compute_f1(ort_int8["outputs"])

    fp32_abs_diff = float(np.max(np.abs(pt_logits - ort_fp32["outputs"])))
    fp32_drift = abs(fp32_f1 - pt_f1)
    int8_drift = abs(int8_f1 - pt_f1)

    return {
        "model_name": model_name,
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "pytorch_fp32": {
            "mean_ms": float(np.mean(pt_lat)),
            "p95_ms": float(np.percentile(pt_lat, 95)),
            "fps": 1000.0 / max(float(np.mean(pt_lat)), 1e-6),
            "f1": pt_f1,
        },
        "onnx_fp32": {
            "mean_ms": ort_fp32["mean_ms"],
            "p95_ms": ort_fp32["p95_ms"],
            "fps": ort_fp32["fps"],
            "size_kb": ort_fp32["size_kb"],
            "f1": fp32_f1,
            "f1_drift": fp32_drift,
            "max_abs_diff": fp32_abs_diff,
            "guardrail_passed": bool(fp32_drift <= drift_max_f1 and fp32_abs_diff < 1e-3),
        },
        "onnx_int8": {
            "mean_ms": ort_int8["mean_ms"],
            "p95_ms": ort_int8["p95_ms"],
            "fps": ort_int8["fps"],
            "size_kb": ort_int8["size_kb"],
            "f1": int8_f1,
            "f1_drift": int8_drift,
            "guardrail_passed": bool(int8_drift <= drift_max_f1),
        },
    }
