from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def find_cpp_binary(project_root: Optional[Path] = None) -> Path:
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    cand = root / "cpp" / "build" / "radar_hsi_engine"
    if not cand.exists():
        raise FileNotFoundError(
            f"Compiled C++17 binary not found at {cand}. Build with: "
            f"cmake -S cpp -B cpp/build && cmake --build cpp/build"
        )
    return cand


def run_cpp_cfar(
    img: np.ndarray,
    valid_mask: np.ndarray,
    guard_px: int = 4,
    bg_px: int = 12,
    pfa_sigma: float = 4.5,
    binary_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run C++17 integral-image annular-ring CA-CFAR and return (z_score, triggers, meta)."""
    bin_path = binary_path or find_cpp_binary()
    H, W = img.shape
    img_f32 = np.ascontiguousarray(img, dtype=np.float32)
    mask_u8 = np.ascontiguousarray(valid_mask.astype(np.uint8))

    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.bin"
        out_p = Path(td) / "out.bin"
        with open(in_p, "wb") as f:
            f.write(img_f32.tobytes())
            f.write(mask_u8.tobytes())

        proc = subprocess.run(
            [str(bin_path), "--cfar", str(in_p), str(out_p), str(H), str(W), str(guard_px), str(bg_px), str(pfa_sigma)],
            check=True,
            capture_output=True,
            text=True,
        )
        meta = json.loads(proc.stdout.strip().splitlines()[-1])
        raw = out_p.read_bytes()
        n_bytes_f = H * W * 4
        z_score = np.frombuffer(raw[:n_bytes_f], dtype=np.float32).reshape(H, W).copy()
        triggers = np.frombuffer(raw[n_bytes_f:], dtype=np.uint8).reshape(H, W).astype(bool).copy()
    return z_score, triggers, meta


def run_cpp_hungarian(
    cost_matrix: np.ndarray,
    binary_path: Optional[Path] = None,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Run C++17 exact O(N^2 M) Hungarian assignment and return (row_to_col, total_cost, meta)."""
    bin_path = binary_path or find_cpp_binary()
    cost_f64 = np.ascontiguousarray(cost_matrix, dtype=np.float64)
    N, M = cost_f64.shape

    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "cost.bin"
        out_p = Path(td) / "assign.bin"
        in_p.write_bytes(cost_f64.tobytes())

        proc = subprocess.run(
            [str(bin_path), "--hungarian", str(in_p), str(out_p), str(N), str(M)],
            check=True,
            capture_output=True,
            text=True,
        )
        meta = json.loads(proc.stdout.strip().splitlines()[-1])
        raw = out_p.read_bytes()
        row_to_col = np.frombuffer(raw[: N * 4], dtype=np.int32).copy()
        total_cost = float(np.frombuffer(raw[N * 4 : N * 4 + 8], dtype=np.float64)[0])
    return row_to_col, total_cost, meta


def run_cpp_onnx(
    model_path: Path,
    input_tensor: np.ndarray,
    runs: int = 10,
    binary_path: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run native C++17 ONNX Runtime inference on a 4D (B, C, H, W) float32 tensor."""
    bin_path = binary_path or find_cpp_binary()
    x = np.ascontiguousarray(input_tensor, dtype=np.float32)
    B, C, H, W = x.shape

    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "x.bin"
        out_p = Path(td) / "y.bin"
        in_p.write_bytes(x.tobytes())

        proc = subprocess.run(
            [str(bin_path), "--onnx", str(model_path), str(in_p), str(out_p), str(B), str(C), str(H), str(W), str(runs)],
            check=True,
            capture_output=True,
            text=True,
        )
        meta = json.loads(proc.stdout.strip().splitlines()[-1])
        n_out = int(meta["n_out"])
        out = np.frombuffer(out_p.read_bytes(), dtype=np.float32).reshape(B, n_out // B).copy()
    return out, meta


def benchmark_cpp_vs_python(
    img: np.ndarray,
    valid_mask: np.ndarray,
    cost_matrix: np.ndarray,
    guard_px: int = 4,
    bg_px: int = 12,
    pfa_sigma: float = 4.5,
    binary_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Benchmark C++17 CFAR & Hungarian against Python SciPy reference and report parity."""
    from src.radar.cfar import _box_ring_stats

    t0 = time.perf_counter()
    mean_py, std_py = _box_ring_stats(img, valid_mask, guard_px, bg_px)
    z_py = np.where(valid_mask, (img - mean_py) / np.maximum(std_py, 1e-4), 0.0)
    trig_py = valid_mask & (z_py > pfa_sigma)
    py_cfar_ms = (time.perf_counter() - t0) * 1000.0

    z_cpp, trig_cpp, cfar_meta = run_cpp_cfar(
        img, valid_mask, guard_px=guard_px, bg_px=bg_px, pfa_sigma=pfa_sigma, binary_path=binary_path
    )

    # Interior exact parity (avoiding SciPy nearest-border padding vs C++ clipped-border edge)
    pad = bg_px + 1
    if img.shape[0] > 2 * pad and img.shape[1] > 2 * pad:
        sl = (slice(pad, -pad), slice(pad, -pad))
        max_z_diff = float(np.max(np.abs(z_py[sl] - z_cpp[sl])))
        trig_match_pct = float(100.0 * np.mean(trig_py[sl] == trig_cpp[sl]))
    else:
        max_z_diff = float(np.max(np.abs(z_py - z_cpp)))
        trig_match_pct = float(100.0 * np.mean(trig_py == trig_cpp))

    t1 = time.perf_counter()
    r_ind, c_ind = linear_sum_assignment(cost_matrix)
    py_cost = float(cost_matrix[r_ind, c_ind].sum())
    py_hung_ms = (time.perf_counter() - t1) * 1000.0

    _, cpp_cost, hung_meta = run_cpp_hungarian(cost_matrix, binary_path=binary_path)

    return {
        "cfar_py_ms": round(py_cfar_ms, 3),
        "cfar_cpp_ms": round(float(cfar_meta["elapsed_ms"]), 3),
        "cfar_speedup_x": round(py_cfar_ms / max(1e-3, float(cfar_meta["elapsed_ms"])), 2),
        "cfar_interior_max_z_diff": round(max_z_diff, 6),
        "cfar_interior_trigger_match_pct": round(trig_match_pct, 4),
        "hungarian_py_ms": round(py_hung_ms, 3),
        "hungarian_cpp_ms": round(float(hung_meta["elapsed_ms"]), 3),
        "hungarian_cost_diff": round(abs(py_cost - cpp_cost), 9),
    }
