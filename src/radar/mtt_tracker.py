"""Multi-Target Maritime Vessel Tracker (Kalman Filter + Hungarian Association).

Links noisy multi-pass SAR/CFAR detections (with missed detections, clutter false alarms,
and dark-vessel coasting) into persistent tracks and computes MOTA / IDF1 metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackState:
    track_id: int
    x: np.ndarray  # [east_m, north_m, ve_mps, vn_mps]
    p: np.ndarray  # (4, 4) covariance
    age: int = 1
    hits: int = 1
    misses: int = 0
    is_dark: bool = False
    confirmed: bool = False
    history: List[Tuple[int, float, float]] = field(default_factory=list)


class MaritimeMTTTracker:
    """2D constant-velocity Kalman + Jonker-Volgenant/Hungarian multi-target tracker."""

    def __init__(
        self,
        dt: float = 60.0,
        gate_dist_m: float = 1500.0,
        meas_std_m: float = 45.0,
        accel_std_mps2: float = 0.08,
        max_misses: int = 3,
        min_hits: int = 2,
    ) -> None:
        self.dt = float(dt)
        self.gate_dist_m = float(gate_dist_m)
        self.max_misses = int(max_misses)
        self.min_hits = int(min_hits)
        self._next_id = 1
        self.tracks: List[TrackState] = []

        self.F = np.array(
            [
                [1.0, 0.0, self.dt, 0.0],
                [0.0, 1.0, 0.0, self.dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.R = np.eye(2, dtype=np.float64) * (meas_std_m**2)
        q = accel_std_mps2**2
        dt2, dt3, dt4 = self.dt**2, self.dt**3, self.dt**4
        self.Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )

    def _predict_all(self) -> None:
        for tr in self.tracks:
            tr.x = self.F @ tr.x
            tr.p = self.F @ tr.p @ self.F.T + self.Q
            tr.age += 1
            tr.misses += 1

    def update(
        self,
        frame_idx: int,
        detections_xy: np.ndarray,
        ais_flags: Optional[np.ndarray] = None,
    ) -> List[Dict[str, float | int | bool]]:
        """Associate frame detections (M, 2) in meters and return active confirmed tracks."""
        dets = np.asarray(detections_xy, dtype=np.float64).reshape(-1, 2)
        if ais_flags is None:
            is_dark_det = np.ones(len(dets), dtype=bool)
        else:
            is_dark_det = ~np.asarray(ais_flags, dtype=bool)

        self._predict_all()

        matched_tracks = set()
        matched_dets = set()
        if len(self.tracks) > 0 and len(dets) > 0:
            cost = np.full((len(self.tracks), len(dets)), 1e9, dtype=np.float64)
            for i, tr in enumerate(self.tracks):
                diff = dets - tr.x[:2]
                dists = np.hypot(diff[:, 0], diff[:, 1])
                cost[i] = np.where(dists <= self.gate_dist_m, dists, 1e9)
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] > self.gate_dist_m:
                    continue
                tr = self.tracks[r]
                z = dets[c]
                s_mat = self.H @ tr.p @ self.H.T + self.R
                k_gain = tr.p @ self.H.T @ np.linalg.inv(s_mat)
                tr.x = tr.x + k_gain @ (z - self.H @ tr.x)
                tr.p = (np.eye(4) - k_gain @ self.H) @ tr.p
                tr.hits += 1
                tr.misses = 0
                tr.is_dark = bool(is_dark_det[c])
                if tr.hits >= self.min_hits:
                    tr.confirmed = True
                tr.history.append((frame_idx, float(tr.x[0]), float(tr.x[1])))
                matched_tracks.add(r)
                matched_dets.add(c)

        # Spawn tentative tracks for unmatched detections
        for c in range(len(dets)):
            if c in matched_dets:
                continue
            tr = TrackState(
                track_id=self._next_id,
                x=np.array([dets[c, 0], dets[c, 1], 0.0, 0.0], dtype=np.float64),
                p=np.diag([self.R[0, 0], self.R[1, 1], 100.0, 100.0]),
                is_dark=bool(is_dark_det[c]),
                confirmed=(self.min_hits <= 1),
                history=[(frame_idx, float(dets[c, 0]), float(dets[c, 1]))],
            )
            self._next_id += 1
            self.tracks.append(tr)

        # Keep surviving tracks (coasting through brief misses)
        self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_misses]

        return [
            {
                "track_id": tr.track_id,
                "east_m": float(tr.x[0]),
                "north_m": float(tr.x[1]),
                "ve_mps": float(tr.x[2]),
                "vn_mps": float(tr.x[3]),
                "is_dark": tr.is_dark,
                "coasting": tr.misses > 0,
            }
            for tr in self.tracks
            if tr.confirmed
        ]


def compute_mota_idf1(
    gt_frames: List[Dict[int, Tuple[float, float]]],
    pred_frames: List[List[Dict[str, float | int | bool]]],
    match_dist_m: float = 250.0,
) -> Dict[str, float]:
    """Compute MOTA, ID switches, localization RMSE, and IDF1 over frame sequences."""
    total_gt = 0
    fn = 0
    fp = 0
    idsw = 0
    last_match: Dict[int, int] = {}
    match_dists: List[float] = []
    pair_counts: Dict[Tuple[int, int], int] = {}
    total_pred = 0

    for gt, preds in zip(gt_frames, pred_frames):
        gt_ids = list(gt.keys())
        total_gt += len(gt_ids)
        total_pred += len(preds)
        if not gt_ids or not preds:
            fn += len(gt_ids)
            fp += len(preds)
            continue

        cost = np.full((len(gt_ids), len(preds)), 1e9, dtype=np.float64)
        for i, gid in enumerate(gt_ids):
            gx, gy = gt[gid]
            for j, pr in enumerate(preds):
                d = float(np.hypot(float(pr["east_m"]) - gx, float(pr["north_m"]) - gy))
                if d <= match_dist_m:
                    cost[i, j] = d

        ri, ci = linear_sum_assignment(cost)
        matched_gt = set()
        matched_pr = set()
        for r, c in zip(ri, ci):
            if cost[r, c] > match_dist_m:
                continue
            gid = gt_ids[r]
            pid = int(preds[c]["track_id"])
            matched_gt.add(r)
            matched_pr.add(c)
            match_dists.append(float(cost[r, c]))
            pair_counts[(gid, pid)] = pair_counts.get((gid, pid), 0) + 1
            if gid in last_match and last_match[gid] != pid:
                idsw += 1
            last_match[gid] = pid

        fn += len(gt_ids) - len(matched_gt)
        fp += len(preds) - len(matched_pr)

    mota = 1.0 - (fn + fp + idsw) / max(total_gt, 1)
    # Greedy optimal global ID matching for IDF1
    idtp = 0
    used_g, used_p = set(), set()
    for (gid, pid), cnt in sorted(pair_counts.items(), key=lambda kv: -kv[1]):
        if gid not in used_g and pid not in used_p:
            used_g.add(gid)
            used_p.add(pid)
            idtp += cnt
    idf1 = (2.0 * idtp) / max(total_gt + total_pred, 1)
    return {
        "mota": round(float(mota), 4),
        "idf1": round(float(idf1), 4),
        "id_switches": int(idsw),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "loc_rmse_m": round(float(np.sqrt(np.mean(np.square(match_dists)))) if match_dists else 0.0, 2),
        "total_gt": int(total_gt),
    }


def simulate_maritime_mtt_benchmark(
    n_vessels: int = 8,
    n_frames: int = 24,
    dt: float = 60.0,
    det_prob: float = 0.90,
    clutter_per_frame: int = 2,
    meas_std_m: float = 45.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Run reproducible multi-vessel tracking benchmark with clutter & missed SAR passes."""
    rng = np.random.default_rng(seed)
    gt_frames: List[Dict[int, Tuple[float, float]]] = []
    pred_frames: List[List[Dict[str, float | int | bool]]] = []

    starts = rng.uniform(-6000.0, 6000.0, size=(n_vessels, 2))
    vels = rng.uniform(-7.5, 7.5, size=(n_vessels, 2))
    ais_ok = rng.random(n_vessels) > 0.35  # ~35% dark vessels

    tracker = MaritimeMTTTracker(dt=dt, gate_dist_m=1200.0, meas_std_m=meas_std_m, max_misses=3, min_hits=2)

    for f in range(n_frames):
        gt: Dict[int, Tuple[float, float]] = {}
        dets = []
        ais_flags = []
        for v in range(n_vessels):
            pos = starts[v] + vels[v] * (f * dt)
            gt[v + 1] = (float(pos[0]), float(pos[1]))
            if rng.random() < det_prob:
                dets.append(pos + rng.normal(0.0, meas_std_m, 2))
                ais_flags.append(bool(ais_ok[v]))
        for _ in range(clutter_per_frame):
            dets.append(rng.uniform(-9000.0, 9000.0, 2))
            ais_flags.append(False)
        gt_frames.append(gt)
        pred_frames.append(tracker.update(f, np.asarray(dets) if dets else np.empty((0, 2)), np.asarray(ais_flags)))

    # Evaluate after warm-up confirmation (frame >= 1)
    return compute_mota_idf1(gt_frames[1:], pred_frames[1:], match_dist_m=250.0)
