"""Intrinsic calibration from ChArUco views.

OpenCV's calibrateCameraExtended: Zhang's closed-form initialisation, then Levenberg-Marquardt on
the reprojection error of every corner. Parameter standard deviations come from the Jacobian at the
optimum. Views flagged as hold-out are never given to the solver: their reprojection (pose solved
with the calibrated intrinsics) checks that the model predicts images it has not seen.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .board import Board
from .camera import Intrinsics

PARAM_NAMES = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]


@dataclass
class View:
    index: int
    label: str
    holdout: bool
    ids: np.ndarray
    corners: np.ndarray


@dataclass
class CalibrationResult:
    intrinsics: Intrinsics
    sigma: dict                      # 1-sigma per parameter
    rms_px: float                    # calibration views
    holdout_rms_px: float            # validation views (never seen by the solver)
    coverage: float                  # fraction of image cells that received corners
    coverage_grid: list              # rows x cols of 0/1
    n_views: int
    n_corners: int
    per_view: list = field(default_factory=list)   # [{index, label, holdout, rms, residuals [[x,y,dx,dy]...]}]
    dropped_views: list = field(default_factory=list)


def coverage_grid(views: list[View], size: tuple[int, int], cols: int = 8, rows: int = 5) -> np.ndarray:
    W, H = size
    g = np.zeros((rows, cols), dtype=int)
    for v in views:
        if len(v.corners) == 0:
            continue
        cx = np.clip((v.corners[:, 0] / W * cols).astype(int), 0, cols - 1)
        cy = np.clip((v.corners[:, 1] / H * rows).astype(int), 0, rows - 1)
        g[cy, cx] = 1
    return g


def calibrate(views: list[View], board: Board, size: tuple[int, int], nominal: Intrinsics,
              fix_k3: bool = True, max_drop: int = 2) -> CalibrationResult:
    cal = [v for v in views if not v.holdout and len(v.ids) >= 6]
    hold = [v for v in views if v.holdout and len(v.ids) >= 6]
    if len(cal) < 4:
        raise ValueError(f"not enough usable calibration views ({len(cal)})")
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    if fix_k3:
        flags |= cv2.CALIB_FIX_K3
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-12)
    dropped: list[int] = []

    def run(vs):
        obj = [board.corners_3d[v.ids].astype(np.float32) for v in vs]
        img = [v.corners.astype(np.float32).reshape(-1, 1, 2) for v in vs]
        return cv2.calibrateCameraExtended(obj, img, size, nominal.K().copy(), nominal.dist().copy(),
                                           flags=flags, criteria=crit)

    out = run(cal)
    # robustness: a view whose error is far above the others is a capture problem, not information
    for _ in range(max_drop):
        per = np.asarray(out[7]).ravel()
        worst = int(np.argmax(per))
        if per[worst] > 3.0 * np.median(per) and per[worst] > 0.3 and len(cal) > 8:
            dropped.append(cal[worst].index)
            cal = cal[:worst] + cal[worst + 1:]
            out = run(cal)
        else:
            break
    rms, K, dist, rvecs, tvecs, std_int, _std_ext, per_view = out
    intr = Intrinsics.from_opencv(size, K, dist)
    std = np.asarray(std_int).ravel()
    sigma = {n: float(std[i]) for i, n in enumerate(PARAM_NAMES) if i < len(std)}

    per = []
    n_corners = 0
    for v, rv, tv, e in zip(cal, rvecs, tvecs, np.asarray(per_view).ravel()):
        proj, _ = cv2.projectPoints(board.corners_3d[v.ids], rv, tv, K, dist)
        res = proj.reshape(-1, 2) - v.corners
        n_corners += len(v.ids)
        per.append(_view_record(v, float(e), res))
    hold_sq, hold_n = 0.0, 0
    for v in hold:
        ok, rv, tv = cv2.solvePnP(board.corners_3d[v.ids], v.corners, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        rv, tv = cv2.solvePnPRefineLM(board.corners_3d[v.ids], v.corners, K, dist, rv, tv)
        proj, _ = cv2.projectPoints(board.corners_3d[v.ids], rv, tv, K, dist)
        res = proj.reshape(-1, 2) - v.corners
        hold_sq += float((res ** 2).sum())
        hold_n += len(v.ids)
        per.append(_view_record(v, float(np.sqrt((res ** 2).sum(1).mean())), res))
    grid = coverage_grid(cal, size)
    return CalibrationResult(intr, sigma, float(rms), float(np.sqrt(hold_sq / hold_n)) if hold_n else float("nan"),
                             float(grid.mean()), grid.tolist(), len(cal), n_corners, per, dropped)


def _view_record(v: View, rms: float, res: np.ndarray) -> dict:
    return {"index": v.index, "label": v.label, "holdout": v.holdout, "rms": rms,
            "residuals": [[round(float(x), 2), round(float(y), 2), round(float(dx), 4), round(float(dy), 4)]
                          for (x, y), (dx, dy) in zip(v.corners, res)]}
