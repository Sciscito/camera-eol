"""Capture plan: where the target sits relative to the camera for each view.

A good plan puts corners in every region of the image (to constrain distortion), at several
depths, and with strong tilts (to decouple focal length from distance). The 'frontal' plan is the
classic hand-held mistake: low reprojection error, large uncertainty on the focal length.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .board import BoardSpec
from .camera import Intrinsics


@dataclass(frozen=True)
class BenchPose:
    """Target pose in the camera frame (board -> camera)."""
    index: int
    rvec: tuple[float, float, float]
    tvec: tuple[float, float, float]
    label: str
    holdout: bool = False

    def R(self) -> np.ndarray:
        return cv2.Rodrigues(np.asarray(self.rvec, dtype=np.float64))[0]

    def t(self) -> np.ndarray:
        return np.asarray(self.tvec, dtype=np.float64)


def _rot(ax: float, ay: float, az: float = 0.0) -> np.ndarray:
    Rx = cv2.Rodrigues(np.array([np.radians(ax), 0.0, 0.0]))[0]
    Ry = cv2.Rodrigues(np.array([0.0, np.radians(ay), 0.0]))[0]
    Rz = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(az)]))[0]
    return Rz @ Ry @ Rx


def _pose(i: int, nominal: Intrinsics, board: BoardSpec, aim_px: tuple[float, float], dist_m: float,
          tilt: tuple[float, float, float], label: str, holdout: bool = False) -> BenchPose:
    ray = nominal.undistort_normalized(np.array([aim_px]))[0]
    d = np.array([ray[0], ray[1], 1.0])
    d /= np.linalg.norm(d)
    centre = d * dist_m
    R = _rot(*tilt)
    t = centre - R @ np.array([board.width_m / 2, board.height_m / 2, 0.0])
    rvec = cv2.Rodrigues(R)[0].ravel()
    return BenchPose(i, tuple(map(float, rvec)), tuple(map(float, t)), label, holdout)


def calibration_plan(nominal: Intrinsics, board: BoardSpec, kind: str = "engineered") -> list[BenchPose]:
    W, H = nominal.width, nominal.height
    poses: list[BenchPose] = []
    if kind == "frontal":
        # hand-held habit: square to the target, centred, roughly the same distance
        for i, (dx, dy, dz) in enumerate([(0, 0, 0), (40, 0, 0.02), (-40, 0, -0.02), (0, 30, 0.01),
                                          (0, -30, 0), (30, 25, -0.01), (-30, -25, 0.02), (0, 0, 0.03),
                                          (20, -10, 0), (-20, 10, 0.01), (10, 10, -0.02), (-10, -10, 0),
                                          (25, 0, 0.0), (-25, 5, 0.01)]):
            poses.append(_pose(i, nominal, board, (W / 2 + dx, H / 2 + dy), 0.62 + dz, (2.0 * (i % 3 - 1), 2.0, 0),
                               f"frontal-{i}", holdout=(i % 5 == 4)))
        return poses
    # engineered plan: 3x3 image regions x tilt directions, two depths, plus centre views
    xs = [0.24 * W, 0.5 * W, 0.76 * W]
    ys = [0.27 * H, 0.5 * H, 0.73 * H]
    tilts = [(28, 0, 4), (-28, 0, -4), (0, 32, 2), (0, -32, -2), (22, 22, 0), (-22, -22, 0),
             (22, -22, 3), (-22, 22, -3)]
    i = 0
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            # tilt the target so its near edge points toward the image centre: maximal perspective
            tx = 26.0 * (1 if y < H / 2 - 1 else -1 if y > H / 2 + 1 else 0)
            ty = -30.0 * (1 if x < W / 2 - 1 else -1 if x > W / 2 + 1 else 0)
            if tx == 0 and ty == 0:
                tx, ty = tilts[i % len(tilts)][:2]
            dist = 0.50 if (r + c) % 2 == 0 else 0.60
            poses.append(_pose(i, nominal, board, (x, y), dist, (tx, ty, 3.0 * ((r + c) % 3 - 1)), f"region-{r}{c}"))
            i += 1
    for k, tl in enumerate(tilts):
        poses.append(_pose(i, nominal, board, (W / 2 + 0.08 * W * np.cos(k), H / 2 + 0.08 * H * np.sin(k)),
                           0.68 if k % 2 else 0.58, tl, f"tilt-{k}"))
        i += 1
    # held-out validation views: never used by the solver, only to check its prediction
    for k, (x, y, tl) in enumerate([(0.35 * W, 0.40 * H, (15, -20, 5)), (0.65 * W, 0.62 * H, (-18, 18, -5)),
                                    (0.30 * W, 0.68 * H, (-20, -15, 0)), (0.70 * W, 0.33 * H, (18, 20, 0))]):
        poses.append(_pose(i, nominal, board, (x, y), 0.55, tl, f"holdout-{k}", holdout=True))
        i += 1
    return poses
