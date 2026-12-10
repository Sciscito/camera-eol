"""Pinhole camera with Brown-Conrady distortion (OpenCV convention).

Pixel coordinates follow OpenCV: the centre of pixel (0, 0) is at (0.0, 0.0).
Distortion vector order: k1, k2, p1, p2, k3.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def dist(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @classmethod
    def from_opencv(cls, size: tuple[int, int], K: np.ndarray, dist: np.ndarray) -> "Intrinsics":
        d = np.zeros(5)
        flat = np.asarray(dist, dtype=float).ravel()
        d[: min(5, flat.size)] = flat[:5]
        return cls(int(size[0]), int(size[1]), float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]),
                   *map(float, d))

    def project(self, pts_cam: np.ndarray) -> np.ndarray:
        """Project Nx3 points given in the camera frame to Nx2 pixels."""
        pts = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 1, 3)
        img, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), self.K(), self.dist())
        return img.reshape(-1, 2)

    def undistort_normalized(self, px: np.ndarray) -> np.ndarray:
        """Nx2 pixels -> Nx2 normalized, undistorted coordinates (x/z, y/z)."""
        pts = np.asarray(px, dtype=np.float64).reshape(-1, 1, 2)
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-12)
        und = cv2.undistortPointsIter(pts, self.K(), self.dist(), None, None, crit)
        return und.reshape(-1, 2)

    def distortion_shift(self, px: np.ndarray) -> np.ndarray:
        """Displacement (pixels) that the lens distortion applies at each given distorted pixel."""
        n = self.undistort_normalized(px)
        ideal = np.column_stack([n[:, 0] * self.fx + self.cx, n[:, 1] * self.fy + self.cy])
        return np.asarray(px, dtype=float).reshape(-1, 2) - ideal

    def horizontal_fov_deg(self) -> float:
        edge = self.undistort_normalized(np.array([[0.0, self.cy], [self.width - 1.0, self.cy]]))
        return float(np.degrees(np.arctan(abs(edge[0, 0])) + np.arctan(abs(edge[1, 0]))))
