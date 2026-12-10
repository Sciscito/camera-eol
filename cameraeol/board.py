"""ChArUco calibration target: geometry, detection, and the texture used by the simulator.

Board frame: origin at the top-left corner of the chessboard area, x to the right, y down,
z into the board (the printed face looks along -z). Units: metres.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

DICTIONARIES = {"DICT_5X5_100": cv2.aruco.DICT_5X5_100, "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
                "DICT_5X5_250": cv2.aruco.DICT_5X5_250, "DICT_6X6_250": cv2.aruco.DICT_6X6_250}


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 11
    squares_y: int = 8
    square_m: float = 0.030
    marker_m: float = 0.022
    dictionary: str = "DICT_5X5_100"
    margin_m: float = 0.015  # white quiet zone printed around the chessboard
    target_id: str = "TGT-A3-001"

    @property
    def width_m(self) -> float:
        return self.squares_x * self.square_m

    @property
    def height_m(self) -> float:
        return self.squares_y * self.square_m

    def fingerprint(self) -> str:
        s = f"{self.squares_x}x{self.squares_y}|{self.square_m}|{self.marker_m}|{self.dictionary}|{self.target_id}"
        return hashlib.sha256(s.encode()).hexdigest()[:12]


class Board:
    def __init__(self, spec: BoardSpec):
        self.spec = spec
        self.dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARIES[spec.dictionary])
        self.cv_board = cv2.aruco.CharucoBoard((spec.squares_x, spec.squares_y), spec.square_m, spec.marker_m,
                                               self.dictionary)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE  # ChArUco corners are refined separately
        params.adaptiveThreshWinSizeMax = 53
        cparams = cv2.aruco.CharucoParameters()
        cparams.minMarkers = 2
        self.detector = cv2.aruco.CharucoDetector(self.cv_board, cparams, params)

    @cached_property
    def corners_3d(self) -> np.ndarray:
        """(N, 3) inner chessboard corners in the board frame, indexed by ChArUco id."""
        return np.asarray(self.cv_board.getChessboardCorners(), dtype=np.float64).reshape(-1, 3)

    @property
    def n_corners(self) -> int:
        return (self.spec.squares_x - 1) * (self.spec.squares_y - 1)

    def grid_index(self, corner_id: int) -> tuple[int, int]:
        """(row, col) of a ChArUco corner id in the inner-corner grid."""
        cols = self.spec.squares_x - 1
        return corner_id // cols, corner_id % cols

    def corner_id(self, row: int, col: int) -> int | None:
        cols, rows = self.spec.squares_x - 1, self.spec.squares_y - 1
        if 0 <= row < rows and 0 <= col < cols:
            return row * cols + col
        return None

    def detect(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids (N,), corners (N, 2)) of the ChArUco corners found in an 8-bit image."""
        corners, ids, _, _ = self.detector.detectBoard(gray)
        if ids is None or len(ids) == 0:
            return np.zeros(0, dtype=int), np.zeros((0, 2))
        ids = ids.ravel().astype(int)
        corners = corners.reshape(-1, 2).astype(np.float64)
        # The refinement window must stay inside the four squares around a corner: the ArUco markers
        # start (square - marker) / 2 from each edge, and including them biases the corner.
        win = (self.refine_half_window(corners),) * 2
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.001)
        refined = cv2.cornerSubPix(gray, corners.astype(np.float32).reshape(-1, 1, 2), win, (-1, -1), crit)
        refined = refined.reshape(-1, 2).astype(np.float64)
        # cornerSubPix can jump to a neighbouring feature on small, distant squares. Such a corner is
        # dropped: keeping the coarse interpolated position (0.3-0.5 px off) would bias the calibration.
        moved = np.linalg.norm(refined - corners, axis=1)
        keep = moved < 2.0
        ids, corners = ids[keep], refined[keep]
        order = np.argsort(ids)
        return ids[order], corners[order]

    def refine_half_window(self, corners: np.ndarray) -> int:
        if len(corners) < 2:
            return 2
        d = np.linalg.norm(corners[:, None, :] - corners[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        square_px = float(np.median(d.min(axis=1)))
        clear = (self.spec.square_m - self.spec.marker_m) / 2 / self.spec.square_m  # free band, in squares
        return int(np.clip(np.floor(0.8 * clear * square_px), 2, 6))

    def texture(self, px_per_mm: float = 10.0) -> tuple[np.ndarray, float]:
        """Reflectance texture of the printed board (float32, 0..1) and its scale in texels per metre.

        Texel (u, v) continuous coordinates map to board coordinates by
        X = u / ppm - margin, Y = v / ppm - margin.
        """
        s = self.spec
        w = int(round(s.width_m * 1000 * px_per_mm))
        h = int(round(s.height_m * 1000 * px_per_mm))
        img = self.cv_board.generateImage((w, h), marginSize=0, borderBits=1)
        m = int(round(s.margin_m * 1000 * px_per_mm))
        img = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
        # matte print: ink is not perfectly black, paper not perfectly white
        refl = (0.05 + (img.astype(np.float32) / 255.0) * (0.86 - 0.05)).astype(np.float32)
        return refl, px_per_mm * 1000.0

    def printable(self, dpi: int = 300) -> np.ndarray:
        """8-bit image to print at exactly `dpi` for a physical target of the specified size."""
        ppmm = dpi / 25.4
        s = self.spec
        w = int(round(s.width_m * 1000 * ppmm))
        h = int(round(s.height_m * 1000 * ppmm))
        img = self.cv_board.generateImage((w, h), marginSize=0, borderBits=1)
        m = int(round(s.margin_m * 1000 * ppmm))
        return cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
