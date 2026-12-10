"""Camera model: projecting then un-projecting a pixel must give the same pixel."""
import numpy as np

from helpers import PRODUCT


def test_project_undistort_roundtrip():
    intr = PRODUCT.nominal
    rng = np.random.default_rng(0)
    px = np.column_stack([rng.uniform(5, intr.width - 5, 500), rng.uniform(5, intr.height - 5, 500)])
    xy = intr.undistort_normalized(px)
    back = intr.project(np.column_stack([xy, np.ones(len(xy))]))
    assert np.abs(back - px).max() < 1e-6


def test_no_distortion_no_shift():
    from dataclasses import replace
    intr = replace(PRODUCT.nominal, k1=0.0, k2=0.0)
    px = np.array([[10.0, 10.0], [640.0, 400.0], [1270.0, 790.0]])
    assert np.abs(intr.distortion_shift(px)).max() < 1e-9


def test_barrel_distortion_pulls_corners_inwards():
    intr = PRODUCT.nominal                      # k1 < 0: barrel
    corner = np.array([[5.0, 5.0]])
    xy = intr.undistort_normalized(corner)     # where the ray really points
    ideal = np.array([intr.fx * xy[0, 0] + intr.cx, intr.fy * xy[0, 1] + intr.cy])
    assert np.hypot(*(ideal - [intr.cx, intr.cy])) > np.hypot(*(corner[0] - [intr.cx, intr.cy]))
