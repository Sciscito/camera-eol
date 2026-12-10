"""Error budget: the figure of merit behaves physically (fast: synthetic corners, a few trials)."""
import numpy as np

from helpers import PRODUCT
from cameraeol import budget


def _ray(cfg, n=4):
    return float(np.median([budget.trial(PRODUCT, budget.BASE | cfg, 200 + k)["ray_arcmin"] for k in range(n)]))


def test_perfect_model_has_zero_ray_error():
    t = PRODUCT.nominal
    assert budget.ray_error_arcmin(t, t)[0] < 1e-3          # arccos rounding only


def test_error_grows_with_corner_noise_and_target_bow():
    base = _ray({})
    assert base < 3.0                                   # arcminutes, clean bench
    assert _ray({"noise_px": 0.3}) > 2.5 * base         # noise propagates roughly linearly
    assert _ray({"sag_mm": 1.0}) > 5 * base             # a bowed paper target dominates everything


def test_frontal_plan_leaves_the_image_edges_unconstrained():
    assert _ray({"plan": "frontal"}, n=2) > 20 * _ray({}, n=2)
