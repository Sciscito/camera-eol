"""Shared test fixtures: a few simulated units, run once per test session and cached."""
from __future__ import annotations

import functools
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

from cameraeol.config import load_product  # noqa: E402
from cameraeol.runner import product_path, run_one  # noqa: E402
from cameraeol.sim import BenchFaults, apply_defect, nominal_module  # noqa: E402

PRODUCT = load_product("cam-nav-a")
TMP = Path(tempfile.mkdtemp(prefix="cameraeol-tests-"))
CLEAN = {"motion_blur_prob": 0.0, "glare_prob": 0.0, "target_stretch": (1.0, 1.0)}


@functools.lru_cache(maxsize=None)
def unit(defect: str | None = None, seed: int = 11, bench: str = "clean") -> tuple[dict, dict]:
    """Run one simulated module through the real station. Returns (station record, ground truth).
    bench="rough": the robot is often still moving at capture and the light often glares."""
    rng = np.random.default_rng(seed)
    m = nominal_module(f"TEST-{defect or 'OK'}-{seed}", PRODUCT.nominal, rng)
    if defect:
        apply_defect(m, defect, 1.0, np.random.default_rng(seed + 1))
    faults = dict(CLEAN) if bench == "clean" else {"motion_blur_prob": 0.35, "glare_prob": 0.25,
                                                    "target_stretch": (1.0, 1.0)}
    rec, _ = run_one(m.to_dict(), str(product_path(PRODUCT)), str(TMP / bench), faults, "2026-01-01T00:00:00+00:00",
                     "test")
    return rec, m.to_dict()


def unit_dir(rec: dict, bench: str = "clean") -> Path:
    return TMP / bench / "units" / rec["serial"]


class raises:
    """pytest.raises without pytest: with raises(ValueError, match="text"): ..."""

    def __init__(self, exc, match: str | None = None):
        self.exc, self.match = exc, match

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"{self.exc.__name__} not raised")
        if not issubclass(et, self.exc):
            return False
        if self.match and self.match not in str(ev):
            raise AssertionError(f"'{self.match}' not in '{ev}'")
        return True
