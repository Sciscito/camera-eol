"""Lot generation (simulation only) and the blind-test file.

blind.toml is written by the person testing the station. Example:

    [[module]]
    index = 7                  # 1-based position in the lot
    defect = "lens_decenter"   # see sim.DEFECTS
    severity = 1.0             # optional: 1.0 clearly out of spec, 0.5 near the limit

The station never reads this file: only the simulator does, to build the modules.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np

from .camera import Intrinsics
from .sim import DEFECTS, ModuleTruth, apply_defect, nominal_module


def serial_for(lot: str, i: int) -> str:
    return f"{lot}-{i:03d}"


def make_lot(lot: str, n: int, nominal: Intrinsics, seed: int, injected: list[dict] | None = None,
             n_random_defects: int = 0) -> list[ModuleTruth]:
    rng = np.random.default_rng(seed)
    modules = [nominal_module(serial_for(lot, i + 1), nominal, rng) for i in range(n)]
    plan = list(injected or [])
    if not plan and n_random_defects:
        kinds = [list(DEFECTS)[j] for j in rng.permutation(len(DEFECTS))]  # every type before any repeat
        idx = rng.permutation(np.arange(1, n + 1))[:min(n_random_defects, n)]
        for k, i in enumerate(idx):
            plan.append({"index": int(i), "defect": kinds[k % len(kinds)], "severity": 1.0})
    for item in plan:
        i = int(item["index"])
        if not 1 <= i <= n:
            raise ValueError(f"module index {i} outside the lot (1..{n})")
        apply_defect(modules[i - 1], item["defect"], float(item.get("severity", 1.0)),
                     np.random.default_rng([seed, i, len(modules[i - 1].defects)]))
    return modules


def read_blind(path: Path) -> list[dict]:
    d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    items = d.get("module", [])
    for it in items:
        if it.get("defect") not in DEFECTS:
            raise ValueError(f"unknown defect {it.get('defect')!r}; choose from {sorted(DEFECTS)}")
    return items
