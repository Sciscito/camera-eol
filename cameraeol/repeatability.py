"""Type-1 gauge study of the station (Cg / Cgk as defined in VDA 5 and Bosch booklet 10).

The same module is measured n times (new noise, new robot jitter, new bench events each time).
Cg  = 0.2 T / (6 s)            repeatability against 20 % of the tolerance
Cgk = (0.1 T - |bias|) / (3 s) the same, including the bias to the reference value
Both are usually required to be >= 1.33, on at least 25 repeats (50 is usual). In simulation the
reference value is the true one. Runs judged RETEST (measurement not valid) are excluded and counted.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .config import Product
from .runner import _low_priority, golden_module, product_path, run_one, software_id
from .sim import BenchFaults


def tolerances(product: Product) -> dict:
    n, L = product.nominal, product.limits
    return {"fx": 2 * L["focal_rel_tol"] * n.fx, "fy": 2 * L["focal_rel_tol"] * n.fy,
            "cx": 2 * L["principal_point_tol_px"], "cy": 2 * L["principal_point_tol_px"],
            "k1": L["k1_max"] - L["k1_min"], "k2": L["k2_max"] - L["k2_min"]}


def study(product: Product, out: Path, runs: int = 25, faults: BenchFaults | None = None, workers: int = 4,
          timestamp: str = "", progress=print) -> dict:
    base = golden_module(product)
    faults = faults or BenchFaults()
    software = software_id()
    mods = [replace(base, serial=f"{base.serial}-R{k + 1:02d}", seed=1000 + k) for k in range(runs)]
    _low_priority()
    recs = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_low_priority) as ex:
        futs = [ex.submit(run_one, m.to_dict(), str(product_path(product)), str(out), asdict(faults), timestamp,
                          software) for m in mods]
        for k, f in enumerate(futs):
            recs.append(f.result()[0])
            progress(f"répétabilité {k + 1}/{runs}")
    valid = [r for r in recs if r["calibration"] and r["verdict"] != "RETEST"]
    T = tolerances(product)
    res = {}
    for p, tol in T.items():
        x = np.array([r["calibration"]["intrinsics"][p] for r in valid])
        ref = base.intrinsics[p]
        s = float(x.std(ddof=1))
        bias = float(x.mean() - ref)
        res[p] = {"reference": ref, "mean": float(x.mean()), "std": s, "bias": bias, "tolerance": tol,
                  "cg": 0.2 * tol / (6 * s) if s > 0 else None,
                  "cgk": (0.1 * tol - abs(bias)) / (3 * s) if s > 0 else None,
                  "values": x.tolist()}
    edge = np.array([r["sharpness"]["edge_width_px"] for r in valid])
    return {"serial": base.serial, "runs": runs, "valid_runs": len(valid), "params": res,
            "edge_width": {"mean": float(edge.mean()), "std": float(edge.std(ddof=1))},
            "cycle_mean_s": float(np.mean([r["cycle_time_s"] for r in recs]))}
