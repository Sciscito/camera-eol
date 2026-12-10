"""Running a simulated lot: shift-start golden check, the units, then the lot statistics.

Ground truth is sealed before the first unit runs: its sha256 is written into lot.json, so anyone
can check afterwards that the truth used for verification is the one that existed before the verdicts.
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import __version__
from .config import Product, load_product
from .sim import BenchFaults, ModuleTruth, make_devices
from .station import Station


def _low_priority() -> None:
    """This PC must stay responsive (and stable) during long runs: below-normal priority, few threads."""
    import cv2
    cv2.setNumThreads(2)
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        else:
            os.nice(10)
    except Exception:
        pass


def software_id() -> str:
    """Version + commit, and '.modifie' when the station code differs from that commit: a certificate
    must never claim a version that is not the code that produced it."""
    try:
        import subprocess
        root = Path(__file__).resolve().parent.parent
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
                           cwd=root).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "cameraeol", "config"], capture_output=True,
                               text=True, timeout=5, cwd=root).stdout.strip()
        return (f"{__version__}+{h}" + (".modifie" if dirty else "")) if h else __version__
    except Exception:
        return __version__


def run_one(module: dict, product_path: str, out_dir: str, faults: dict, timestamp: str, software: str,
            plan_kind: str | None = None) -> tuple[dict, list]:
    product = load_product(product_path)
    m = ModuleTruth.from_dict(module)
    f = BenchFaults(**faults)
    cam, pos, light, clock, world = make_devices(m, product.board, f)
    st = Station(product, cam, pos, light, clock, Path(out_dir), timestamp=timestamp, software=software,
                 plan_kind=plan_kind)
    try:
        rec = st.run_unit()
    except Exception as e:          # one broken unit must not take the lot down: it gets a record
        rec = error_record(m.serial, f"{type(e).__name__}: {e}", product, software, timestamp, Path(out_dir))
    return rec, world.log


def error_record(serial: str, msg: str, product: Product, software: str, timestamp: str, out_dir: Path) -> dict:
    rec = {"serial": serial, "verdict": "RETEST", "failures": [], "checks": [], "calibration": None,
           "sharpness": {"edge_sigma_px": None, "edge_width_px": None, "mtf50_cpp": None},
           "flat": {"relative_illumination": None, "blemishes": [], "hot_pixels": 0, "hot_pixel_list": [], "mean_dn": None},
           "views": [], "events": [{"t": 0.0, "step": "error", "msg": msg, "level": "error"}], "cycle_time_s": 0.0,
           "compute_s": 0.0, "station": "EOL-CAM-01", "software": software, "product": product.id,
           "limits_sha256": product.sha256, "timestamp": timestamp, "files": {}, "error": msg}
    d = out_dir / "units" / serial
    d.mkdir(parents=True, exist_ok=True)
    (d / "unit.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return rec


def golden_module(product: Product, seed: int = 424242) -> ModuleTruth:
    """The reference module. Its optics are fixed; the seed only changes the capture noise and bench
    jitter, so each shift measures it afresh instead of replaying the same images."""
    g = product.golden
    n = product.nominal
    intr = {"width": n.width, "height": n.height, "fx": g["fx"], "fy": g["fy"], "cx": g["cx"], "cy": g["cy"],
            "k1": g["k1"], "k2": g["k2"], "p1": g["p1"], "p2": g["p2"], "k3": 0.0}
    return ModuleTruth(g["serial"], intr, 0.52, 0.33, [], [], [], seed)


def golden_check(product: Product, out_dir: Path, faults: BenchFaults, timestamp: str, software: str) -> dict:
    """Measure the reference module and compare with its reference values (control limits)."""
    seed = int(hashlib.sha256(timestamp.encode()).hexdigest()[:8], 16)
    rec, _ = run_one(golden_module(product, seed).to_dict(), str(product_path(product)), str(out_dir), asdict(faults),
                     timestamp, software)
    g = product.golden
    c = rec["calibration"]
    if c is None:
        return {"ok": False, "reason": "étalon non mesurable", "record": rec}
    m = c["intrinsics"]
    items = [("fx", m["fx"] - g["fx"], g["control_fx_px"]), ("fy", m["fy"] - g["fy"], g["control_fx_px"]),
             ("cx", m["cx"] - g["cx"], g["control_pp_px"]), ("cy", m["cy"] - g["cy"], g["control_pp_px"]),
             ("k1", m["k1"] - g["k1"], g["control_k1"])]
    deltas = [{"param": p, "delta": float(d), "limit": float(lim), "ok": bool(abs(d) <= lim)} for p, d, lim in items]
    in_limits = all(d["ok"] for d in deltas)
    ok = in_limits and rec["verdict"] == "PASS"      # a golden that fails anything means the bench is suspect
    reason = "" if ok else ("dérive du banc : ligne arrêtée" if not in_limits
                            else f"l'étalon ne passe pas ({rec['verdict']} {', '.join(rec['failures'])}) : ligne arrêtée")
    return {"ok": ok, "serial": g["serial"], "deltas": deltas, "verdict": rec["verdict"], "failures": rec["failures"],
            "rms_px": c["rms_px"], "reason": reason}


def product_path(product: Product) -> Path:
    from .config import PRODUCTS
    return PRODUCTS / product.path


def run_lot(product: Product, lot: str, modules: list[ModuleTruth], out: Path, faults: BenchFaults,
            timestamp: str, truth_source: str, workers: int = 4, ignore_golden: bool = False, progress=print,
            shift: dict | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    sealed = out / "_sealed"
    sealed.mkdir(exist_ok=True)
    truth_bytes = json.dumps([m.to_dict() for m in modules], indent=1, ensure_ascii=False, sort_keys=True).encode()
    (sealed / "truth.json").write_bytes(truth_bytes)
    software = software_id()
    lot_doc = {"lot": lot, "product": product.id, "product_description": product.description,
               "limits_sha256": product.sha256, "limits": product.limits, "nominal": product.nominal.to_dict(),
               "software": software, "timestamp": timestamp, "station": "EOL-CAM-01",
               "truth_sha256": hashlib.sha256(truth_bytes).hexdigest(), "truth_source": truth_source,
               "faults": asdict(faults), "n": len(modules), "shift": shift, "ignore_golden": ignore_golden}
    _write(out / "lot.json", lot_doc)
    progress(f"vérité scellée : sha256 {lot_doc['truth_sha256'][:16]}")

    _low_priority()
    progress("contrôle de l'étalon en début de poste...")
    golden = golden_check(product, out / "golden", faults, timestamp, software)
    lot_doc["golden"] = golden
    progress("étalon : " + ("OK" if golden["ok"] else "HORS LIMITES, " + golden["reason"]))
    if not golden["ok"] and not ignore_golden:
        lot_doc["bench_locked"] = True
        _write(out / "lot.json", lot_doc)
        return lot_doc

    records, bench_log = [], {}
    pp = str(product_path(product))
    with ProcessPoolExecutor(max_workers=workers, initializer=_low_priority) as ex:
        futs = [ex.submit(run_one, m.to_dict(), pp, str(out), asdict(faults), timestamp, software) for m in modules]
        for k, f in enumerate(futs):
            rec, log = f.result()
            records.append(rec)
            bench_log[rec["serial"]] = log
            progress(f"[{k + 1}/{len(modules)}] {rec['serial']} {rec['verdict']}"
                     + (f" ({', '.join(rec['failures'])})" if rec["failures"] else ""))
    _write(sealed / "bench_events.json", bench_log)
    lot_doc["units"] = [r["serial"] for r in records]
    lot_doc["summary"] = summarize(records, product)
    _write(out / "lot.json", lot_doc)
    return lot_doc


def summarize(records: list[dict], product: Product) -> dict:
    v = [r["verdict"] for r in records]
    n = len(records)
    cyc = [r["cycle_time_s"] for r in records]
    retakes = sum(sum(1 for a in u["attempts"] if not a["ok"]) for r in records for u in r["views"])
    passed = [r for r in records if r["verdict"] == "PASS" and r["calibration"]]
    nom = product.nominal
    L = product.limits
    spec = {"fx": (nom.fx * (1 - L["focal_rel_tol"]), nom.fx * (1 + L["focal_rel_tol"])),
            "cx": (nom.cx - L["principal_point_tol_px"], nom.cx + L["principal_point_tol_px"]),
            "cy": (nom.cy - L["principal_point_tol_px"], nom.cy + L["principal_point_tol_px"]),
            "k1": (L["k1_min"], L["k1_max"]), "k2": (L["k2_min"], L["k2_max"])}
    # Cpk on the modules judged conforming: a truncated sample (rejects removed), so it reads optimistic;
    # with ~40 modules its own uncertainty is about +/-0.2. Indicative only.
    cpk = {}
    for p, (lo, hi) in spec.items():
        x = np.array([r["calibration"]["intrinsics"][p] for r in passed])
        if len(x) >= 8:
            mu, s = float(x.mean()), float(x.std(ddof=1))
            cpk[p] = {"mean": mu, "std": s, "lsl": lo, "usl": hi, "cpk": min(hi - mu, mu - lo) / (3 * s) if s > 0 else None}
    fail_codes: dict[str, int] = {}
    for r in records:
        for c in r["failures"]:
            fail_codes[c] = fail_codes.get(c, 0) + 1
    return {"n": n, "pass": v.count("PASS"), "fail": v.count("FAIL"), "retest": v.count("RETEST"),
            "first_pass_yield": v.count("PASS") / n if n else 0.0,
            "cycle_mean_s": float(np.mean(cyc)) if cyc else 0.0, "cycle_p95_s": float(np.percentile(cyc, 95)) if cyc else 0.0,
            "frames_retaken": int(retakes), "failure_codes": fail_codes, "cpk": cpk}


def load_records(out: Path) -> list[dict]:
    lot = json.loads((out / "lot.json").read_text(encoding="utf-8"))
    return [json.loads((out / "units" / s / "unit.json").read_text(encoding="utf-8")) for s in lot.get("units", [])]


def _write(path: Path, doc) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=_np), encoding="utf-8")
    tmp.replace(path)


def _np(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
