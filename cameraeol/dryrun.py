"""Dry run of the production stack: the real drivers, a simulated cell behind them.

    python -m cameraeol cell dry-run --out runs/dryrun

What is real here: cell.check_plan, handeye.calibrate_hand_eye, drivers.ur_rtde.UrRtdePositioner,
drivers.lighting.CommandLighting, eeprom.CalibrationEeprom and the unchanged Station. What is simulated:
the robot controller (FakeUr: same UR5e kinematics, 0.03 mm repeatability), the light controller link,
the EEPROM chip, and the images (cameraeol.render, from the *true* cell geometry).

The point: the true cell differs from the CAD. The target stand is placed by hand (a few mm, about a
degree); the module sits in a printed nest (about a millimetre, the sensor itself is glued with some
tilt). The run shows what commissioning recovers, and what happens when it is skipped.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .board import Board
from .cell import CellGeometry, check_plan, cycle_estimate, ordered_plan
from .config import load_product
from .drivers.lighting import CommandLighting, FakeLink
from .drivers.ur_rtde import FakeUr, UrRtdePositioner
from .eeprom import CalibrationEeprom, FakeEeprom, unpack
from .cellrun import unit_boresight
from .handeye import HandEyeView, calibrate_hand_eye, commissioning_views
from .hal import CameraDevice
from .poses import calibration_plan
from .sim import BenchFaults, SimClock, SimWorld, nominal_module


def _T(R=np.eye(3), p=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


def perturb(M: np.ndarray, mm: tuple, deg: tuple) -> np.ndarray:
    return M @ _T(Rot.from_euler("xyz", deg, degrees=True).as_matrix(), np.array(mm) / 1000)


class CellCamera(CameraDevice):
    """Renders what the module sees from where the robot *really* put it, stores into a module EEPROM."""

    def __init__(self, world: SimWorld, robot: FakeUr, X_true: np.ndarray, Z_true: np.ndarray, eeprom):
        self.w, self.robot, self.X, self.Z, self.ee = world, robot, X_true, Z_true, eeprom
        self.board = Board(world.board_spec)

    def serial_number(self) -> str:
        return self.w.module.serial

    def resolution(self) -> tuple[int, int]:
        return self.w.intr.size

    def capture(self) -> np.ndarray:
        from .sim import SimCamera
        T_cb = np.linalg.inv(self.X) @ np.linalg.inv(self.robot.true_flange()) @ self.Z
        self.w.R, self.w.t, self.w.settled = T_cb[:3, :3], T_cb[:3, 3], True
        return SimCamera(self.w).capture()

    def write_calibration(self, blob: bytes) -> None:
        self.ee.write(blob)

    def read_calibration(self) -> bytes:
        return self.ee.read()


class CellLighting(CommandLighting):
    def __init__(self, world: SimWorld, link: FakeLink):
        super().__init__("fake", ["CH1 ON 80", "CH2 OFF"], ["CH1 OFF", "CH2 ON 60"], ack="OK", settle_s=0.0, link=link)
        self.w = world

    def target_mode(self) -> None:
        super().target_mode()
        self.w.mode = "target"

    def flat_field_mode(self) -> None:
        super().flat_field_mode()
        self.w.mode = "flat"


def _err(A, B):
    d = np.linalg.inv(A) @ B
    return round(float(np.linalg.norm(d[:3, 3]) * 1000), 3), round(float(np.degrees(Rot.from_matrix(d[:3, :3]).magnitude())), 4)


def run(out: Path, product_name: str = "cam-nav-a", seed: int = 11, skip_production: bool = False) -> dict:
    from .station import Station
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prod = load_product(product_name)
    board = Board(prod.board)
    rng = np.random.default_rng(seed)
    cad = CellGeometry.demo(prod.board.width_m, prod.board.height_m)
    # the real cell: stand placed by hand, module glued in its nest with some tilt
    Z_true = perturb(cad.T_base_board, (4.0, -3.0, 2.5), (0.6, -0.9, 0.7))
    X_true = perturb(cad.T_flange_cam, (0.8, -0.6, 1.1), (0.9, 0.5, -1.2))
    robot = FakeUr(repeatability_mm=0.03, seed=seed)
    faults = BenchFaults(motion_blur_prob=0.0, glare_prob=0.0)

    # ---------------------------------------------------------------- 1. commissioning (reference module)
    ref = nominal_module("REF-0001", prod.nominal, rng)
    w_ref = SimWorld(ref, prod.board, faults, SimClock())
    cam_ref = CellCamera(w_ref, robot, X_true, Z_true, CalibrationEeprom(FakeEeprom(), write_cycle_s=0.0))
    views_plan = commissioning_views(calibration_plan(prod.nominal, prod.board, prod.plan_kind))
    he_checks = check_plan(cad, views_plan)
    views_plan = [v for v, c in zip(views_plan, he_checks) if c.ok]
    pos = UrRtdePositioner("fake", cad, views_plan, settle_hold_s=0.0, rtde_c=robot, rtde_r=robot)
    he_views, he_rows = [], []
    for v in views_plan:
        pos.move_to(v)
        pos.settle()
        ids, corners = board.detect(cam_ref.capture())
        he_rows.append({"label": v.label, "corners": int(len(ids))})
        if len(ids) >= 8:
            he_views.append(HandEyeView(pos.actual_flange(), ids, corners.reshape(-1, 2)))
    he = calibrate_hand_eye(he_views, board, ref.intr())
    (out / "handeye.json").write_text(json.dumps(he.to_dict(), indent=1), encoding="utf-8")
    commissioning = {
        "views": he_rows, "result": he.to_dict(),
        "cad_error": {"camera": _err(cad.T_flange_cam, X_true), "board": _err(cad.T_base_board, Z_true)},
        "measured_error": {"camera": _err(he.T_flange_cam, X_true), "board": _err(he.T_base_board, Z_true)},
    }
    result = {"product": prod.id, "commissioning": commissioning,
              "geometry": {"X_cad": cad.T_flange_cam.tolist(), "Z_cad": cad.T_base_board.tolist(),
                           "X_true": X_true.tolist(), "Z_true": Z_true.tolist(),
                           "reference_intrinsics": ref.intrinsics, "reference_seed": ref.seed}}
    if skip_production:
        return result

    # ---------------------------------------------------------------- 2. plan check with the measured cell
    meas = CellGeometry.from_handeye(out / "handeye.json")
    plan = calibration_plan(prod.nominal, prod.board, prod.plan_kind)
    before = cycle_estimate(meas, check_plan(meas, plan, optimize=False))
    plans = {"measured": ordered_plan(meas, plan), "cad": ordered_plan(cad, plan)}
    checks = check_plan(meas, plans["measured"])
    result["plan_check"] = [c.__dict__ | {"ok": c.ok} for c in checks]
    result["cycle"] = {"plan_order": before, "optimized": cycle_estimate(meas, checks),
                       "order": [p.label for p in plans["measured"]]}

    # ---------------------------------------------------------------- 3. production unit, measured vs CAD cell
    # each module's sensor sits in its housing with its own small tilt: the boresight the station measures
    unit_tilt_deg = (0.35, -0.55, 0.25)
    X_unit_true = X_true @ _T(Rot.from_euler("xyz", unit_tilt_deg, degrees=True).as_matrix(), (0.00004, -0.00003, 0))
    truth_dev = np.linalg.inv(X_true) @ X_unit_true
    runs = {}
    for name, geom in (("measured", meas), ("cad", cad)):
        mod = nominal_module("PR-0101", prod.nominal, np.random.default_rng(seed + 1))
        w = SimWorld(mod, prod.board, faults, SimClock())
        link, chip = FakeLink(), FakeEeprom()
        robot.q = np.asarray(geom.q_home, float)
        cam = CellCamera(w, robot, X_unit_true, Z_true, CalibrationEeprom(chip, write_cycle_s=0.0))
        pos = UrRtdePositioner("fake", geom, plans[name], settle_hold_s=0.0, rtde_c=robot, rtde_r=robot)
        st = Station(prod, cam, pos, CellLighting(w, link), SimClock(), out / name, timestamp="2026-12-11T06:00:00",
                     order=[p.index for p in plans[name]])
        rec = st.run_unit()
        img = bytes(chip.mem)
        stored = unpack(img) if img[:4] == b"CEOL" else b""
        truth = mod.intr()
        est = json.loads(stored) if stored else None
        bs = unit_boresight(out / name / "units" / mod.serial, pos.log, board, geom) if est else None
        if bs:
            e_true = Rot.from_matrix(truth_dev[:3, :3]).magnitude()
            bs["truth_deg"] = round(float(np.degrees(e_true)), 4)
            bs["truth_xyz_deg"] = np.degrees(Rot.from_matrix(truth_dev[:3, :3]).as_rotvec()).round(4).tolist()
            bs["error_deg"] = round(float(np.degrees(Rot.from_matrix(
                (np.linalg.inv(geom.T_flange_cam) @ np.array(bs["T_flange_cam"]))[:3, :3].T @ truth_dev[:3, :3]).magnitude())), 4)
        runs[name] = {
            "verdict": rec["verdict"], "failures": rec["failures"],
            "checks": [{k: c[k] for k in ("label", "value", "ok")} for c in rec["checks"]],
            "views_accepted": sum(1 for c in rec.get("views", []) if c.get("accepted")) if rec.get("views") else None,
            "fx_error_px": round(est["K"][0][0] - truth.fx, 4) if est else None,
            "eeprom": {"bytes": len(img.rstrip(b"\xff")), "header_hex": img[:32].hex(" "),
                       "verified": bool(stored)},
            "light_commands": link.sent[:6], "robot_moves": robot.moves, "boresight": bs,
        }
    result["production"] = runs
    tmp = out / "dryrun.json.tmp"
    tmp.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(out / "dryrun.json")
    return result
