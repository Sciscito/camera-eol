"""Run the station on a real robot cell, from a cell file (config/cells/*.toml).

    python -m cameraeol cell check-plan  --cell config/cells/ur5e-eol.toml     # offline, no hardware
    python -m cameraeol cell commission  --cell ... --out runs/cell            # hand-eye with the reference module
    python -m cameraeol cell run         --cell ... --out runs/cell            # production loop, operator loads modules
    python -m cameraeol cell excite      --cell ... --out runs/cell            # camera-IMU: robot plays the excitation
    python -m cameraeol cell dry-run     --out runs/dryrun                     # all of it against simulated hardware

Order on a new cell: check-plan on the CAD, commission, check-plan on the measured cell, capability study
(`python -m cameraeol repeat`), then production. The station refuses to run without a hand-eye file
younger than the cell file, so a moved target stand cannot go unnoticed.
"""
from __future__ import annotations

import datetime as dt
import json
import tomllib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .board import Board
from .camera import Intrinsics
from .cell import CellGeometry, check_plan, choose_excitation, cycle_estimate, ordered_plan, plan_report
from .config import load_product
from .handeye import HandEyeView, boresight, calibrate_hand_eye, commissioning_views
from .poses import calibration_plan


def _T(rotvec_deg, p) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = Rot.from_rotvec(rotvec_deg, degrees=True).as_matrix()
    M[:3, 3] = p
    return M


def load_cell(path: Path) -> dict:
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    cfg["_path"] = Path(path)
    cfg["_root"] = Path(path).resolve().parent.parent.parent
    return cfg


def nominal_geometry(cfg: dict) -> CellGeometry:
    n, c = cfg["nominal"], cfg["cell"]
    return CellGeometry(_T(n["board_rotvec_deg"], n["board_origin_m"]), _T(n["flange_cam_rotvec_deg"], n["flange_cam_m"]),
                        bench_z=c.get("bench_z", 0.0), clearance_m=c.get("clearance_m", 0.06),
                        q_home=np.array(c["q_home"], float), source="CAD")


def measured_geometry(cfg: dict, out: Path) -> CellGeometry:
    he = Path(out) / cfg["cell"]["handeye"]
    if not he.exists():
        raise SystemExit(f"no hand-eye file ({he}): run `cell commission` first")
    if he.stat().st_mtime < cfg["_path"].stat().st_mtime:
        raise SystemExit("the cell file is newer than the hand-eye: re-commission (target stand or tool may have moved)")
    c = cfg["cell"]
    return CellGeometry.from_handeye(he, bench_z=c.get("bench_z", 0.0), clearance_m=c.get("clearance_m", 0.06),
                                     q_home=np.array(c["q_home"], float))


def unit_boresight(unit_dir: Path, robot_log: list[dict], board: Board, geom: CellGeometry) -> dict | None:
    """Boresight of the unit just tested, from its stored corners, its own calibration and the robot poses."""
    calib = Path(unit_dir) / "calibration.json"
    if not calib.exists():
        return None
    est = json.loads(calib.read_text(encoding="utf-8"))
    K, dk = np.array(est["K"]), np.ravel(est["dist"])
    intr = Intrinsics(est["width"], est["height"], K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dk[:5])
    z = np.load(Path(unit_dir) / "corners.npz")
    flange = {e["index"]: np.array(e["flange"]) for e in robot_log if e.get("index") is not None}
    views = [HandEyeView(flange[int(k[1:3])], z[k], z[k.replace("_ids", "_xy")].reshape(-1, 2))
             for k in z.files if k.endswith("_ids") and int(k[1:3]) in flange]
    return boresight(views, board, intr, geom.T_base_board, geom.T_flange_cam)


# ------------------------------------------------------------------------------------------ hardware
def build_robot(cfg: dict, geom: CellGeometry, plan):
    from .drivers.ur_rtde import UrRtdePositioner
    r = cfg["robot"]
    return UrRtdePositioner(r["host"], geom, plan, speed=r.get("speed", 0.8), acc=r.get("acc", 1.2))


def build_store(cfg: dict):
    s = cfg["storage"]
    if s["kind"] == "eeprom":
        from .eeprom import CalibrationEeprom, I2CBus
        return CalibrationEeprom(I2CBus(s["i2c_bus"], s["address"]), capacity=s.get("capacity", 8192))
    return None


def build_camera(cfg: dict, out: Path, product, serial: str | None = None):
    c = cfg["camera"]
    if c["driver"] == "genicam":
        from .drivers.genicam import GenICamCamera
        return GenICamCamera(c["cti"], serial, c["exposure_us"], c.get("gain_db", 0.0), build_store(cfg),
                             c.get("pixel_format", "Mono8"), c.get("average", 1))
    from .hal import UvcCamera
    return UvcCamera(c.get("uvc_index", 0), serial or input("numéro de série du module : ").strip(),
                     product.nominal.width, product.nominal.height, Path(out) / "device_store", None, c.get("average", 1))


def build_lighting(cfg: dict):
    from .drivers.lighting import CommandLighting
    li = cfg["lighting"]
    return CommandLighting(li["port"], li["target"], li["flat_field"], li.get("ack", ""), li.get("settle_s", 0.05))


# ------------------------------------------------------------------------------------------ commands
def cmd_check_plan(cfg: dict, out: Path | None) -> int:
    prod = load_product(cfg["cell"]["product"])
    plan = calibration_plan(prod.nominal, prod.board, prod.plan_kind)
    geom = nominal_geometry(cfg)
    if out is not None and (Path(out) / cfg["cell"]["handeye"]).exists():
        geom = measured_geometry(cfg, out)
    print(f"géométrie : {geom.source}")
    before = cycle_estimate(geom, check_plan(geom, plan, optimize=False))
    plan = ordered_plan(geom, plan)
    checks = check_plan(geom, plan)
    print(plan_report(checks))
    after = cycle_estimate(geom, checks)
    print(f"cycle estimé : {after['total_s']:.0f} s par module ({after['per_hour']}/h), "
          f"contre {before['total_s']:.0f} s dans l'ordre du plan ; détail {after['parts']}")
    he = check_plan(geom, commissioning_views(plan))
    print(f"vues de mise en service exécutables : {sum(c.ok for c in he)}/{len(he)}")
    return 0 if all(c.ok for c in checks) else 1


def cmd_commission(cfg: dict, out: Path) -> int:
    prod = load_product(cfg["cell"]["product"])
    board = Board(prod.board)
    ref = json.loads((cfg["_root"] / cfg["reference"]["calibration"]).read_text(encoding="utf-8"))
    K, dk = np.array(ref["K"]), np.ravel(ref["dist"])
    intr = Intrinsics(ref["width"], ref["height"], K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dk[:5])
    geom = nominal_geometry(cfg)
    views_plan = [v for v, c in zip(commissioning_views(calibration_plan(prod.nominal, prod.board, prod.plan_kind)),
                                    check_plan(geom, commissioning_views(calibration_plan(prod.nominal, prod.board,
                                                                                          prod.plan_kind)))) if c.ok]
    input(f"Module de référence {cfg['reference']['serial']} dans le nid, éclairage mire, puis Entrée... ")
    robot, cam, light = build_robot(cfg, geom, views_plan), build_camera(cfg, out, prod, cfg["reference"]["serial"]), build_lighting(cfg)
    light.target_mode()
    views = []
    try:
        for v in views_plan:
            robot.move_to(v)
            robot.settle()
            ids, corners = board.detect(cam.capture())
            print(f"  {v.label:<24s} {len(ids):3d} coins")
            if len(ids) >= 8:
                views.append(HandEyeView(robot.actual_flange(), ids, corners.reshape(-1, 2)))
        robot.home()
    finally:
        robot.close()
    he = calibrate_hand_eye(views, board, intr)
    doc = he.to_dict() | {"cell": cfg["cell"]["id"], "reference": cfg["reference"]["serial"],
                          "timestamp": dt.datetime.now().isoformat(timespec="seconds")}
    path = Path(out) / cfg["cell"]["handeye"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    tmp.replace(path)
    print(f"main-œil : {he.n_views} vues, résidu {he.rms_px:.3f} px, rotation balayée {he.rotation_spread_deg:.0f}°")
    print(f"  caméra ± {he.sigma_cam_mm:.3f} mm / {he.sigma_cam_deg:.4f}°, mire ± {he.sigma_board_mm:.3f} mm / {he.sigma_board_deg:.4f}°")
    worst = int(np.argmax(he.per_view_px))
    print(f"  vue la moins bonne : n°{worst} à {he.per_view_px[worst]:.3f} px (un écart isolé = pose robot à vérifier)")
    return 0


def cmd_run(cfg: dict, out: Path) -> int:
    from .hal import WallClock
    from .station import Station
    prod = load_product(cfg["cell"]["product"])
    board = Board(prod.board)
    geom = measured_geometry(cfg, out)
    plan = ordered_plan(geom, calibration_plan(prod.nominal, prod.board, prod.plan_kind))
    robot, light = build_robot(cfg, geom, plan), build_lighting(cfg)
    lim = cfg["cell"].get("boresight_max_deg", 1.5)
    try:
        while True:
            s = input("\nModule dans le nid ? numéro de série (vide = lu sur le module, q = fin) : ").strip()
            if s.lower() == "q":
                break
            robot.home()
            cam = build_camera(cfg, out, prod, s or None)
            try:
                robot.log.clear()
                st = Station(prod, cam, robot, light, WallClock(), Path(out), station_id=cfg["cell"]["id"],
                             order=[p.index for p in plan], timestamp=dt.datetime.now().isoformat(timespec="seconds"))
                rec = st.run_unit()
                bs = unit_boresight(Path(out) / "units" / rec["serial"], robot.log, board, geom)
                verdict = rec["verdict"]
                if bs is not None:
                    bs["limit_deg"], bs["ok"] = lim, bs["deviation_deg"] <= lim
                    (Path(out) / "units" / rec["serial"] / "boresight.json").write_text(json.dumps(bs, indent=1), encoding="utf-8")
                    if not bs["ok"] and verdict == "PASS":
                        verdict = "FAIL"
                print(f"{rec['serial']} : {verdict} {rec['failures']}"
                      + (f"  axe optique {bs['deviation_deg']:.2f}° (± {bs['sigma_deg']:.3f})" if bs else ""))
            finally:
                cam.close()
            robot.home()
    finally:
        robot.close()
    return 0


def cmd_excite(cfg: dict, out: Path) -> int:
    """Camera-IMU step on the cell: the robot plays the excitation while the module records itself."""
    prod = load_product(cfg["cell"]["product"])
    geom = measured_geometry(cfg, out)
    plan = calibration_plan(prod.nominal, prod.board, prod.plan_kind)
    checks = check_plan(geom, plan)
    centre, tr = choose_excitation(geom, plan, checks)
    print(f"excitation autour de {centre.label} : {tr['duration_s']:.0f} s, vitesse articulaire max "
          f"{tr['peak_joint_speed']} rad/s, poignet |sin q5| ≥ {tr['wrist_min']}")
    robot = build_robot(cfg, geom, [centre])
    try:
        robot.move_to(centre)
        robot.settle()
        input("Démarrer l'enregistrement caméra + IMU sur le module (format EuRoC/ASL), puis Entrée... ")
        robot.play(tr["q"], tr["dt"])
        robot.settle()
        robot.home()
    finally:
        robot.close()
    print("Arrêter l'enregistrement, puis : python -m cameraeol camimu <dossier> --calibration units/<série>/calibration.json")
    return 0


def main(args) -> int:
    cfg = load_cell(Path(args.cell))
    if args.action == "check-plan":
        return cmd_check_plan(cfg, Path(args.out) if args.out else None)
    if args.action == "commission":
        return cmd_commission(cfg, Path(args.out))
    if args.action == "run":
        return cmd_run(cfg, Path(args.out))
    if args.action == "excite":
        return cmd_excite(cfg, Path(args.out))
    raise SystemExit(args.action)
