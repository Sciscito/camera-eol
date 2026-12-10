"""Robot cell plan for the photoreal renders: a UR5e carries the camera module through the station's
own capture plan (cameraeol.poses), then through a camera-IMU excitation sequence.

Kinematics follow the official MuJoCo Menagerie UR5e model body by body (pos, quat, joint axis), so
the Blender scene built from the same meshes moves exactly like this file computes.

Output: blender/out/plan.json (joint angles per frame, camera pose per frame, segments).
Run from portfolio/camera-eol:  python blender/cell_plan.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cameraeol.config import load_product  # noqa: E402
from cameraeol.camimu import EXCITATION_S, excitation  # noqa: E402
from cameraeol.poses import calibration_plan  # noqa: E402

OUT = ROOT / "blender" / "out"
FPS = 30

# ---------------------------------------------------------------- UR5e: shared with the real robot driver
from cameraeol.ur5e import BODIES, T, fk_all as fk  # noqa: E402,F401  (fk returns every body + "flange")
from cameraeol.ur5e import JOINT_LIMITS as LIMITS  # noqa: E402


# ---------------------------------------------------------------- cell layout (world: z up, metres)
TABLE_H = 0.78                     # bench top
BOARD_Y = 1.00                     # target stand, 1 m in front of the robot base
BASE = T(p=(0.0, 0.0, TABLE_H))    # robot bolted on the bench
# tool: flange -> printed nest -> module; camera optical frame (x right, y down, z forward) 92 mm out on the flange axis
T_FLANGE_CAM = T(Rot.from_euler("z", 90, degrees=True).as_matrix(), (0, 0, 0.092))
# IMU on the module board, 14 mm behind the optical centre, mounted with a small (unknown to the solver) rotation
T_CAM_IMU_TRUE = T(Rot.from_euler("xyz", [0.6, -0.9, 1.4], degrees=True).as_matrix(), (0.004, -0.011, -0.014))


def board_pose(spec):
    """Target on its stand, printed face toward the robot (-y), board frame x right, y down, z into the board."""
    centre = np.array([0.0, BOARD_Y, TABLE_H + 0.55])
    R = np.column_stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).astype(float)  # x_b=+X (right seen from the robot), y_b=-Z (down), z_b=+Y
    origin = centre - R @ np.array([spec.width_m / 2, spec.height_m / 2, 0.0])
    return T(R, origin)


def solve_ik(T_target, q0):
    def res(q):
        F = fk(q, BASE)["flange"]
        dp = F[:3, 3] - T_target[:3, 3]
        dR = Rot.from_matrix(T_target[:3, :3].T @ F[:3, :3]).as_rotvec()
        return np.concatenate([dp * 10, dR * 0.5, (q - q0) * 1e-3])
    r = least_squares(res, q0, bounds=(-LIMITS, LIMITS), xtol=1e-12, ftol=1e-12, max_nfev=400)
    F = fk(r.x, BASE)["flange"]
    err_mm = np.linalg.norm(F[:3, 3] - T_target[:3, 3]) * 1000
    err_deg = np.degrees(np.linalg.norm(Rot.from_matrix(T_target[:3, :3].T @ F[:3, :3]).as_rotvec()))
    return r.x, err_mm, err_deg


def clearance_ok(q):
    """Coarse checks: every joint above the bench, flange and camera in front of the target plane."""
    B = fk(q, BASE)
    for k, M in B.items():
        if k != "base" and M[2, 3] < TABLE_H + 0.06:
            return False
    return B["flange"][1, 3] < BOARD_Y - 0.25


HOME = np.array([np.pi / 2, -1.9, 1.9, -1.55, -1.57, 0.0])   # facing +y, wrist level
SEEDS = [HOME, HOME + [0, 0.4, -0.6, 0.2, 0, 0], HOME + [0, -0.3, 0.5, -0.2, 0, 0],
         np.array([np.pi / 2, -1.2, -1.9, -1.6, 1.57, 0]), np.array([np.pi / 2, -2.3, 2.4, -1.6, -1.57, 0]),
         np.array([np.pi / 2, -1.5, 1.2, 0.3, 1.57, 0])]


def min_jerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def main():
    prod = load_product("cam-nav-a")
    plan = calibration_plan(prod.nominal, prod.board, prod.plan_kind)
    T_wb = board_pose(prod.board)
    T_cf = np.linalg.inv(T_FLANGE_CAM)

    def flange_for(T_cb):
        T_wc = T_wb @ np.linalg.inv(T_cb)
        return T_wc @ T_cf

    home = SEEDS[0]
    q_prev, solved = home.copy(), []
    for p in plan:
        T_cb = T(p.R(), p.t())
        best = None
        for seed in (q_prev, *SEEDS):
            q, e_mm, e_deg = solve_ik(flange_for(T_cb), np.asarray(seed, float))
            if e_mm < 0.05 and e_deg < 0.01 and clearance_ok(q):
                if best is None or np.abs(q - q_prev).sum() < np.abs(best - q_prev).sum():
                    best = q
        if best is None:
            raise SystemExit(f"pose {p.label}: no clean IK solution")
        solved.append((p, best))
        q_prev = best

    frames, segs = [], []
    def add_move(q0, q1, label):
        dq = np.abs(q1 - q0).max()
        n = max(8, int(np.ceil(FPS * max(0.6, dq / 0.9))))   # <= ~0.9 rad/s peak-ish, min-jerk
        start = len(frames)
        for k in range(1, n + 1):
            frames.append(q0 + (q1 - q0) * min_jerk(k / n))
        segs.append({"type": "move", "label": label, "f0": start, "f1": len(frames) - 1})

    def add_hold(q, label, seconds, **kw):
        start = len(frames)
        for _ in range(int(round(seconds * FPS))):
            frames.append(q.copy())
        segs.append({"type": "capture", "label": label, "f0": start, "f1": len(frames) - 1, **kw})

    q = home.copy()
    add_hold(q, "flat-field", 1.0)
    for p, qp in solved:
        add_move(q, qp, f"to {p.label}")
        add_hold(qp, p.label, 0.8, pose_index=p.index, holdout=p.holdout,
                 rvec=list(p.rvec), tvec=list(p.tvec))
        q = qp

    # camera-IMU excitation: the module looks at the target and rotates about all three axes, with some translation
    # excite around the station pose that keeps the wrist farthest from its singularity (J5 = 0)
    p_c, q0 = max(solved, key=lambda pq: abs(np.sin(pq[1][4])) - 0.2 * abs(pq[1][1] + 1.6))
    T_cb0 = T(p_c.R(), p_c.t())
    add_move(q, q0, "to camera-IMU")
    q = q0
    dur, start = EXCITATION_S, len(frames)
    t_axis = np.arange(int(dur * FPS)) / FPS
    for t in t_axis:
        R_rel, dpos = excitation(t)          # shared with cameraeol.camimu: the film and the estimator agree
        T_c = T_wb @ np.linalg.inv(T_cb0)
        T_c = T(T_c[:3, :3] @ R_rel, T_c[:3, 3] + T_c[:3, :3] @ dpos)
        qi, e_mm, e_deg = solve_ik(T_c @ T_cf, q)
        if e_mm > 0.1 or not clearance_ok(qi):
            B = fk(qi, BASE)
            print("  why:", {k: round(M[2, 3] - TABLE_H, 3) for k, M in B.items()}, round(B["flange"][1, 3], 3))
            raise SystemExit(f"excitation t={t:.2f}: IK {e_mm:.2f} mm")
        frames.append(qi)
        q = qi
    segs.append({"type": "imu", "label": "camera-IMU", "f0": start, "f1": len(frames) - 1})
    add_move(q, home, "home")

    # per-frame camera pose in the world (from the joints, i.e. what the robot really did)
    cams, bodies = [], []
    for qf in frames:
        B = fk(qf, BASE)
        cams.append(B["flange"] @ T_FLANGE_CAM)
        bodies.append([np.round(B[name], 6).tolist() for name, *_ in BODIES] + [np.round(B["flange"], 6).tolist()])
    vmax = np.abs(np.diff(np.array(frames), axis=0)).max() * FPS

    OUT.mkdir(parents=True, exist_ok=True)
    doc = {
        "fps": FPS, "n": len(frames), "seconds": len(frames) / FPS, "joint_speed_max_rad_s": float(vmax),
        "base": BASE.tolist(), "table_h": TABLE_H, "board": T_wb.tolist(),
        "board_spec": {"squares_x": prod.board.squares_x, "squares_y": prod.board.squares_y, "square_m": prod.board.square_m,
                       "marker_m": prod.board.marker_m, "dictionary": prod.board.dictionary, "margin_m": prod.board.margin_m},
        "flange_cam": T_FLANGE_CAM.tolist(), "cam_imu_true": T_CAM_IMU_TRUE.tolist(),
        "nominal": prod.nominal.to_dict(),
        "q": [list(map(float, x)) for x in frames],
        "cam": [c.tolist() for c in cams],
        "segments": segs,
        "bodies": [b[0] for b in BODIES] + ["flange"],
        "bodies_T": bodies,
    }
    tmp = OUT / "plan.json.tmp"
    tmp.write_text(json.dumps(doc))
    tmp.replace(OUT / "plan.json")
    print(f"{len(solved)} poses, {len(frames)} frames ({len(frames)/FPS:.1f} s), peak joint speed {vmax:.2f} rad/s")


if __name__ == "__main__":
    main()
