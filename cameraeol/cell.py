"""Robot cell: turn the station's capture plan into robot joint targets, and refuse a plan that is unsafe.

The station plans views as "where the target must be in the camera" (cameraeol.poses). With the target
bolted to the bench and the module on the flange, each view becomes a flange pose through the two
transforms measured at commissioning (cameraeol.handeye):

    T_base_flange = T_base_board @ inv(T_cam_board) @ inv(T_flange_cam)

check_plan() solves every view in sequence (each IK seeded by the previous solution, so the robot never
flips configuration between two views), then checks, before anything moves:
  * reach      : the IK solution really puts the flange there (< 0.05 mm, < 0.01 deg),
  * clearance  : every link origin above the bench top + margin, also along the joint-space path
                 (moveJ interpolates in joint space: a safe start and end do not make a safe path),
  * wrist      : |sin q5| > 0.05 (q5 near 0 is the wrist singularity: harmless for a point-to-point moveJ,
                 fatal for the servoJ excitation of the camera-IMU step, see camimu),
  * elbow      : |sin q3| > 0.05 (arm stretched out),
  * shoulder   : wrist centre far enough from the base axis,
  * jump       : largest joint move between consecutive views, reported (cycle time, cable wear).
A failed check names the view and the reason; the station does not start.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import ur5e
from .poses import BenchPose


def _T(R=np.eye(3), p=(0, 0, 0)) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


def pose_matrix(p: BenchPose) -> np.ndarray:
    return _T(p.R(), p.t())


@dataclass
class CellGeometry:
    """Everything in the robot base frame (metres)."""
    T_base_board: np.ndarray
    T_flange_cam: np.ndarray
    bench_z: float = 0.0                       # bench top height in the base frame (robot bolted on it)
    clearance_m: float = 0.06
    q_home: np.ndarray = field(default_factory=lambda: np.array([np.pi / 2, -1.9, 1.9, -1.55, -1.57, 0.0]))
    source: str = "nominal"                    # "nominal" (CAD) or the hand-eye file it came from

    def flange_target(self, T_cam_board: np.ndarray) -> np.ndarray:
        return self.T_base_board @ np.linalg.inv(T_cam_board) @ np.linalg.inv(self.T_flange_cam)

    @classmethod
    def demo(cls, board_w: float = 0.33, board_h: float = 0.24) -> "CellGeometry":
        """The photoreal demo cell (blender/cell_plan.py): target 1 m in front of the base, centre 0.55 m up."""
        R = np.column_stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).astype(float)
        centre = np.array([0.0, 1.0, 0.55])
        T_bb = _T(R, centre - R @ np.array([board_w / 2, board_h / 2, 0.0]))
        T_fc = _T(Rot.from_euler("z", 90, degrees=True).as_matrix(), (0, 0, 0.092))
        return cls(T_bb, T_fc)

    @classmethod
    def from_handeye(cls, path: Path, **kw) -> "CellGeometry":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.array(d["T_base_board"]), np.array(d["T_flange_cam"]), source=Path(path).name, **kw)


@dataclass
class PoseCheck:
    label: str
    q: list
    reach_mm: float
    reach_deg: float
    lowest_m: float
    path_lowest_m: float
    wrist: float
    elbow: float
    shoulder_m: float
    jump_rad: float
    problems: list

    @property
    def ok(self) -> bool:
        return not self.problems


LIMITS = {"reach_mm": 0.05, "reach_deg": 0.01, "wrist_min": 0.05, "elbow_min": 0.05, "shoulder_min_m": 0.08}


def _seeds(q_home):
    """Starting points for IK: home, elbow higher / lower, and the two wrist-flipped families."""
    q_home = np.asarray(q_home, float)
    return [q_home, q_home + [0, 0.4, -0.6, 0.2, 0, 0], q_home + [0, -0.3, 0.5, -0.2, 0, 0],
            np.array([q_home[0], -1.2, -1.9, -1.6, 1.57, 0]), np.array([q_home[0], -2.3, 2.4, -1.6, -1.57, 0]),
            np.array([q_home[0], -1.5, 1.2, 0.3, 1.57, 0])]


def _metrics(q, geom: CellGeometry):
    B = ur5e.fk_all(q)
    low = min(M[2, 3] for k, M in B.items() if k != "base") - geom.bench_z
    wc = B["wrist_2_link"][:3, 3]
    return low, abs(np.sin(q[4])), abs(np.sin(q[2])), float(np.hypot(wc[0], wc[1]))


def check_plan(geom: CellGeometry, plan: list[BenchPose], limits: dict = LIMITS) -> list[PoseCheck]:
    out, q_prev = [], np.asarray(geom.q_home, float)
    for p in plan:
        target = geom.flange_target(pose_matrix(p))
        cands = []
        for seed in (q_prev, *_seeds(geom.q_home)):
            q, e_mm, e_deg = ur5e.ik(target, seed)
            low, wr, el, sh = _metrics(q, geom)
            clean = e_mm <= limits["reach_mm"] and e_deg <= limits["reach_deg"] and low >= geom.clearance_m
            # clean solutions first, then the smallest joint motion from the previous view (no configuration flip)
            cands.append((not clean, float(np.abs(q - q_prev).sum()), q, e_mm, e_deg, low, wr, el, sh))
        cands.sort(key=lambda c: (c[0], c[1]))
        _, _, q, e_mm, e_deg, low, wr, el, sh = cands[0]
        path_low = min(_metrics(q_prev + s * (q - q_prev), geom)[0] for s in np.linspace(0, 1, 21))
        jump = float(np.abs(q - q_prev).max())
        problems = []
        if e_mm > limits["reach_mm"] or e_deg > limits["reach_deg"]:
            problems.append(f"hors d'atteinte ({e_mm:.1f} mm, {e_deg:.2f}°)")
        if low < geom.clearance_m:
            problems.append(f"bras à {low * 100:.1f} cm du banc")
        if path_low < geom.clearance_m:
            problems.append(f"trajet jusqu'à {path_low * 100:.1f} cm du banc")
        if wr < limits["wrist_min"]:
            problems.append(f"poignet proche de la singularité (|sin q5| = {wr:.2f})")
        if el < limits["elbow_min"]:
            problems.append(f"bras tendu (|sin q3| = {el:.2f})")
        if sh < limits["shoulder_min_m"]:
            problems.append(f"poignet au-dessus de l'épaule ({sh * 100:.1f} cm de l'axe)")
        out.append(PoseCheck(p.label, [round(float(v), 6) for v in q], round(e_mm, 4), round(e_deg, 5), round(low, 4),
                             round(path_low, 4), round(wr, 3), round(el, 3), round(sh, 4), round(jump, 4), problems))
        q_prev = q
    return out


def plan_report(checks: list[PoseCheck]) -> str:
    lines = [f"{'vue':<12s} {'atteinte':>9s} {'banc':>7s} {'trajet':>7s} {'poignet':>8s} {'saut':>6s}  verdict"]
    for c in checks:
        lines.append(f"{c.label:<12s} {c.reach_mm:7.3f}mm {c.lowest_m * 100:5.1f}cm {c.path_lowest_m * 100:5.1f}cm "
                     f"{c.wrist:8.2f} {np.degrees(c.jump_rad):5.0f}°  {'OK' if c.ok else '; '.join(c.problems)}")
    n_bad = sum(not c.ok for c in checks)
    lines.append(f"{len(checks) - n_bad}/{len(checks)} vues exécutables" + ("" if not n_bad else " : la station refuse de démarrer"))
    return "\n".join(lines)


def excitation_trajectory(geom: CellGeometry, centre: BenchPose, q_start, ik_hz: float = 100.0, out_hz: float = 500.0,
                          speed_frac: float = 0.8) -> dict:
    """Joint trajectory that moves the camera through camimu.excitation() around a station view, for servoJ.

    IK at ik_hz, each solution seeded by the previous one (no configuration flip), cubic interpolation to the
    RTDE rate. Checked before it is ever streamed: reach at every IK sample, joint speed under speed_frac of
    the UR5e limit, wrist away from its singularity, clearance to the bench.
    """
    from scipy.interpolate import CubicSpline
    from .camimu import EXCITATION_S, excitation
    T_cb0 = pose_matrix(centre)
    T_bc0 = np.linalg.inv(T_cb0)                                   # camera in board frame at the centre view
    ts = np.arange(0.0, EXCITATION_S + 1e-9, 1.0 / ik_hz)
    q_prev, qs, worst_mm = np.asarray(q_start, float), [], 0.0
    for t in ts:
        Rr, dp = excitation(t)
        T_bc = T_bc0 @ _T(Rr, dp)
        q, e_mm, _ = ur5e.ik(geom.T_base_board @ T_bc @ np.linalg.inv(geom.T_flange_cam), q_prev)
        worst_mm = max(worst_mm, e_mm)
        qs.append(q)
        q_prev = q
    qs = np.array(qs)
    spline = CubicSpline(ts, qs, axis=0, bc_type="clamped")
    t_out = np.arange(0.0, ts[-1] + 1e-9, 1.0 / out_hz)
    q_out, qd = spline(t_out), spline(t_out, 1)
    low = min(_metrics(q, geom)[0] for q in qs[::5])
    wrist = float(np.abs(np.sin(qs[:, 4])).min())
    peak = float(np.abs(qd).max())
    problems = []
    if worst_mm > LIMITS["reach_mm"]:
        problems.append(f"hors d'atteinte pendant l'excitation ({worst_mm:.2f} mm)")
    if peak > speed_frac * ur5e.JOINT_SPEED_MAX:
        problems.append(f"vitesse articulaire {peak:.2f} rad/s > {speed_frac * ur5e.JOINT_SPEED_MAX:.2f}")
    if wrist < 0.15:
        problems.append(f"poignet trop près de la singularité (|sin q5| min {wrist:.2f})")
    if low < geom.clearance_m:
        problems.append(f"bras à {low * 100:.1f} cm du banc")
    return {"q": q_out, "dt": 1.0 / out_hz, "duration_s": float(t_out[-1]), "peak_joint_speed": round(peak, 3),
            "wrist_min": round(wrist, 3), "lowest_m": round(float(low), 4), "reach_worst_mm": round(worst_mm, 4),
            "problems": problems, "ok": not problems}


def choose_excitation(geom: CellGeometry, plan: list[BenchPose], checks: list[PoseCheck]) -> tuple[BenchPose, dict]:
    """Try the station views from the best-conditioned (wrist far from singular, target centred) down, keep the
    first whose excitation passes every check."""
    order = sorted(range(len(plan)), key=lambda i: (plan[i].holdout, -checks[i].wrist,
                                                     abs(float(np.linalg.norm(plan[i].t()[:2])))))
    tried = []
    for i in order[:6]:
        if not checks[i].ok:
            continue
        tr = excitation_trajectory(geom, plan[i], checks[i].q)
        if tr["ok"]:
            return plan[i], tr
        tried.append(f"{plan[i].label}: {'; '.join(tr['problems'])}")
    raise RuntimeError("no view allows the camera-IMU excitation: " + " | ".join(tried))
