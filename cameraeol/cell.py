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
    board_size: tuple = (0.33, 0.24)           # printed chessboard area, for the 180° symmetry of the views

    def flange_target(self, T_cam_board: np.ndarray) -> np.ndarray:
        return self.T_base_board @ np.linalg.inv(T_cam_board) @ np.linalg.inv(self.T_flange_cam)

    @classmethod
    def demo(cls, board_w: float = 0.33, board_h: float = 0.24) -> "CellGeometry":
        """The photoreal demo cell (blender/cell_plan.py): target 1 m in front of the base, centre 0.55 m up."""
        R = np.column_stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).astype(float)
        centre = np.array([0.0, 1.0, 0.55])
        T_bb = _T(R, centre - R @ np.array([board_w / 2, board_h / 2, 0.0]))
        T_fc = _T(Rot.from_euler("z", 90, degrees=True).as_matrix(), (0, 0, 0.092))
        return cls(T_bb, T_fc, board_size=(board_w, board_h))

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
    flipped: bool = False          # target seen rotated 180° in its own plane: same view for the calibration
    move_s: float = 0.0            # moveJ duration from the previous view (trapezoidal profile)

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


def move_time(dq, speed: float = 0.8, acc: float = 1.2) -> float:
    """moveJ duration: every joint shares the trapezoidal profile of the one that moves most."""
    d = float(np.abs(dq).max())
    return d / speed + speed / acc if d > speed * speed / acc else 2.0 * np.sqrt(d / acc)


def _wrap(q, q_prev) -> np.ndarray:
    """Joints with a ±360° range reach the same pose at q ± 2π: take the turn closest to the previous view."""
    q = np.array(q, float)
    for j in (0, 1, 3, 4, 5):                       # the elbow is limited to ±180°
        k = np.round((q_prev[j] - q[j]) / (2 * np.pi))
        if k and abs(q[j] + 2 * np.pi * k) <= ur5e.JOINT_LIMITS[j]:
            q[j] += 2 * np.pi * k
    return q


def _flip(board_size) -> np.ndarray:
    """Rotation of 180° about the target's normal through its centre. The target plane, its place in the image
    and its tilt are unchanged, only the corner ids permute: an equivalent view the robot may reach faster."""
    c = np.array([board_size[0] / 2, board_size[1] / 2, 0.0])
    return _T(Rot.from_euler("z", 180, degrees=True).as_matrix(), c) @ _T(p=-c)


def check_plan(geom: CellGeometry, plan: list[BenchPose], limits: dict = LIMITS, optimize: bool = True,
               speed: float = 0.8, acc: float = 1.2) -> list[PoseCheck]:
    """optimize: also try the 180° equivalent of each view and the equivalent turns of each joint, and keep the
    clean solution with the shortest moveJ from the previous view. optimize=False: first IK family only."""
    out, q_prev = [], np.asarray(geom.q_home, float)
    for p in plan:
        cands = []
        for flipped in ((False, True) if optimize else (False,)):
            T_cb = pose_matrix(p) @ _flip(geom.board_size) if flipped else pose_matrix(p)
            target = geom.flange_target(T_cb)
            for seed in (q_prev, *_seeds(geom.q_home)):
                q, e_mm, e_deg = ur5e.ik(target, seed)
                if optimize:
                    q = _wrap(q, q_prev)
                low, wr, el, sh = _metrics(q, geom)
                clean = e_mm <= limits["reach_mm"] and e_deg <= limits["reach_deg"] and low >= geom.clearance_m
                cost = move_time(q - q_prev, speed, acc) if optimize else float(np.abs(q - q_prev).sum())
                cands.append((not clean, cost, q, e_mm, e_deg, low, wr, el, sh, flipped))
        cands.sort(key=lambda c: (c[0], c[1]))
        _, _, q, e_mm, e_deg, low, wr, el, sh, flipped = cands[0]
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
                             round(path_low, 4), round(wr, 3), round(el, 3), round(sh, 4), round(jump, 4), problems,
                             bool(flipped), round(move_time(q - q_prev, speed, acc), 3)))
        q_prev = q
    return out


def _angdiff(b, a) -> np.ndarray:
    """Joint motion from a to b, taking the shorter turn on the ±360° joints (elbow excepted)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    for j in (0, 1, 3, 4, 5):
        d[j] = (d[j] + np.pi) % (2 * np.pi) - np.pi
    return d


def optimize_order(geom: CellGeometry, plan: list[BenchPose], speed: float = 0.8, acc: float = 1.2,
                   limits: dict = LIMITS, max_cands: int = 6, sweeps: int = 6) -> list[int]:
    """Visiting order of the views that shortens the robot's moves. The calibration does not care about the order
    (every view is solved together), the robot does. Each view has several clean joint solutions (IK families,
    180° equivalent); for a given order the best solution per view is a shortest path through layers (exact,
    dynamic programming); the order itself is improved by 2-opt and moving single views. Returns pose indices."""
    cands = []
    for p in plan:
        found = []
        for flipped in (False, True):
            T_cb = pose_matrix(p) @ _flip(geom.board_size) if flipped else pose_matrix(p)
            target = geom.flange_target(T_cb)
            for seed in _seeds(geom.q_home):
                q, e_mm, e_deg = ur5e.ik(target, seed)
                low = _metrics(q, geom)[0]
                if e_mm <= limits["reach_mm"] and e_deg <= limits["reach_deg"] and low >= geom.clearance_m:
                    if all(np.abs(_angdiff(q, f)).max() > 1e-3 for f in found):
                        found.append(q)
        cands.append(found[:max_cands] or [np.asarray(geom.q_home, float)])
    home = np.asarray(geom.q_home, float)
    cost = lambda a, b: move_time(_angdiff(b, a), speed, acc)

    def total(order):
        layer = [cost(home, q) for q in cands[order[0]]]
        for i, j in zip(order, order[1:]):
            layer = [min(layer[k] + cost(qa, qb) for k, qa in enumerate(cands[i])) for qb in cands[j]]
        return min(layer[k] + cost(q, home) for k, q in enumerate(cands[order[-1]]))

    # nearest neighbour on the best pairwise costs, then local improvements
    n = len(plan)
    best_pair = [[min(cost(a, b) for a in cands[i] for b in cands[j]) for j in range(n)] for i in range(n)]
    order, left = [], set(range(n))
    cur = min(left, key=lambda j: min(cost(home, q) for q in cands[j]))
    while left:
        order.append(cur)
        left.discard(cur)
        if left:
            cur = min(left, key=lambda j: best_pair[cur][j])
    best = total(order)
    for _ in range(sweeps):
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                trial = order[:i] + order[i:j + 1][::-1] + order[j + 1:]          # 2-opt
                t = total(trial)
                if t < best - 1e-6:
                    order, best, improved = trial, t, True
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                trial = order[:i] + order[i + 1:]
                trial.insert(j, order[i])                                          # move one view
                t = total(trial)
                if t < best - 1e-6:
                    order, best, improved = trial, t, True
        if not improved:
            break
    return [plan[k].index for k in order]


def ordered_plan(geom: CellGeometry, plan: list[BenchPose], **kw) -> list[BenchPose]:
    """The plan in the visiting order of optimize_order (same views, shorter moves)."""
    by_index = {p.index: p for p in plan}
    return [by_index[i] for i in optimize_order(geom, plan, **kw)]


def cycle_estimate(geom: CellGeometry, checks: list[PoseCheck], speed: float = 0.8, acc: float = 1.2,
                   settle_s: float = 0.25, capture_s: float = 0.12, flat_s: float = 1.5, compute_s: float = 3.0,
                   load_s: float = 6.0) -> dict:
    """Cycle time of one module on the real cell, by phase. Moves from the moveJ profile of the checked plan;
    the other phases are stated assumptions (settle, exposure + transfer of 2 averaged frames, flat field with
    the panel, solver, operator loading the nest), editable here."""
    qs = [np.asarray(geom.q_home, float)] + [np.array(c.q) for c in checks] + [np.asarray(geom.q_home, float)]
    moves = sum(move_time(qs[i + 1] - qs[i], speed, acc) for i in range(len(qs) - 1))
    n = len(checks)
    parts = {"mouvements du robot": moves, "stabilisation": n * settle_s, "prises de vue": n * capture_s,
             "champ plat": flat_s, "calcul et jugement": compute_s, "chargement du module": load_s}
    total = sum(parts.values())
    return {"parts": {k: round(float(v), 1) for k, v in parts.items()}, "total_s": round(float(total), 1),
            "per_hour": int(3600 // total), "speed": speed, "acc": acc}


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
