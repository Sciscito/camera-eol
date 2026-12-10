"""UR5e kinematics, offline: forward kinematics, inverse kinematics near a seed, clearance checks.

Geometry: the official MuJoCo Menagerie model (universal_robots_ur5e/ur5e.xml), body by body. It is the
same arm as the Universal Robots DH parameters (d1 0.1625, a2 0.425, a3 0.3922, d4 0.1333, d5 0.0997,
d6 0.0996 m), written as a chain of fixed transforms and joint axes.

Used three ways:
  * blender/cell_plan.py: the film and the photoreal camera views,
  * cameraeol.drivers.ur_rtde: to validate a whole capture plan *before* the real robot moves
    (reachability, nothing below the bench, joint-space continuity),
  * tests: hand-eye calibration is checked on poses this arm can actually reach.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot


def q_wxyz(w, x, y, z) -> np.ndarray:
    v = np.array([w, x, y, z], float)
    v /= np.linalg.norm(v)
    return Rot.from_quat([v[1], v[2], v[3], v[0]]).as_matrix()


BODIES = [  # name, position in parent, orientation in parent (wxyz), joint axis (None = fixed)
    ("base", (0, 0, 0), (0, 0, 0, -1), None),
    ("shoulder_link", (0, 0, 0.163), (1, 0, 0, 0), (0, 0, 1)),
    ("upper_arm_link", (0, 0.138, 0), (1, 0, 1, 0), (0, 1, 0)),
    ("forearm_link", (0, -0.131, 0.425), (1, 0, 0, 0), (0, 1, 0)),
    ("wrist_1_link", (0, 0, 0.392), (1, 0, 1, 0), (0, 1, 0)),
    ("wrist_2_link", (0, 0.127, 0), (1, 0, 0, 0), (0, 0, 1)),
    ("wrist_3_link", (0, 0, 0.1), (1, 0, 0, 0), (0, 1, 0)),
]
SITE = (np.array([0, 0.1, 0.0]), q_wxyz(-1, 1, 0, 0))   # attachment_site: tool flange, z out of the flange
JOINT_LIMITS = np.array([6.28, 6.28, 3.14, 6.28, 6.28, 6.28])
JOINT_SPEED_MAX = 3.14   # rad/s, UR5e (all joints)


def T(R=np.eye(3), p=(0, 0, 0)) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


def fk_all(q, base: np.ndarray = np.eye(4)) -> dict[str, np.ndarray]:
    """World transform of every body, and of the flange."""
    out, M, j = {}, base.copy(), 0
    for name, pos, quat, axis in BODIES:
        M = M @ T(q_wxyz(*quat), pos)
        if axis is not None:
            M = M @ T(Rot.from_rotvec(np.array(axis, float) * q[j]).as_matrix())
            j += 1
        out[name] = M.copy()
    out["flange"] = M @ T(SITE[1], SITE[0])
    return out


def fk(q, base: np.ndarray = np.eye(4)) -> np.ndarray:
    return fk_all(q, base)["flange"]


def pose_error(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """(translation mm, rotation deg) between two 4x4 transforms."""
    return (float(np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000),
            float(np.degrees(np.linalg.norm(Rot.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()))))


def ik(T_flange: np.ndarray, q_seed, base: np.ndarray = np.eye(4)) -> tuple[np.ndarray, float, float]:
    """Joint solution closest to the seed (least squares); returns (q, error mm, error deg)."""
    q_seed = np.asarray(q_seed, float)

    def res(q):
        F = fk(q, base)
        dp = F[:3, 3] - T_flange[:3, 3]
        dR = Rot.from_matrix(T_flange[:3, :3].T @ F[:3, :3]).as_rotvec()
        return np.concatenate([dp * 10, dR * 0.5, (q - q_seed) * 1e-3])

    r = least_squares(res, q_seed, bounds=(-JOINT_LIMITS, JOINT_LIMITS), xtol=1e-12, ftol=1e-12, max_nfev=400)
    e_mm, e_deg = pose_error(fk(r.x, base), T_flange)
    return r.x, e_mm, e_deg


def lowest_body_height(q, base: np.ndarray = np.eye(4)) -> float:
    """Height (world z) of the lowest moving body origin: a coarse 'is anything going into the bench' check."""
    B = fk_all(q, base)
    return min(M[2, 3] for k, M in B.items() if k != "base")
