"""Cell commissioning: where is the camera on the flange, where is the target in the robot base?

The station plan says where the *target* must appear in the camera (cameraeol.poses). On a real cell the
target is bolted to the bench and the robot carries the module, so every planned view becomes a robot
target through two fixed transforms, measured once at commissioning:

    T_flange_cam   camera optical frame in the flange frame (hand-eye, "X")
    T_base_board   target frame in the robot base frame    ("Z")

    camera pose for a planned view:   T_base_cam = T_base_board @ inv(T_cam_board)
    flange target:                    T_base_flange = T_base_cam @ inv(T_flange_cam)

Method (robot-world/hand-eye, eye-in-hand):
  1. a reference module (already calibrated) on the flange, the robot shows it the target from ~15 poses
     with rotations about all three axes (pure translations carry no hand-eye information);
  2. PnP per view gives T_cam_board; the controller gives T_base_flange;
  3. closed-form initial guess: OpenCV calibrateRobotWorldHandEye (Shah 2013);
  4. refinement: one least-squares problem on the reprojection of every corner of every view, unknowns
     X and Z (12 parameters), so the result is judged in pixels, where the station works;
  5. 1-sigma uncertainties from the Jacobian, and the residual of each view (a bad robot pose stands out).

Accuracy needed: modest. A 1 mm / 0.2 deg hand-eye error only shifts where the target lands in the image;
the station's coverage check sees it. The intrinsics never depend on the hand-eye.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from .board import Board
from .camera import Intrinsics


def _T(R, t) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = np.ravel(t)
    return M


def _vec(M: np.ndarray) -> np.ndarray:
    return np.concatenate([Rot.from_matrix(M[:3, :3]).as_rotvec(), M[:3, 3]])


def _mat(v: np.ndarray) -> np.ndarray:
    return _T(Rot.from_rotvec(v[:3]).as_matrix(), v[3:6])


@dataclass
class HandEyeView:
    T_base_flange: np.ndarray    # from the robot controller (getActualTCPPose with TCP = flange)
    ids: np.ndarray              # ChArUco corner ids seen
    corners: np.ndarray          # (N, 2) pixels


@dataclass
class HandEyeResult:
    T_flange_cam: np.ndarray
    T_base_board: np.ndarray
    rms_px: float
    per_view_px: list
    sigma_cam_mm: float
    sigma_cam_deg: float
    sigma_board_mm: float
    sigma_board_deg: float
    n_views: int
    rotation_spread_deg: float           # how much the views rotate: < ~30 deg makes X poorly observable
    initial_vs_refined: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"T_flange_cam": np.round(self.T_flange_cam, 8).tolist(), "T_base_board": np.round(self.T_base_board, 8).tolist(),
                "rms_px": round(self.rms_px, 4), "per_view_px": [round(x, 4) for x in self.per_view_px],
                "sigma": {"cam_mm": round(self.sigma_cam_mm, 4), "cam_deg": round(self.sigma_cam_deg, 5),
                          "board_mm": round(self.sigma_board_mm, 4), "board_deg": round(self.sigma_board_deg, 5)},
                "n_views": self.n_views, "rotation_spread_deg": round(self.rotation_spread_deg, 1),
                "initial_vs_refined": self.initial_vs_refined}


def _pnp(board: Board, intr: Intrinsics, v: HandEyeView) -> np.ndarray:
    obj = board.corners_3d[v.ids]
    ok, rv, tv = cv2.solvePnP(obj, v.corners.astype(np.float64), intr.K(), intr.dist(), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("PnP failed")
    rv, tv = cv2.solvePnPRefineLM(obj, v.corners.astype(np.float64), intr.K(), intr.dist(), rv, tv)
    return _T(cv2.Rodrigues(rv)[0], tv)


def calibrate_hand_eye(views: list[HandEyeView], board: Board, intr: Intrinsics, min_views: int = 8) -> HandEyeResult:
    views = [v for v in views if len(v.ids) >= 8]
    if len(views) < min_views:
        raise ValueError(f"{len(views)} usable views, {min_views} needed")
    T_cb = [_pnp(board, intr, v) for v in views]
    # 1. closed form
    R_w2c = [M[:3, :3] for M in T_cb]
    t_w2c = [M[:3, 3] for M in T_cb]
    T_fb = [np.linalg.inv(v.T_base_flange) for v in views]          # base -> gripper (points from base to flange frame)
    R_b2g = [M[:3, :3] for M in T_fb]
    t_b2g = [M[:3, 3] for M in T_fb]
    R_b2w, t_b2w, R_g2c, t_g2c = cv2.calibrateRobotWorldHandEye(R_w2c, t_w2c, R_b2g, t_b2g)
    X0 = np.linalg.inv(_T(R_g2c, t_g2c))       # T_flange_cam
    Z0 = np.linalg.inv(_T(R_b2w, t_b2w))       # T_base_board

    # 2. joint refinement on pixels
    obj = [board.corners_3d[v.ids] for v in views]
    K, dist = intr.K(), intr.dist()

    def residuals(x):
        X, Z = _mat(x[:6]), _mat(x[6:])
        out = []
        for v, o in zip(views, obj):
            T_cam_board = np.linalg.inv(X) @ np.linalg.inv(v.T_base_flange) @ Z
            rv = cv2.Rodrigues(T_cam_board[:3, :3])[0]
            p, _ = cv2.projectPoints(o, rv, T_cam_board[:3, 3], K, dist)
            out.append((p.reshape(-1, 2) - v.corners).ravel())
        return np.concatenate(out)

    x0 = np.concatenate([_vec(X0), _vec(Z0)])
    sol = least_squares(residuals, x0, x_scale=np.array([1e-3] * 3 + [1e-4] * 3 + [1e-3] * 3 + [1e-4] * 3),
                        xtol=1e-14, ftol=1e-14, max_nfev=200)
    r = sol.fun.reshape(-1, 2)
    dof = max(1, sol.fun.size - 12)
    s2 = float((sol.fun ** 2).sum() / dof)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * s2
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    X, Z = _mat(sol.x[:6]), _mat(sol.x[6:])
    per, k = [], 0
    for o in obj:
        n = len(o)
        per.append(float(np.sqrt((r[k:k + n] ** 2).sum(1).mean())))
        k += n
    rots = [Rot.from_matrix(v.T_base_flange[:3, :3]) for v in views]
    spread = max(np.degrees((a.inv() * b).magnitude()) for a in rots for b in rots)
    dX = np.linalg.inv(X0) @ X
    dZ = np.linalg.inv(Z0) @ Z
    return HandEyeResult(X, Z, float(np.sqrt((r ** 2).sum(1).mean())), per,
                         float(np.linalg.norm(sig[3:6]) * 1000), float(np.degrees(np.linalg.norm(sig[0:3]))),
                         float(np.linalg.norm(sig[9:12]) * 1000), float(np.degrees(np.linalg.norm(sig[6:9]))),
                         len(views), float(spread),
                         {"cam_mm": round(float(np.linalg.norm(dX[:3, 3]) * 1000), 4),
                          "cam_deg": round(float(np.degrees(Rot.from_matrix(dX[:3, :3]).magnitude())), 5),
                          "board_mm": round(float(np.linalg.norm(dZ[:3, 3]) * 1000), 4),
                          "board_deg": round(float(np.degrees(Rot.from_matrix(dZ[:3, :3]).magnitude())), 5)})


def commissioning_views(plan, rolls_deg=(-35.0, 0.0, 35.0)):
    """Views for hand-eye: the station's own views, rolled about the optical axis so the flange turns about
    all three axes (rotation about one axis only leaves the hand-eye translation along it unobservable)."""
    from .poses import BenchPose
    out = []
    for p in plan:
        if p.holdout:
            continue
        roll = rolls_deg[len(out) % len(rolls_deg)]
        Rz = Rot.from_euler("z", roll, degrees=True).as_matrix()
        R, t = Rz @ p.R(), Rz @ p.t()
        out.append(BenchPose(len(out), tuple(map(float, Rot.from_matrix(R).as_rotvec())), tuple(map(float, t)),
                             f"he-{len(out):02d}-{p.label}"))
    return out


def boresight(views: list[HandEyeView], board: Board, intr: Intrinsics, T_base_board: np.ndarray,
              T_flange_cam_ref: np.ndarray) -> dict:
    """Per-unit optical axis alignment, measured with the robot as the instrument.

    The nest on the flange holds each module by its mounting datums, and commissioning measured the
    target in the base frame (Z). With Z fixed, the camera pose in the nest is the only unknown left in
    each production view: X_unit = inv(T_base_flange) @ Z @ inv(T_cam_board). Solved on the pixels of all
    views at once, it is the module's own sensor-to-housing alignment, the rotation a VIO filter takes as
    its camera-to-body prior. Reported as the rotation from the reference module's X (commissioning).
    """
    obj = [board.corners_3d[v.ids] for v in views]
    K, dist = intr.K(), intr.dist()

    def residuals(x):
        X = _mat(x)
        out = []
        for v, o in zip(views, obj):
            T_cb = np.linalg.inv(X) @ np.linalg.inv(v.T_base_flange) @ T_base_board
            p, _ = cv2.projectPoints(o, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, dist)
            out.append((p.reshape(-1, 2) - v.corners).ravel())
        return np.concatenate(out)

    sol = least_squares(residuals, _vec(T_flange_cam_ref), x_scale=np.array([1e-3] * 3 + [1e-4] * 3), xtol=1e-14,
                        ftol=1e-14, max_nfev=100)
    s2 = float((sol.fun ** 2).sum() / max(1, sol.fun.size - 6))
    sig = np.sqrt(np.clip(np.diag(np.linalg.pinv(sol.jac.T @ sol.jac) * s2), 0, None))
    X = _mat(sol.x)
    d = np.linalg.inv(T_flange_cam_ref) @ X
    e = Rot.from_matrix(d[:3, :3])
    return {"T_flange_cam": X.round(8).tolist(),
            "deviation_deg": round(float(np.degrees(e.magnitude())), 4),
            "deviation_xyz_deg": np.degrees(e.as_rotvec()).round(4).tolist(),
            "offset_mm": (d[:3, 3] * 1000).round(3).tolist(),
            "sigma_deg": round(float(np.degrees(np.linalg.norm(sig[:3]))), 5),
            "rms_px": round(float(np.sqrt((sol.fun.reshape(-1, 2) ** 2).sum(1).mean())), 4), "n_views": len(views)}
