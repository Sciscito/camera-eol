"""Camera-IMU calibration: the step that makes a camera module usable for GNSS-denied navigation.

Without GNSS, a drone estimates its motion with visual-inertial odometry (VIO): the camera says how
the scene moved, the gyroscope and accelerometer say how the body moved. The fusion only works if the
filter knows exactly how the camera is rotated relative to the IMU and how their clocks are offset.
A rotation error makes the two sensors disagree on every turn; the filter absorbs it as a false
rotation and the position drifts. A time offset does the same on every fast manoeuvre.

What this module estimates, from a short excitation of the module in front of the target:
  * R_ic   rotation camera -> IMU (3 parameters)       from angular velocities, Kabsch + least squares
  * td     IMU clock minus camera clock                from cross-correlation of |omega|, then refined
  * b_g    gyroscope bias (3 parameters)               jointly with R_ic and td
with 1-sigma uncertainties from the Jacobian, and acceptance limits.

What it does NOT estimate (said plainly): the translation between camera and IMU (lever arm). It needs
accelerometer data and a continuous-time trajectory (B-splines, as in Kalibr); it is taken from the
mechanical drawing here. Accelerometer scale and misalignment, gyro scale, rolling shutter: not modelled.

The camera side uses the station's own pieces: the target detector, PnP with the intrinsics the station
just calibrated. The IMU side is simulated (gyro noise density of a BMI088-class part).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

# ------------------------------------------------------------------------------------------------ limits
LIMITS = {
    "mount_deviation_max_deg": 2.0,    # |R_ic vs drawing|: beyond this the IMU is mis-mounted (assembly defect)
    "rotation_sigma_max_deg": 0.10,    # the measurement itself must be this good to be written to the module
    "time_offset_max_ms": 20.0,        # |td|: beyond this the timestamp path is broken (driver, sync line)
    "time_offset_sigma_max_ms": 0.5,
    "residual_rms_max_rad_s": 0.03,    # gyro vs camera angular velocity after alignment
    "min_pairs": 120,                  # consecutive valid frame pairs
}


# ------------------------------------------------------------------------------------------------ excitation
EXCITATION_S = 10.0


def excitation(t: float) -> tuple[np.ndarray, np.ndarray]:
    """Relative rotation and translation (camera frame) of the module at time t of the excitation.

    Three incommensurate frequencies per axis so that every axis is excited and the rotation is observable;
    1 s ramps at both ends so the robot starts and stops smoothly. Peak rates stay below ~1.5 rad/s.
    """
    ramp = min(1.0, t / 1.0, (EXCITATION_S - t) / 1.0)
    ramp = max(ramp, 0.0)
    ang = ramp * np.radians([12 * np.sin(2 * np.pi * 0.55 * t), 10 * np.sin(2 * np.pi * 0.83 * t + 1.0),
                             14 * np.sin(2 * np.pi * 0.37 * t + 2.0)])
    dpos = ramp * np.array([0.05 * np.sin(2 * np.pi * 0.29 * t), 0.04 * np.sin(2 * np.pi * 0.47 * t + 0.5),
                            0.05 * np.sin(2 * np.pi * 0.23 * t + 1.5)])
    return Rot.from_euler("xyz", ang).as_matrix(), dpos


# ------------------------------------------------------------------------------------------------ IMU model
@dataclass
class ImuSpec:
    rate_hz: float = 400.0
    gyro_noise_density: float = np.radians(0.014)   # rad/s/sqrt(Hz), BMI088 datasheet order of magnitude
    bias_sigma: float = np.radians(0.3)             # turn-on bias spread, rad/s


@dataclass
class ImuTruth:
    R_ci: np.ndarray        # IMU axes expressed in the camera frame
    bias: np.ndarray        # rad/s
    td: float               # s, IMU clock - camera clock


def body_rate(R_of_t, t: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """Angular velocity in the body frame, by central differences of the rotation."""
    out = np.empty((len(t), 3))
    for i, ti in enumerate(t):
        Ra, Rb = R_of_t(ti - h), R_of_t(ti + h)
        out[i] = Rot.from_matrix(Ra.T @ Rb).as_rotvec() / (2 * h)
    return out


def simulate_gyro(R_wc_of_t, duration: float, truth: ImuTruth, spec: ImuSpec, rng: np.random.Generator):
    """Gyro samples stamped by the IMU clock. tau = true time; stamp = tau + td."""
    tau = np.arange(0.0, duration, 1.0 / spec.rate_hz)
    w_c = body_rate(R_wc_of_t, tau)
    w_i = (truth.R_ci.T @ w_c.T).T + truth.bias
    w_i += rng.normal(0.0, spec.gyro_noise_density * np.sqrt(spec.rate_hz), w_i.shape)
    return tau + truth.td, w_i


# ------------------------------------------------------------------------------------------------ estimator
def camera_rates(t: np.ndarray, R_wc: list[np.ndarray], max_gap: float = 0.05):
    """Mean body angular velocity between consecutive camera poses. Returns (t0, t1, omega)."""
    t0, t1, w = [], [], []
    for k in range(len(t) - 1):
        dt = t[k + 1] - t[k]
        if dt <= 0 or dt > max_gap:
            continue
        t0.append(t[k])
        t1.append(t[k + 1])
        w.append(Rot.from_matrix(R_wc[k].T @ R_wc[k + 1]).as_rotvec() / dt)
    return np.array(t0), np.array(t1), np.array(w)


class GyroIntegral:
    """Cumulative integral of the gyro, so that the mean rate over any interval is one subtraction."""

    def __init__(self, t: np.ndarray, w: np.ndarray):
        self.t = t
        dt = np.diff(t)
        self.G = np.vstack([np.zeros(3), np.cumsum(0.5 * (w[1:] + w[:-1]) * dt[:, None], axis=0)])

    def mean(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        Ga = np.column_stack([np.interp(a, self.t, self.G[:, i]) for i in range(3)])
        Gb = np.column_stack([np.interp(b, self.t, self.G[:, i]) for i in range(3)])
        return (Gb - Ga) / (b - a)[:, None]


def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """R minimising sum |b - R a|^2."""
    H = a.T @ b
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def estimate(cam_t: np.ndarray, cam_R_wc: list[np.ndarray], imu_t: np.ndarray, gyro: np.ndarray,
             td_search: float = 0.05) -> dict:
    t0, t1, w_c = camera_rates(cam_t, cam_R_wc)
    if len(w_c) < 10:
        raise ValueError("not enough consecutive camera poses")
    gi = GyroIntegral(imu_t, gyro)
    valid = lambda td: (t0 + td > imu_t[0]) & (t1 + td < imu_t[-1])
    # 1. time offset: |omega| does not depend on the unknown rotation
    grid = np.arange(-td_search, td_search + 1e-9, 0.0005)
    nc = np.linalg.norm(w_c, axis=1)
    score = []
    for td in grid:
        m = valid(td)
        ni = np.linalg.norm(gi.mean(t0[m] + td, t1[m] + td), axis=1)
        a, b = nc[m] - nc[m].mean(), ni - ni.mean()
        score.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
    score = np.array(score)
    k = int(np.argmax(score))
    td0 = float(grid[k])
    if 0 < k < len(grid) - 1:   # parabolic refinement
        y0, y1, y2 = score[k - 1], score[k], score[k + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            td0 += 0.5 * (y0 - y2) / den * 0.0005
    # 2. rotation and bias, alternating
    m = valid(td0)
    w_i = gi.mean(t0[m] + td0, t1[m] + td0)
    b = np.zeros(3)
    for _ in range(10):
        R = kabsch(w_c[m], w_i - b)
        b = (w_i - (R @ w_c[m].T).T).mean(axis=0)
    # 3. joint refinement (rotation, bias, time offset)
    def res(x):
        Rx = Rot.from_rotvec(x[:3]).as_matrix()
        mm = valid(x[6])
        r = gi.mean(t0 + x[6], t1 + x[6]) - (Rx @ w_c.T).T - x[3:6]
        r[~mm] = 0.0
        return r.ravel()
    x0 = np.concatenate([Rot.from_matrix(R).as_rotvec(), b, [td0]])
    sol = least_squares(res, x0, x_scale=np.array([1e-3] * 3 + [1e-3] * 3 + [1e-3]), xtol=1e-14, ftol=1e-14)
    r = sol.fun.reshape(-1, 3)
    R_ic = Rot.from_rotvec(sol.x[:3]).as_matrix()
    n_used = int(valid(sol.x[6]).sum())
    dof = max(1, 3 * n_used - 7)
    s2 = float((r ** 2).sum() / dof)
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
        sig = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        sig = np.full(7, np.inf)
    return {
        "R_ic": R_ic, "R_ci": R_ic.T, "bias": sol.x[3:6], "td": float(sol.x[6]),
        "sigma_rot_deg": float(np.degrees(np.linalg.norm(sig[:3]))), "sigma_bias": sig[3:6],
        "sigma_td": float(sig[6]), "residual_rms": float(np.sqrt((r[valid(sol.x[6])] ** 2).sum(axis=1).mean())),
        "n_pairs": n_used, "td_coarse": td0, "xcorr": {"td_ms": (grid * 1000).tolist(), "score": score.tolist()},
        "curves": {"t": ((t0 + t1) / 2).tolist(), "cam": np.linalg.norm(w_c, axis=1).tolist(),
                   "imu_raw": np.linalg.norm(gi.mean(t0, t1), axis=1).tolist(),
                   "imu_aligned": np.linalg.norm(gi.mean(t0 + sol.x[6], t1 + sol.x[6]) - sol.x[3:6], axis=1).tolist(),
                   "cam_x": w_c[:, 0].tolist(), "imu_x_raw": gi.mean(t0, t1)[:, 0].tolist(),
                   "res_raw": np.linalg.norm(gi.mean(t0, t1) - w_c, axis=1).tolist(),
                   "res_aligned": np.linalg.norm((R_ic.T @ (gi.mean(t0 + sol.x[6], t1 + sol.x[6]) - sol.x[3:6]).T).T - w_c, axis=1).tolist(),
                   "imu_x_aligned": ((R_ic.T @ (gi.mean(t0 + sol.x[6], t1 + sol.x[6]) - sol.x[3:6]).T).T)[:, 0].tolist()},
    }


def judge(est: dict, R_ci_nominal: np.ndarray = np.eye(3), limits: dict = LIMITS) -> list[dict]:
    dev = float(np.degrees(np.linalg.norm(Rot.from_matrix(R_ci_nominal.T @ est["R_ci"]).as_rotvec())))
    rows = [
        ("CAMIMU_MOUNT", "écart de montage IMU / plan", dev, 0.0, limits["mount_deviation_max_deg"], "°"),
        ("CAMIMU_ROT_SIGMA", "incertitude sur la rotation", est["sigma_rot_deg"], 0.0, limits["rotation_sigma_max_deg"], "°"),
        ("CAMIMU_TD", "décalage d'horloge |td|", abs(est["td"]) * 1000, 0.0, limits["time_offset_max_ms"], "ms"),
        ("CAMIMU_TD_SIGMA", "incertitude sur td", est["sigma_td"] * 1000, 0.0, limits["time_offset_sigma_max_ms"], "ms"),
        ("CAMIMU_RESIDUAL", "résidu gyro / caméra", est["residual_rms"], 0.0, limits["residual_rms_max_rad_s"], "rad/s"),
        ("CAMIMU_PAIRS", "paires d'images exploitables", est["n_pairs"], limits["min_pairs"], np.inf, ""),
    ]
    return [{"code": c, "label": l, "value": round(float(v), 5), "lo": lo, "hi": (None if hi == np.inf else hi),
             "unit": u, "ok": bool(lo <= v <= hi)} for c, l, v, lo, hi, u in rows]


def lateral_drift_m(rotation_error_deg: float, distance_m: float) -> float:
    """Order of magnitude only: a heading bias of e degrees held over d metres puts you d*sin(e) off track.
    A real VIO filter partly observes and corrects the extrinsic online; this is the uncorrected case."""
    return float(distance_m * np.sin(np.radians(rotation_error_deg)))


# ------------------------------------------------------------------------------------------------ full demo
def run_demo(product, truth_module, T_cb0: np.ndarray, imu_truth: ImuTruth, intr_est, seed: int = 3,
             fps: float = 30.0, exposure_s: float = 0.0015, render_images: bool = True, asl_out=None) -> dict:
    """Excite the module in front of the target, detect the target in every frame, PnP with the intrinsics
    the station measured, simulate the gyro, estimate and judge. Returns a JSON-able record."""
    from .board import Board
    from .render import Disturbance, Exposure, Optics, RayCache, TexturePyramid, expose, render_target, shading_map

    rng = np.random.default_rng(seed)
    board = Board(product.board)
    T_c0b = T_cb0
    R_wc0 = T_c0b[:3, :3].T                      # board frame = world frame
    p_wc0 = -R_wc0 @ T_c0b[:3, 3]

    def R_wc(t):
        return R_wc0 @ excitation(t)[0]

    def pose_cb(t):
        Rr, dp = excitation(t)
        Rw = R_wc0 @ Rr
        pw = p_wc0 + R_wc0 @ dp
        return Rw.T, -Rw.T @ pw

    imu_t, gyro = simulate_gyro(R_wc, EXCITATION_S, imu_truth, ImuSpec(), rng)
    intr = truth_module.intr()
    rays = RayCache(intr)
    tex, ppm = board.texture()
    pyr = TexturePyramid(tex, ppm, product.board.margin_m)
    optics = Optics(truth_module.blur_sigma_px, truth_module.shading_a, [], None)
    shade = shading_map(intr, truth_module.shading_a)
    cam_t, cam_R, n_corners, dropped = [], [], [], 0
    K, dist = intr_est.K(), intr_est.dist()
    frames = np.arange(0.0, EXCITATION_S, 1.0 / fps)
    w_true = body_rate(R_wc, frames)
    asl_frames = []
    for t, w in zip(frames, w_true):
        R, tt = pose_cb(t)
        if render_images:
            # global shutter, short exposure: residual smear = rate x exposure, in pixels at the image centre
            dist_img = Disturbance(motion_px=(float(intr.fx * w[1] * exposure_s), float(-intr.fy * w[0] * exposure_s)))
            img = expose(render_target(rays, R, tt, pyr), intr, optics, Exposure(), dist_img, rng, shade)
            if asl_out is not None:
                asl_frames.append((t, img))
            ids, corners = board.detect(img)
        else:
            P = (R @ board.corners_3d.T).T + tt
            corners = intr.project(P) + rng.normal(0, 0.08, (len(P), 2))
            ids = np.arange(len(P))
        if len(ids) < 12:
            dropped += 1
            continue
        ok, rv, tv = cv2.solvePnP(board.corners_3d[ids], corners.astype(np.float64), K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            dropped += 1
            continue
        rv, tv = cv2.solvePnPRefineLM(board.corners_3d[ids], corners.astype(np.float64), K, dist, rv, tv)
        Rcb = cv2.Rodrigues(rv)[0]
        cam_t.append(t)
        cam_R.append(Rcb.T)
        n_corners.append(len(ids))
    if asl_out is not None:
        from .camimu_io import write_asl
        write_asl(asl_out, asl_frames, imu_t, gyro)
    est = estimate(np.array(cam_t), cam_R, imu_t, gyro)
    checks = judge(est)
    rot_err = float(np.degrees(np.linalg.norm(Rot.from_matrix(imu_truth.R_ci.T @ est["R_ci"]).as_rotvec())))
    return {
        "frames": len(frames), "frames_used": len(cam_t), "frames_dropped": dropped,
        "median_corners": float(np.median(n_corners)) if n_corners else 0.0,
        "estimate": {"R_ci_euler_deg": Rot.from_matrix(est["R_ci"]).as_euler("xyz", degrees=True).round(4).tolist(),
                     "td_ms": round(est["td"] * 1000, 4), "bias_deg_s": np.degrees(est["bias"]).round(4).tolist(),
                     "sigma_rot_deg": round(est["sigma_rot_deg"], 5), "sigma_td_ms": round(est["sigma_td"] * 1000, 4),
                     "residual_rms_rad_s": round(est["residual_rms"], 5), "pairs": est["n_pairs"]},
        "truth": {"R_ci_euler_deg": Rot.from_matrix(imu_truth.R_ci).as_euler("xyz", degrees=True).round(4).tolist(),
                  "td_ms": round(imu_truth.td * 1000, 4), "bias_deg_s": np.degrees(imu_truth.bias).round(4).tolist()},
        "error": {"rotation_deg": round(rot_err, 5), "td_ms": round((est["td"] - imu_truth.td) * 1000, 4)},
        "checks": checks, "verdict": "PASS" if all(c["ok"] for c in checks) else "FAIL",
        "drift_if_uncalibrated": [{"rotation_deg": e, "distance_m": d, "lateral_m": round(lateral_drift_m(e, d), 2)}
                                  for e in (0.1, 0.5, 1.0, 2.0) for d in (100, 1000)],
        "curves": {k: (np.asarray(v)[::3].round(4).tolist()) for k, v in est["curves"].items()},
        "xcorr": est["xcorr"],
    }
