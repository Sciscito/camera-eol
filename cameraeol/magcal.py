"""Magnetometer calibration on the same robot cell: hard iron, soft iron, mounting rotation, and the trap of
calibrating a sensor while it is bolted to a robot.

Without GNSS, the magnetometer is what gives the drone its heading when it hovers or flies straight
(the gyroscope drifts, the camera needs texture). It only gives a heading once its errors are removed:
  * hard iron   b      a constant field added by magnetised parts that move with the sensor (screws, inserts,
                       a speaker, a motor magnet); measured field = true field + b
  * soft iron   A      iron near the sensor that bends and scales the field, plus the sensor's own scale and
                       axis errors; the sphere of possible readings becomes an ellipsoid
  * mount       R_mb   how the sensor is rotated relative to the body (camera) frame
Model, sensor frame:  m = A R_mb R_wb^T h_w + b + noise,   R_wb the body orientation known from the robot.

The robot trap. Anything rigidly attached to the flange (nest, screws, any magnetised part of the wrist that turns
with the flange) adds a constant vector in the sensor frame: it is indistinguishable from the module's own hard iron.
Calibrated on the robot, the module would leave with the robot's field baked in. So the cell measures the flange
contribution once, at commissioning, with a reference module whose hard iron is known (calibrated off-robot, on a
non-magnetic turntable), and subtracts it from every production module.

Coverage. The 21 camera views all face the target: the field directions they give span only part of the sphere and
the ellipsoid is poorly determined. A short wrist sequence at the centre view fills it (tips from 80° up to 80° down,
a full turn of the last joint at each tip). Its robot trajectory is not yet run through the plan checker of cell.py. The station measures the coverage and
the parameter uncertainties, and refuses to write a calibration it cannot trust.

What is assumed here, said plainly: field magnitude and inclination of the cell (to be measured on site; values below
are typical of central Europe), sensor noise, flange field strength. The robot's own field that changes with the arm
configuration (motors of the base and elbow) is not modelled; it is why a real cell keeps the module far from them
or uses a non-magnetic extension.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import polar
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

LIMITS = {
    "coverage_min": 0.08,             # smallest eigenvalue of the field-direction scatter (uniform sphere: 0.33)
    "hard_iron_sigma_max_ut": 0.3,    # the measurement must be this good to be written
    "residual_rms_max_ut": 0.5,       # |corrected field| vs local field, after calibration
    "hard_iron_max_ut": 40.0,         # module's own hard iron: beyond, a magnetised part sits near the sensor
    "soft_iron_max": 1.10,            # ratio of the ellipsoid axes
    "mount_deviation_max_deg": 2.0,   # sensor axes vs drawing
    "heading_p95_max_deg": 1.0,       # what navigation sees, over level-ish attitudes
}


@dataclass
class Site:
    """Local field of the cell. To be measured on site with a reference sensor; these are assumptions."""
    magnitude_ut: float = 47.0
    inclination_deg: float = 63.0
    declination_deg: float = 2.0

    def h_w(self) -> np.ndarray:        # world frame: x north-ish, y west, z up
        i, d = np.radians(self.inclination_deg), np.radians(self.declination_deg)
        return self.magnitude_ut * np.array([np.cos(i) * np.cos(d), -np.cos(i) * np.sin(d), -np.sin(i)])


@dataclass
class MagTruth:
    hard_iron_ut: np.ndarray                         # module's own
    soft_iron: np.ndarray                            # 3x3, near identity
    R_mb: np.ndarray                                 # body -> sensor mounting rotation
    flange_ut: np.ndarray = field(default_factory=lambda: np.zeros(3))   # constant field of the flange, sensor frame
    noise_ut: float = 0.15

    @classmethod
    def draw(cls, rng: np.random.Generator, hard=12.0, soft=0.015, mount_deg=0.8, flange=(0.0, 0.0, 0.0)):
        S = rng.normal(0, soft, (3, 3))
        return cls(rng.normal(0, hard / np.sqrt(3), 3), np.eye(3) + (S + S.T) / 2,
                   Rot.from_rotvec(np.radians(rng.normal(0, mount_deg / np.sqrt(3), 3))).as_matrix(),
                   np.asarray(flange, float))


def flange_field_ut(moment_am2: float, distance_m: float, axis=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Field of a magnetic dipole seen on its axis at distance d (constant in the sensor frame: it turns with it)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    return 1e6 * 1e-7 * 2 * moment_am2 / distance_m ** 3 * a        # tesla -> microtesla


def measure(truth: MagTruth, R_wb: list[np.ndarray], site: Site, rng: np.random.Generator,
            on_robot: bool = True) -> np.ndarray:
    h = site.h_w()
    m = [truth.soft_iron @ truth.R_mb @ R.T @ h + truth.hard_iron_ut + (truth.flange_ut if on_robot else 0)
         for R in R_wb]
    return np.array(m) + rng.normal(0, truth.noise_ut, (len(R_wb), 3))


# ------------------------------------------------------------------------------------------------ orientations
# target frame (x right, y down, z into the board) in the world frame (x north, y west, z up): the board stands
# vertical, facing south, so the cameras look north
R_WORLD_TARGET = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def plan_orientations(poses, magnetometer_sequence: bool = True, steps: int = 12) -> list[np.ndarray]:
    """Body (camera) orientations in the world frame: each view of the plan, then, if asked, the magnetometer
    sequence at the centre view: the wrist tips the module from looking 80° up to 80° down in 20° steps, and at
    each tip the last joint makes a full turn (readings every 30°). The camera does not need to see the target."""
    out = [R_WORLD_TARGET @ p.R().T for p in poses]
    if magnetometer_sequence:
        centre = next(p for p in poses if p.label == "region-11")
        R0 = R_WORLD_TARGET @ centre.R().T
        for tip in range(-80, 81, 20):
            for a in np.arange(steps) * 360 / steps:
                out.append(R0 @ Rot.from_euler("xz", [tip, a], degrees=True).as_matrix())
    return out


def coverage(m: np.ndarray) -> float:
    """Smallest eigenvalue of the scatter of measured directions about their centre (0.33 = whole sphere)."""
    c = m - m.mean(0)
    u = c / np.linalg.norm(c, axis=1, keepdims=True)
    return float(np.linalg.eigvalsh(u.T @ u / len(u))[0])


# ------------------------------------------------------------------------------------------------ estimation
def _upper(x):
    return np.array([[x[0], x[1], x[2]], [0, x[3], x[4]], [0, 0, x[5]]])


def fit_ellipsoid(m: np.ndarray, magnitude_ut: float) -> dict:
    """Hard iron b and soft-iron correction C (upper triangular) such that |C (m - b)| = |h|, with uncertainties."""
    # algebraic start: m^T Q m + p^T m + 1 = 0, Q symmetric
    x, y, z = m.T
    D = np.column_stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, x, y, z])
    v = np.linalg.lstsq(D, -np.ones(len(m)), rcond=None)[0]
    Q = np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])
    b0 = -0.5 * np.linalg.solve(Q, v[6:])
    k = b0 @ Q @ b0 - 1.0
    Qn = Q / k
    try:
        L = np.linalg.cholesky(Qn).T                       # Qn = L^T L, L upper triangular
    except np.linalg.LinAlgError:
        L = np.eye(3) / magnitude_ut
    x0 = np.r_[b0, (L * magnitude_ut)[np.triu_indices(3)]]

    def res(p):
        C = _upper(p[3:])
        return np.linalg.norm((m - p[:3]) @ C.T, axis=1) - magnitude_ut

    sol = least_squares(res, x0, method="lm")
    r = sol.fun
    dof = max(len(m) - 9, 1)
    s2 = float(r @ r / dof)
    try:
        cov = s2 * np.linalg.inv(sol.jac.T @ sol.jac)
        sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        sig = np.full(9, np.inf)
    C = _upper(sol.x[3:])
    C = np.diag(np.sign(np.diag(C)) + (np.diag(C) == 0)) @ C       # same norms, positive diagonal: no mirror
    return {"b": sol.x[:3], "C": C, "sigma_b": sig[:3], "residual_rms_ut": float(np.sqrt(np.mean(r ** 2)))}


def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation R minimising sum |R a_i - b_i|^2."""
    U, _, Vt = np.linalg.svd(b.T @ a)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def align(u: np.ndarray, R_wb: list[np.ndarray], iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Sensor-from-body rotation M and world field h with u_k = M R_wb,k^T h (corrected readings u_k)."""
    M = np.eye(3)
    for _ in range(iters):
        h = np.mean([R @ M.T @ uk for R, uk in zip(R_wb, u)], axis=0)
        g = np.array([R.T @ h for R in R_wb])
        M = kabsch(g, u)
    return M, h


def calibrate(m: np.ndarray, R_wb: list[np.ndarray], site: Site, flange_ut=None) -> dict:
    """Full calibration from readings and robot orientations. flange_ut: commissioning value, subtracted."""
    fit = fit_ellipsoid(m, site.magnitude_ut)
    u = (m - fit["b"]) @ fit["C"].T
    M, h = align(u, R_wb)
    W = M.T @ fit["C"]                                   # body field = W (m - b)
    # W^-1 = soft iron x mounting rotation; left polar decomposition separates them (soft iron is symmetric)
    U, P = polar(np.linalg.inv(W), side="left")
    b_module = fit["b"] - (np.zeros(3) if flange_ut is None else np.asarray(flange_ut))
    sv = np.linalg.svd(P, compute_uv=False)
    return {"hard_iron_ut": b_module, "hard_iron_measured_ut": fit["b"], "sigma_hard_iron_ut": fit["sigma_b"],
            "W": W, "R_mount": U, "soft_iron": P / np.cbrt(np.linalg.det(P)), "h_w_est": h,
            "residual_rms_ut": fit["residual_rms_ut"], "anisotropy": float(sv[0] / sv[-1]), "coverage": coverage(m),
            "n": len(m), "flange_subtracted": flange_ut is not None}


def body_field(cal: dict, m: np.ndarray) -> np.ndarray:
    """Calibrated field in the body frame. The scale of C is absorbed so that |field| = local magnitude."""
    return (m - cal["hard_iron_ut"]) @ cal["W"].T


# ------------------------------------------------------------------------------------------------ what navigation sees
def flight_attitudes(n: int = 400, tilt_deg: float = 20.0, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [Rot.from_euler("zyx", [rng.uniform(-180, 180), rng.uniform(-tilt_deg, tilt_deg),
                                   rng.uniform(-tilt_deg, tilt_deg)], degrees=True).as_matrix() for _ in range(n)]


def heading_errors(truth: MagTruth, cal: dict | None, site: Site, attitudes, rng) -> np.ndarray:
    """Heading error (deg) of a tilt-compensated compass, module off the robot (the flange is gone). Readings
    without noise: this is the error the calibration leaves, the compass filter averages the sensor noise."""
    from dataclasses import replace
    m = measure(replace(truth, noise_ut=0.0), attitudes, site, rng, on_robot=False)
    h = site.h_w()
    north = np.arctan2(h[1], h[0])
    out = []
    for R, mk in zip(attitudes, m):
        f_b = mk if cal is None else body_field(cal, mk[None])[0]
        f_w = R @ f_b
        out.append(np.degrees((np.arctan2(f_w[1], f_w[0]) - north + np.pi) % (2 * np.pi) - np.pi))
    return np.abs(np.array(out))


def judge(cal: dict, heading_p95: float | None = None, limits: dict = LIMITS) -> tuple[str, list[dict]]:
    U = cal["R_mount"]
    mount = float(np.degrees(np.linalg.norm(Rot.from_matrix(U).as_rotvec()))) if np.linalg.det(U) > 0 else 180.0
    validity = [
        ("MAG_COVERAGE", cal["coverage"], f">= {limits['coverage_min']}", cal["coverage"] >= limits["coverage_min"]),
        ("MAG_SIGMA", float(np.max(cal["sigma_hard_iron_ut"])), f"<= {limits['hard_iron_sigma_max_ut']} µT",
         float(np.max(cal["sigma_hard_iron_ut"])) <= limits["hard_iron_sigma_max_ut"]),
        ("MAG_RESIDUAL", cal["residual_rms_ut"], f"<= {limits['residual_rms_max_ut']} µT",
         cal["residual_rms_ut"] <= limits["residual_rms_max_ut"]),
    ]
    product = [
        ("MAG_HARD_IRON", float(np.linalg.norm(cal["hard_iron_ut"])), f"<= {limits['hard_iron_max_ut']} µT",
         float(np.linalg.norm(cal["hard_iron_ut"])) <= limits["hard_iron_max_ut"]),
        ("MAG_SOFT_IRON", cal["anisotropy"], f"<= {limits['soft_iron_max']}", cal["anisotropy"] <= limits["soft_iron_max"]),
        ("MAG_MOUNT", mount, f"<= {limits['mount_deviation_max_deg']}°", mount <= limits["mount_deviation_max_deg"]),
    ]
    if heading_p95 is not None:
        product.append(("MAG_HEADING", heading_p95, f"<= {limits['heading_p95_max_deg']}°",
                        heading_p95 <= limits["heading_p95_max_deg"]))
    checks = [{"code": c, "value": round(float(v), 4), "limit": lim, "ok": bool(ok), "kind": k}
              for k, group in (("validity", validity), ("product", product)) for c, v, lim, ok in group]
    if not all(c["ok"] for c in checks if c["kind"] == "validity"):
        return "RETEST", checks
    return ("PASS" if all(c["ok"] for c in checks) else "FAIL"), checks


# ------------------------------------------------------------------------------------------------ the demonstration
def run_demo(seed: int = 7, flange_moment_am2: float = 0.05, flange_distance_m: float = 0.10) -> dict:
    """Commissioning with a reference module, then one production module, judged with and without the flange
    compensation and with and without the wrist turns. Every number on the page comes from here."""
    from .config import load_product
    from .poses import calibration_plan
    product = load_product("cam-nav-a")
    poses = calibration_plan(product.nominal, product.board, product.plan_kind)
    site = Site()
    rng = np.random.default_rng(seed)
    flange = flange_field_ut(flange_moment_am2, flange_distance_m, axis=(0.3, -0.2, 1.0))
    R_full, R_views = plan_orientations(poses), plan_orientations(poses, magnetometer_sequence=False)
    att = flight_attitudes()

    # commissioning: reference module, hard iron known from an off-robot calibration
    ref = MagTruth.draw(np.random.default_rng(seed + 100), flange=flange)
    cal_ref = calibrate(measure(ref, R_full, site, rng), R_full, site)
    flange_est = cal_ref["hard_iron_measured_ut"] - ref.hard_iron_ut

    prod = MagTruth.draw(np.random.default_rng(seed + 1), flange=flange)
    m = measure(prod, R_full, site, rng)
    cal = calibrate(m, R_full, site, flange_ut=flange_est)
    cal_naive = calibrate(m, R_full, site)
    cal_views = calibrate(measure(prod, R_views, site, rng), R_views, site, flange_ut=flange_est)

    def p95(c):
        return float(np.percentile(heading_errors(prod, c, site, att, np.random.default_rng(1)), 95))

    raw, good, naive, views = p95(None), p95(cal), p95(cal_naive), p95(cal_views)
    verdict, checks = judge(cal, good)
    v_naive, _ = judge(cal_naive, naive)
    v_views, checks_views = judge(cal_views, views)
    mount_err = float(np.degrees(np.linalg.norm(Rot.from_matrix(cal["R_mount"] @ prod.R_mb.T).as_rotvec())))

    # a defective module: a magnetised screw next to the sensor
    bad = MagTruth.draw(np.random.default_rng(seed + 2), flange=flange)
    bad.hard_iron_ut = bad.hard_iron_ut + np.array([38.0, -21.0, 9.0])
    cal_bad = calibrate(measure(bad, R_full, site, rng), R_full, site, flange_ut=flange_est)
    v_bad, checks_bad = judge(cal_bad, p95_bad := float(np.percentile(
        heading_errors(bad, cal_bad, site, att, np.random.default_rng(1)), 95)))

    u_corr = (m - cal["hard_iron_measured_ut"]) @ cal["W"].T      # on the robot: module and flange both removed
    norms = lambda arr: [round(float(x), 2) for x in np.linalg.norm(arr, axis=1)]
    return {
        "site": site.__dict__, "n_views": len(R_views), "n_full": len(R_full),
        "flange": {"true_ut": flange.round(3).tolist(), "estimated_ut": np.round(flange_est, 3).tolist(),
                   "norm_ut": round(float(np.linalg.norm(flange)), 2), "moment_am2": flange_moment_am2,
                   "error_ut": round(float(np.linalg.norm(flange - flange_est)), 3),
                   "norm_est_ut": round(float(np.linalg.norm(flange_est)), 2),
                   "distance_m": flange_distance_m},
        "module": {"hard_iron_true_ut": prod.hard_iron_ut.round(3).tolist(),
                   "hard_iron_est_ut": np.round(cal["hard_iron_ut"], 3).tolist(),
                   "hard_iron_error_ut": round(float(np.linalg.norm(cal["hard_iron_ut"] - prod.hard_iron_ut)), 3),
                   "sigma_hard_iron_ut": np.round(cal["sigma_hard_iron_ut"], 3).tolist(),
                   "mount_error_deg": round(mount_err, 3), "anisotropy": round(cal["anisotropy"], 4),
                   "anisotropy_true": round(float((lambda v: v[0] / v[-1])(np.linalg.svd(prod.soft_iron, compute_uv=False))), 4),
                   "residual_rms_ut": round(cal["residual_rms_ut"], 3),
                   "hard_iron_norm_true_ut": round(float(np.linalg.norm(prod.hard_iron_ut)), 3),
                   "hard_iron_norm_est_ut": round(float(np.linalg.norm(cal["hard_iron_ut"])), 3),
                   "mount_true_deg": round(float(np.degrees(np.linalg.norm(Rot.from_matrix(prod.R_mb).as_rotvec()))), 3),
                   "mount_est_deg": round(float(np.degrees(np.linalg.norm(Rot.from_matrix(cal["R_mount"]).as_rotvec()))), 3)},
        "coverage": {"views_only": round(cal_views["coverage"], 3), "with_wrist_turns": round(cal["coverage"], 3)},
        "heading_p95_deg": {"raw": round(raw, 2), "on_robot_no_flange_comp": round(naive, 2),
                            "views_only": round(views, 2), "calibrated": round(good, 3)},
        "verdicts": {"calibrated": verdict, "no_flange_comp": v_naive, "views_only": v_views, "magnetised_screw": v_bad},
        "checks": checks, "checks_views_only": checks_views, "checks_bad": checks_bad,
        "norms_ut": {"raw": norms(m), "corrected": norms(u_corr), "views": len(R_views)},
        "limits": LIMITS,
    }


def main(argv=None) -> int:
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="cameraeol mag")
    ap.add_argument("--out", default="runs/mag.json")
    ap.add_argument("--web", help="also write window.MAG=... for docs/cellule.html")
    a = ap.parse_args(argv)
    r = run_demo()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.web:
        Path(a.web).write_text("window.MAG=" + json.dumps(r, ensure_ascii=False, separators=(",", ":")) + ";",
                               encoding="utf-8")
    h = r["heading_p95_deg"]
    print(f"magnétomètre · {r['n_full']} orientations ({r['n_views']} vues + séquence poignet)")
    print(f"  bride du robot : {r['flange']['norm_ut']} µT, estimée à la mise en service")
    print(f"  fer dur du module : erreur {r['module']['hard_iron_error_ut']} µT ; montage : {r['module']['mount_error_deg']}°")
    print(f"  couverture : {r['coverage']['views_only']} (21 vues) -> {r['coverage']['with_wrist_turns']} (avec la séquence)")
    print(f"  cap, 95e centile : brut {h['raw']}° · sans compensation de bride {h['on_robot_no_flange_comp']}° · "
          f"21 vues seules {h['views_only']}° · calibré {h['calibrated']}°")
    print(f"  verdicts : {r['verdicts']}")
    return 0 if r["verdicts"]["calibrated"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
