"""Camera-IMU calibration of a real recording, in the EuRoC / ASL folder layout.

    mav0/cam0/data.csv     #timestamp [ns],filename
    mav0/cam0/data/<ts>.png
    mav0/imu0/data.csv     #timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y,w_RS_S_z,a_RS_S_x [m s^-2],a_RS_S_y,a_RS_S_z

It is the layout of the EuRoC MAV datasets, read by Kalibr (bagcreater), OpenVINS, VINS-Fusion and
ORB-SLAM3 tooling, so a recording made on the station opens in all of them, and theirs open here.

How to record on a real cell: the module streams camera and IMU from its own clock (both timestamps from
the same counter, or the offset is the very thing being measured); the robot plays the excitation
(cameraeol.cell.excitation_trajectory) in front of the target; the station writes this layout; then

    python -m cameraeol camimu RECORDING --calibration units/<serial>/calibration.json

Only the rotation, gyro bias and clock offset are estimated (see camimu.py for why the lever arm is not).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .board import Board
from .camera import Intrinsics
from .camimu import estimate, judge

T0_NS = 1_700_000_000_000_000_000      # arbitrary epoch so timestamps look like a real recording


def write_asl(root, frames: list[tuple[float, np.ndarray]], imu_t: np.ndarray, gyro: np.ndarray,
              accel: np.ndarray | None = None) -> Path:
    root = Path(root)
    cam, imu = root / "mav0" / "cam0", root / "mav0" / "imu0"
    (cam / "data").mkdir(parents=True, exist_ok=True)
    imu.mkdir(parents=True, exist_ok=True)
    with open(cam / "data.csv", "w", newline="", encoding="ascii") as f:
        f.write("#timestamp [ns],filename\n")
        for t, img in frames:
            ns = T0_NS + int(round(t * 1e9))
            cv2.imwrite(str(cam / "data" / f"{ns}.png"), img)
            f.write(f"{ns},{ns}.png\n")
    acc = accel if accel is not None else np.tile([0.0, 0.0, 9.81], (len(imu_t), 1))
    with open(imu / "data.csv", "w", newline="", encoding="ascii") as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        for t, w, a in zip(imu_t, gyro, acc):
            f.write(f"{T0_NS + int(round(t * 1e9))},{w[0]:.9f},{w[1]:.9f},{w[2]:.9f},{a[0]:.6f},{a[1]:.6f},{a[2]:.6f}\n")
    return root


def read_asl(root):
    root = Path(root) / "mav0"
    cams = []
    with open(root / "cam0" / "data.csv", encoding="ascii") as f:
        for row in csv.reader(r for r in f if not r.startswith("#")):
            cams.append((int(row[0]), root / "cam0" / "data" / row[1].strip()))
    imu = np.loadtxt(root / "imu0" / "data.csv", delimiter=",", comments="#", dtype=np.float64, ndmin=2)
    t_ref = min(cams[0][0], int(imu[0, 0]))
    cam_t = np.array([(ns - t_ref) * 1e-9 for ns, _ in cams])
    imu_t = (imu[:, 0] - t_ref) * 1e-9
    return cam_t, [p for _, p in cams], imu_t, imu[:, 1:4]


def intrinsics_from_calibration(path) -> Intrinsics:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    K, dk = np.array(d["K"]), np.ravel(d["dist"])
    return Intrinsics(d["width"], d["height"], K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dk[:5])


def process(root, intr: Intrinsics, board: Board, min_corners: int = 12) -> dict:
    cam_t, files, imu_t, gyro = read_asl(root)
    K, dist = intr.K(), intr.dist()
    t_ok, R_wc, used = [], [], []
    for t, f in zip(cam_t, files):
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        ids, corners = board.detect(img)
        if len(ids) < min_corners:
            continue
        obj = board.corners_3d[ids]
        ok, rv, tv = cv2.solvePnP(obj, corners.astype(np.float64), K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        rv, tv = cv2.solvePnPRefineLM(obj, corners.astype(np.float64), K, dist, rv, tv)
        t_ok.append(t)
        R_wc.append(cv2.Rodrigues(rv)[0].T)
        used.append(len(ids))
    est = estimate(np.array(t_ok), R_wc, imu_t, gyro)
    checks = judge(est)
    return {"frames": len(files), "frames_used": len(t_ok), "imu_samples": len(imu_t),
            "imu_rate_hz": round(float(1 / np.median(np.diff(imu_t))), 1),
            "R_ci": np.round(est["R_ci"], 8).tolist(),
            "R_ci_euler_deg": Rot.from_matrix(est["R_ci"]).as_euler("xyz", degrees=True).round(4).tolist(),
            "td_ms": round(est["td"] * 1000, 4), "sigma_rot_deg": round(est["sigma_rot_deg"], 5),
            "sigma_td_ms": round(est["sigma_td"] * 1000, 4), "bias_rad_s": np.round(est["bias"], 6).tolist(),
            "residual_rms_rad_s": round(est["residual_rms"], 5), "checks": checks,
            "verdict": "PASS" if all(c["ok"] for c in checks) else "FAIL"}


def kalibr_imu_block(res: dict) -> str:
    """T_cam_imu and timeshift in Kalibr's camchain-imucam layout (translation left at zero: not estimated)."""
    R_ci = np.array(res["R_ci"])
    rows = [list(R_ci[i]) + [0.0] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]
    txt = "  T_cam_imu:\n" + "".join(f"  - [{', '.join(f'{v:.10f}' for v in r)}]\n" for r in rows)
    return txt + f"  timeshift_cam_imu: {res['td_ms'] / 1000:.7f}\n"


def main(a) -> int:
    from .config import load_product
    prod = load_product(a.product)
    res = process(a.recording, intrinsics_from_calibration(a.calibration), Board(prod.board))
    out = Path(a.out or a.recording)
    out.mkdir(parents=True, exist_ok=True)
    (out / "camimu.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "camchain-imucam.yaml").write_text("cam0:\n" + kalibr_imu_block(res), encoding="utf-8")
    print(f"{res['frames_used']}/{res['frames']} images, IMU {res['imu_rate_hz']} Hz")
    print(f"rotation caméra-IMU (xyz) {res['R_ci_euler_deg']}° ± {res['sigma_rot_deg']}°, "
          f"décalage d'horloge {res['td_ms']} ms ± {res['sigma_td_ms']} ms : {res['verdict']}")
    for c in res["checks"]:
        print(f"  {'OK ' if c['ok'] else 'NOK'} {c['label']:<34s} {c['value']}")
    return 0 if res["verdict"] == "PASS" else 1
