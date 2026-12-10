"""Camera-IMU calibration (GNSS-denied navigation): rotation, clock offset and gyro bias are recovered,
and assembly or timing defects are caught. Fast path: synthetic corners, no image rendering."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from helpers import PRODUCT
from cameraeol import camimu
from cameraeol.poses import calibration_plan
from cameraeol.sim import nominal_module

MODULE = nominal_module("IMU-TEST", PRODUCT.nominal, np.random.default_rng(5))
POSE = [p for p in calibration_plan(PRODUCT.nominal, PRODUCT.board, PRODUCT.plan_kind) if p.label == "region-11"][0]
T0 = np.eye(4)
T0[:3, :3], T0[:3, 3] = POSE.R(), POSE.t()


def _run(euler_deg, td, seed=1):
    rng = np.random.default_rng(seed)
    truth = camimu.ImuTruth(Rot.from_euler("xyz", euler_deg, degrees=True).as_matrix(),
                            rng.normal(0, np.radians(0.3), 3), td)
    return camimu.run_demo(PRODUCT, MODULE, T0, truth, MODULE.intr(), render_images=False)


def test_recovers_rotation_and_clock_offset():
    r = _run([0.6, -0.9, 1.4], 0.0073)
    assert r["error"]["rotation_deg"] < 0.05, r["error"]
    assert abs(r["error"]["td_ms"]) < 0.5, r["error"]
    assert r["verdict"] == "PASS", [c for c in r["checks"] if not c["ok"]]


def test_mis_mounted_imu_is_rejected():
    r = _run([4.0, -2.5, 1.0], 0.004)
    assert r["error"]["rotation_deg"] < 0.05          # measured correctly...
    bad = {c["code"] for c in r["checks"] if not c["ok"]}
    assert bad == {"CAMIMU_MOUNT"}, bad                # ...and judged out of tolerance


def test_broken_timestamp_path_is_rejected():
    r = _run([0.3, 0.2, -0.5], 0.034)                  # 34 ms: a frame late, e.g. driver-side stamping
    assert abs(r["error"]["td_ms"]) < 0.5
    assert {c["code"] for c in r["checks"] if not c["ok"]} == {"CAMIMU_TD"}


def test_drift_order_of_magnitude():
    assert abs(camimu.lateral_drift_m(1.0, 1000) - 17.45) < 0.01


def test_recording_round_trip_through_the_euroc_layout():
    """Rendered images + gyro written as an EuRoC/ASL recording, read back and calibrated by the CLI path."""
    import shutil
    import tempfile
    from pathlib import Path
    from cameraeol import camimu_io
    from cameraeol.board import Board
    rng = np.random.default_rng(2)
    truth = camimu.ImuTruth(Rot.from_euler("xyz", [0.6, -0.9, 1.4], degrees=True).as_matrix(),
                            rng.normal(0, np.radians(0.3), 3), 0.0061)
    tmp = Path(tempfile.mkdtemp(prefix="asl_"))
    try:
        camimu.run_demo(PRODUCT, MODULE, T0, truth, MODULE.intr(), fps=20.0, asl_out=tmp)
        assert len(list((tmp / "mav0" / "cam0" / "data").glob("*.png"))) == 200
        res = camimu_io.process(tmp, MODULE.intr(), Board(PRODUCT.board))
        err = np.degrees(Rot.from_matrix(truth.R_ci.T @ np.array(res["R_ci"])).magnitude())
        assert err < 0.08, err
        assert abs(res["td_ms"] - 6.1) < 0.5, res["td_ms"]
        assert "timeshift_cam_imu" in camimu_io.kalibr_imu_block(res)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
