"""Production stack: robot plan checks, hand-eye, boresight, drivers against their fakes, module EEPROM."""
from __future__ import annotations

import json

import numpy as np
from helpers import raises
from scipy.spatial.transform import Rotation as Rot

from cameraeol import ur5e
from cameraeol.board import Board
from cameraeol.cell import CellGeometry, check_plan
from cameraeol.config import load_product
from cameraeol.drivers.genicam import GenICamCamera
from cameraeol.drivers.lighting import CommandLighting, FakeLink
from cameraeol.drivers.ur_rtde import FakeUr, RobotNotReady, UrRtdePositioner
from cameraeol.dryrun import perturb
from cameraeol.eeprom import CalibrationEeprom, EepromError, FakeEeprom, pack, unpack
from cameraeol.handeye import HandEyeView, boresight, calibrate_hand_eye, commissioning_views
from cameraeol.poses import calibration_plan

PROD = load_product("cam-nav-a")
PLAN = calibration_plan(PROD.nominal, PROD.board, PROD.plan_kind)
BOARD = Board(PROD.board)


def _geom():
    return CellGeometry.demo(PROD.board.width_m, PROD.board.height_m)


def test_ur5e_kinematics_match_the_dh_reach():
    # arm straight up: wrist 1 sits at d1 + a2 + a3 of the UR5e DH table (0.1625 + 0.425 + 0.3922 m)
    B = ur5e.fk_all(np.array([0, -np.pi / 2, 0, -np.pi / 2, 0, 0]))
    assert abs(B["wrist_1_link"][2, 3] - 0.9797) < 0.002
    q0 = np.array([np.pi / 2, -1.7, 1.6, -1.4, -1.5, 0.3])
    q_sol, e_mm, e_deg = ur5e.ik(ur5e.fk(q0), q0 + 0.1)
    assert e_mm < 1e-3 and e_deg < 1e-4


def test_station_plan_is_executable_in_the_demo_cell():
    checks = check_plan(_geom(), PLAN)
    assert all(c.ok for c in checks), [(c.label, c.problems) for c in checks if not c.ok]


def test_plan_refused_when_the_target_is_out_of_reach():
    g = _geom()
    g.T_base_board = g.T_base_board.copy()
    g.T_base_board[1, 3] += 0.9          # stand pushed 0.9 m further away
    checks = check_plan(g, PLAN[:2])
    assert not any(c.ok for c in checks)
    assert any("atteinte" in p for c in checks for p in c.problems)
    with raises(RobotNotReady):
        UrRtdePositioner("fake", g, PLAN[:1], rtde_c=FakeUr(), rtde_r=FakeUr())


def test_robot_in_protective_stop_does_not_move():
    r = FakeUr(safety_mode=3)
    with raises(RobotNotReady):
        UrRtdePositioner("fake", _geom(), PLAN[:2], rtde_c=r, rtde_r=r)


def _views_from_robot(geom, X_true, Z_true, intr, poses, noise_px=0.08, seed=0):
    rng = np.random.default_rng(seed)
    robot = FakeUr(repeatability_mm=0.03, seed=seed)
    pos = UrRtdePositioner("fake", geom, poses, settle_hold_s=0.0, rtde_c=robot, rtde_r=robot)
    out = []
    for p in poses:
        pos.move_to(p)
        pos.settle()
        T_cb = np.linalg.inv(X_true) @ np.linalg.inv(robot.true_flange()) @ Z_true
        P = (T_cb[:3, :3] @ BOARD.corners_3d.T).T + T_cb[:3, 3]
        px = intr.project(P) + rng.normal(0, noise_px, (len(P), 2))
        inside = (px[:, 0] > 0) & (px[:, 0] < intr.width) & (px[:, 1] > 0) & (px[:, 1] < intr.height)
        ids = np.nonzero(inside)[0]
        out.append(HandEyeView(pos.actual_flange(), ids, px[ids]))
    return out


def test_hand_eye_recovers_camera_and_target_from_cad_errors():
    cad = _geom()
    Z = perturb(cad.T_base_board, (4.0, -3.0, 2.5), (0.6, -0.9, 0.7))
    X = perturb(cad.T_flange_cam, (0.8, -0.6, 1.1), (0.9, 0.5, -1.2))
    intr = PROD.nominal
    views = _views_from_robot(cad, X, Z, intr, commissioning_views(PLAN))
    he = calibrate_hand_eye(views, BOARD, intr)
    dX, dZ = np.linalg.inv(X) @ he.T_flange_cam, np.linalg.inv(Z) @ he.T_base_board
    assert np.linalg.norm(dX[:3, 3]) < 2e-4 and np.degrees(Rot.from_matrix(dX[:3, :3]).magnitude()) < 0.02
    assert np.linalg.norm(dZ[:3, 3]) < 2e-4 and np.degrees(Rot.from_matrix(dZ[:3, :3]).magnitude()) < 0.02
    assert he.rotation_spread_deg > 60 and he.rms_px < 0.15


def test_boresight_of_a_unit_is_measured_with_the_robot():
    g = _geom()
    tilt = Rot.from_euler("xyz", [0.4, -0.6, 0.2], degrees=True).as_matrix()
    X_unit = g.T_flange_cam.copy()
    X_unit[:3, :3] = X_unit[:3, :3] @ tilt
    views = _views_from_robot(g, X_unit, g.T_base_board, PROD.nominal, PLAN, seed=4)
    b = boresight(views, BOARD, PROD.nominal, g.T_base_board, g.T_flange_cam)
    truth = np.degrees(Rot.from_matrix(tilt).magnitude())
    assert abs(b["deviation_deg"] - truth) < 0.02
    assert np.allclose(b["deviation_xyz_deg"], np.degrees(Rot.from_matrix(tilt).as_rotvec()), atol=0.02)


def test_eeprom_round_trip_and_every_corruption_is_caught():
    blob = json.dumps({"K": [[640.1, 0, 641.2], [0, 640.3, 399.7], [0, 0, 1]], "serial": "PR-0001"}).encode()
    chip = FakeEeprom()
    ee = CalibrationEeprom(chip, write_cycle_s=0.0)
    ee.write(blob)
    assert ee.read() == blob
    img = bytearray(chip.mem)
    img[40] ^= 0x01                          # one flipped bit in the payload
    with raises(EepromError, match="CRC"):
        unpack(bytes(img))
    with raises(EepromError):
        pack(np.random.default_rng(0).bytes(4000), capacity=1024)   # does not fit: refused, not truncated
    wp = CalibrationEeprom(FakeEeprom(write_protect=True), write_cycle_s=0.0)
    with raises(EepromError, match="read-back"):
        wp.write(blob)
    assert CalibrationEeprom(FakeEeprom(), write_cycle_s=0.0).read() == b""   # blank chip = uncalibrated


def test_light_controller_without_ack_stops_the_unit():
    ok = CommandLighting("x", ["CH1 ON 80"], ["CH2 ON 60"], ack="OK", settle_s=0.0, link=FakeLink())
    ok.flat_field_mode()
    assert ok.state == "flat"
    bad = CommandLighting("x", ["CH1 ON 80"], ["CH2 ON 60"], ack="OK", settle_s=0.0, link=FakeLink(fail_on="CH2"))
    with raises(RuntimeError, match="light controller"):
        bad.flat_field_mode()


class _Node:
    def __init__(self, v, readback=None):
        self._v, self._rb = v, readback

    @property
    def value(self):
        return self._rb if self._rb is not None else self._v

    @value.setter
    def value(self, v):
        self._v = v


class _FakeHarvester:
    def __init__(self, exposure_readback=None, frame=None):
        nm = type("NM", (), {})()
        nm.ExposureAuto, nm.GainAuto, nm.PixelFormat = _Node("Continuous"), _Node("Continuous"), _Node("Mono8")
        nm.ExposureTime, nm.Gain = _Node(0.0, exposure_readback), _Node(0.0)
        nm.DeviceSerialNumber, nm.Width, nm.Height = _Node("SN-42"), _Node(4), _Node(2)
        self.frame = frame if frame is not None else np.array([[0, 4095, 2048, 100], [1, 2, 3, 4]], np.uint16)
        h = self

        class Buf:
            def __enter__(s):
                comp = type("C", (), {"data": h.frame.ravel(), "width": 4, "height": 2})()
                return type("B", (), {"payload": type("P", (), {"components": [comp]})()})()

            def __exit__(s, *a):
                return False

        self.ia = type("IA", (), {"remote_device": type("RD", (), {"node_map": nm})(), "start": lambda s: None,
                                  "fetch": lambda s, timeout: Buf(), "stop": lambda s: None,
                                  "destroy": lambda s: None})()
        self.device_info_list = [type("I", (), {"serial_number": "SN-42"})()]

    def create(self, sel):
        return self.ia

    def reset(self):
        pass


def test_genicam_camera_forces_manual_exposure_and_scales_12_bit():
    cam = GenICamCamera("x.cti", None, 1500, pixel_format="Mono12", harvester=_FakeHarvester())
    assert cam.serial_number() == "SN-42" and cam.resolution() == (4, 2)
    img = cam.capture()
    assert img.dtype == np.uint8 and img[0, 1] == 255 and img[0, 2] == 128
    with raises(RuntimeError, match="exposure"):
        GenICamCamera("x.cti", None, 1500, harvester=_FakeHarvester(exposure_readback=10000.0))


def test_camera_imu_excitation_is_checked_before_it_is_streamed():
    from cameraeol.cell import choose_excitation, excitation_trajectory
    g = _geom()
    checks = check_plan(g, PLAN)
    i = [k for k, p in enumerate(PLAN) if p.label == "region-01"][0]
    fast = excitation_trajectory(g, PLAN[i], checks[i].q)
    assert not fast["ok"] and any("vitesse" in p for p in fast["problems"])   # would exceed the joint speed limit
    centre, tr = choose_excitation(g, PLAN, checks)
    assert tr["ok"] and tr["peak_joint_speed"] < 0.8 * ur5e.JOINT_SPEED_MAX and tr["wrist_min"] >= 0.15
    robot = FakeUr()
    pos = UrRtdePositioner("fake", g, [centre], settle_hold_s=0.0, rtde_c=robot, rtde_r=robot)
    pos.play(tr["q"][:50], tr["dt"])
    assert np.allclose(robot.q, tr["q"][49])


def test_flipped_view_is_the_same_view_for_the_calibration():
    from cameraeol.cell import _flip
    from cameraeol.cell import pose_matrix
    g, board = _geom(), BOARD
    for p in PLAN[:4]:
        a, b = pose_matrix(p), pose_matrix(p) @ _flip(g.board_size)
        pa = PROD.nominal.project((a[:3, :3] @ board.corners_3d.T).T + a[:3, 3])
        pb = PROD.nominal.project((b[:3, :3] @ board.corners_3d.T).T + b[:3, 3])
        # same image points, corner ids reversed
        assert np.abs(pa - pb[::-1]).max() < 1e-3        # board corners are stored in float32


def test_optimised_order_is_shorter_and_still_fully_checked():
    from cameraeol.cell import cycle_estimate, ordered_plan
    g = _geom()
    before = cycle_estimate(g, check_plan(g, PLAN, optimize=False))
    plan = ordered_plan(g, PLAN)
    assert sorted(p.index for p in plan) == sorted(p.index for p in PLAN)
    checks = check_plan(g, plan)
    assert all(c.ok for c in checks)
    after = cycle_estimate(g, checks)
    assert after["parts"]["mouvements du robot"] < 0.8 * before["parts"]["mouvements du robot"]
