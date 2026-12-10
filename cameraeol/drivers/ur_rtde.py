"""UR5e (e-Series) positioner through RTDE.

The robot carries the module; the target is fixed. Joint targets are solved and checked offline
(cameraeol.cell.check_plan) when the station starts: no IK on the robot, no view the planner has not
validated, and moveJ only between validated configurations.

Library: ur_rtde (SDU Robotics, MIT), `pip install ur_rtde`. RTDE runs at 500 Hz on e-Series.
Robot side: remote control mode, a safety configuration with reduced speed limits for the cell, the
TCP set to the flange (the camera offset lives in our hand-eye file, not on the pendant, so that a
pendant edit cannot silently move the camera).

Safety: the controller's safety system stays the authority (fences, light curtain, protective stop).
This driver only refuses to move when the robot is not in a normal state, checks that each move
actually reached its target, and stops the robot on any exception.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .. import ur5e
from ..cell import CellGeometry, check_plan
from ..hal import Positioner
from ..poses import BenchPose

SAFETY_NORMAL = 1            # RTDE safety_mode: 1 = NORMAL, 2 = REDUCED (both fine to move)
ROBOT_RUNNING = 7            # RTDE robot_mode: 7 = RUNNING


class RobotNotReady(RuntimeError):
    pass


def tcp_to_matrix(p) -> np.ndarray:
    """RTDE TCP pose [x, y, z, rx, ry, rz] (rotation vector) -> 4x4."""
    M = np.eye(4)
    M[:3, :3] = Rot.from_rotvec(p[3:6]).as_matrix()
    M[:3, 3] = p[:3]
    return M


class UrRtdePositioner(Positioner):
    def __init__(self, host: str, geom: CellGeometry, plan: list[BenchPose], speed: float = 0.8, acc: float = 1.2,
                 settle_rad_s: float = 0.002, settle_hold_s: float = 0.25, timeout_s: float = 30.0,
                 reach_tol_rad: float = 2e-4, rtde_c=None, rtde_r=None):
        checks = check_plan(geom, plan)
        bad = [c for c in checks if not c.ok]
        if bad:
            raise RobotNotReady("plan refused: " + "; ".join(f"{c.label}: {', '.join(c.problems)}" for c in bad))
        self.q = {p.index: np.array(c.q) for p, c in zip(plan, checks)}
        self.checks, self.geom = checks, geom
        if rtde_c is None or rtde_r is None:
            import rtde_control
            import rtde_receive
            rtde_r = rtde_r or rtde_receive.RTDEReceiveInterface(host)
            rtde_c = rtde_c or rtde_control.RTDEControlInterface(host)
        self.c, self.r = rtde_c, rtde_r
        self.speed, self.acc = speed, acc
        self.settle_rad_s, self.settle_hold_s, self.timeout = settle_rad_s, settle_hold_s, timeout_s
        self.reach_tol = reach_tol_rad
        self.log: list[dict] = []          # actual flange pose of every capture: hand-eye residuals, drift
        self.c.setTcp([0, 0, 0, 0, 0, 0])
        self._ready()

    def _ready(self) -> None:
        sm, rm = int(self.r.getSafetyMode()), int(self.r.getRobotMode())
        if sm not in (SAFETY_NORMAL, 2) or rm != ROBOT_RUNNING:
            raise RobotNotReady(f"robot not ready (safety mode {sm}, robot mode {rm}): clear it on the pendant")

    def home(self) -> None:
        self._move(np.asarray(self.geom.q_home, float), "home")

    def move_to(self, pose: BenchPose) -> None:
        self._current = pose
        self._move(self.q[pose.index], pose.label)

    def _move(self, q: np.ndarray, label: str) -> None:
        self._ready()
        try:
            ok = self.c.moveJ(list(map(float, q)), self.speed, self.acc)
        except Exception:
            self.c.stopJ(2.0)
            raise
        q_act = np.array(self.r.getActualQ())
        if not ok or np.abs(q_act - q).max() > self.reach_tol:
            self.c.stopJ(2.0)
            raise RobotNotReady(f"{label}: target not reached (max joint error {np.abs(q_act - q).max():.5f} rad)")

    def settle(self) -> None:
        t0 = time.monotonic()
        still_since = None
        while time.monotonic() - t0 < self.timeout:
            v = float(np.abs(np.array(self.r.getActualQd())).max())
            now = time.monotonic()
            if v < self.settle_rad_s:
                still_since = still_since or now
                if now - still_since >= self.settle_hold_s:
                    F_rob = tcp_to_matrix(self.r.getActualTCPPose())
                    F_kin = ur5e.fk(np.array(self.r.getActualQ()))
                    e_mm, e_deg = ur5e.pose_error(F_rob, F_kin)
                    cur = getattr(self, "_current", None)
                    self.log.append({"index": cur.index if cur else None, "label": cur.label if cur else "home",
                                     "flange": F_rob.round(7).tolist(), "q": list(map(float, self.r.getActualQ())),
                                     "fk_vs_controller_mm": round(e_mm, 4), "fk_vs_controller_deg": round(e_deg, 5)})
                    return
            else:
                still_since = None
            time.sleep(0.008)
        raise TimeoutError("robot did not settle")

    def actual_flange(self) -> np.ndarray:
        return tcp_to_matrix(self.r.getActualTCPPose())

    def play(self, q_traj: np.ndarray, dt: float = 0.002, lookahead: float = 0.1, gain: float = 300) -> None:
        """Stream a dense joint trajectory with servoJ at the RTDE rate (camera-IMU excitation).
        The trajectory must already be checked (speed, singularity, clearance): see camimu."""
        self._ready()
        try:
            for q in q_traj:
                t_start = self.c.initPeriod()
                self.c.servoJ(list(map(float, q)), 0.0, 0.0, dt, lookahead, gain)
                self.c.waitPeriod(t_start)
        finally:
            self.c.servoStop(2.0)

    def close(self) -> None:
        try:
            self.c.stopScript()
        finally:
            self.c.disconnect()
            self.r.disconnect()


# ------------------------------------------------------------------------------------- fake controller
class FakeUr:
    """Kinematic stand-in for rtde_control + rtde_receive: moves are instantaneous, the TCP comes from the
    same forward kinematics plus an optional repeatability error. Used by tests and `cell dry-run`."""

    def __init__(self, repeatability_mm: float = 0.03, seed: int = 0, safety_mode: int = SAFETY_NORMAL):
        self.q = np.array([np.pi / 2, -1.9, 1.9, -1.55, -1.57, 0.0])
        self.rng = np.random.default_rng(seed)
        self.rep = repeatability_mm / 1000
        self.safety_mode = safety_mode
        self.moves = 0
        self._noise = np.zeros(6)

    # rtde_control
    def setTcp(self, tcp):
        assert list(tcp) == [0, 0, 0, 0, 0, 0]

    def moveJ(self, q, speed, acc):
        self.q = np.array(q, float)
        self.moves += 1
        self._noise = np.concatenate([self.rng.normal(0, 1e-5, 3), self.rng.normal(0, self.rep / np.sqrt(3), 3)])
        return True

    def stopJ(self, a):
        pass

    def initPeriod(self):
        return 0

    def waitPeriod(self, t):
        pass

    def servoJ(self, q, v, a, dt, lookahead, gain):
        self.q = np.array(q, float)

    def servoStop(self, a):
        pass

    def stopScript(self):
        pass

    def disconnect(self):
        pass

    # rtde_receive
    def getSafetyMode(self):
        return self.safety_mode

    def getRobotMode(self):
        return ROBOT_RUNNING

    def getActualQ(self):
        return self.q.tolist()

    def getActualQd(self):
        return [0.0] * 6

    def getActualTCPPose(self):
        """What the controller reports: forward kinematics of the encoders."""
        F = ur5e.fk(self.q)
        return list(F[:3, 3]) + list(Rot.from_matrix(F[:3, :3]).as_rotvec())

    def true_flange(self) -> np.ndarray:
        """Where the flange really is (what the camera sees): the reported pose plus the repeatability error."""
        F = ur5e.fk(self.q)
        F[:3, :3] = Rot.from_rotvec(self._noise[:3]).as_matrix() @ F[:3, :3]
        F[:3, 3] += self._noise[3:]
        return F
