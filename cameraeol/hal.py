"""Hardware abstraction: the station talks only to these interfaces.

The simulator (sim.py) and the real drivers below implement the same contracts, so the station code
that runs on the simulated lot is the code that runs on a real bench. Nothing in station.py, qc.py
or calibrate.py may import the simulator (tests/test_architecture.py enforces it).
"""
from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from .poses import BenchPose


class Clock(ABC):
    @abstractmethod
    def now(self) -> float: ...

    @abstractmethod
    def wait(self, seconds: float) -> None: ...


class WallClock(Clock):
    def now(self) -> float:
        return time.monotonic()

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)


class CameraDevice(ABC):
    """The unit under test."""

    @abstractmethod
    def serial_number(self) -> str: ...

    @abstractmethod
    def resolution(self) -> tuple[int, int]: ...

    @abstractmethod
    def capture(self) -> np.ndarray:
        """One 8-bit grayscale frame."""

    @abstractmethod
    def write_calibration(self, blob: bytes) -> None:
        """Store the calibration on the module (EEPROM / flash / companion computer)."""

    @abstractmethod
    def read_calibration(self) -> bytes: ...


class Positioner(ABC):
    """Whatever presents the target to the module: robot arm, gimbal, or an operator."""

    @abstractmethod
    def move_to(self, pose: BenchPose) -> None: ...

    @abstractmethod
    def settle(self) -> None:
        """Return when the relative motion has stopped (encoders still, or a fixed dwell)."""


class Lighting(ABC):
    @abstractmethod
    def target_mode(self) -> None:
        """Diffuse front lighting on the calibration target."""

    @abstractmethod
    def flat_field_mode(self) -> None:
        """Uniform light panel in front of the lens (blemish and shading tests)."""


# --------------------------------------------------------------------------------------------- real drivers

class UvcCamera(CameraDevice):
    """Any UVC (USB video class) camera through OpenCV.

    A UVC camera has no standard calibration storage: the calibration is written to a file next to
    the station data, keyed by serial number. A production module would use its EEPROM or the
    companion computer's filesystem instead; only write/read_calibration change.
    """

    def __init__(self, index: int, serial: str, width: int, height: int, store: Path, exposure: float | None = None,
                 average: int = 1):
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") and os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index} cannot be opened")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if exposure is not None:
            # The value that means "manual" differs between backends and OpenCV versions (0.25 on old V4L2,
            # 1 on current V4L2, 0 on some DirectShow drivers): read it back, do not trust it.
            for manual in (1, 0.25, 0):
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
                self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
                if abs(self.cap.get(cv2.CAP_PROP_EXPOSURE) - exposure) < 1e-6:
                    break
            else:
                raise RuntimeError("manual exposure refused by the driver: measurements would drift with auto-exposure")
        self._serial = serial
        self._store = Path(store)
        self._store.mkdir(parents=True, exist_ok=True)
        self.average = max(1, average)
        for _ in range(5):  # let auto-exposure / white balance settle
            self.cap.read()
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera returned no frame")
        self._size = (frame.shape[1], frame.shape[0])

    def serial_number(self) -> str:
        return self._serial

    def resolution(self) -> tuple[int, int]:
        return self._size

    def capture(self) -> np.ndarray:
        acc = None
        for _ in range(self.average):
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError("frame grab failed")
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            acc = g.astype(np.float32) if acc is None else acc + g
        return np.clip(np.rint(acc / self.average), 0, 255).astype(np.uint8)

    def write_calibration(self, blob: bytes) -> None:
        tmp = self._store / f"{self._serial}.calib.tmp"
        tmp.write_bytes(blob)
        tmp.replace(self._store / f"{self._serial}.calib.json")

    def read_calibration(self) -> bytes:
        p = self._store / f"{self._serial}.calib.json"
        return p.read_bytes() if p.exists() else b""

    def close(self) -> None:
        self.cap.release()


class ManualPositioner(Positioner):
    """The operator presents the target; the console says where. Good enough for a first bench or
    a low-volume line: the coverage and uncertainty criteria catch a poor set of views."""

    def __init__(self, total: int, prompt=input, out=print):
        self.total, self.prompt, self.out = total, prompt, out

    def move_to(self, pose: BenchPose) -> None:
        self.out(f"[{pose.index + 1}/{self.total}] {describe_pose(pose)}")
        self.prompt("   Entrée quand la mire est en place et immobile... ")

    def settle(self) -> None:
        time.sleep(0.3)


class ManualLighting(Lighting):
    def __init__(self, prompt=input):
        self.prompt = prompt

    def target_mode(self) -> None:
        self.prompt("Éclairage mire : retirer le panneau lumineux, puis Entrée... ")

    def flat_field_mode(self) -> None:
        self.prompt("Champ plat : placer le panneau lumineux diffus contre l'objectif, puis Entrée... ")


class TaughtPosePositioner(Positioner):
    """Robot replaying joint configurations taught once (leader arm or teach pendant).

    `driver` needs two methods: move_joints(dict) and joint_speeds() -> sequence of floats.
    Poses are taught, not solved: no inverse kinematics on a low-cost 5-axis arm, and the first run
    of the plan is checked by the coverage criterion. See docs/DU-SIMULE-AU-REEL.md.
    """

    def __init__(self, driver, poses_file: Path, settle_speed: float = 0.5, timeout_s: float = 5.0):
        self.driver = driver
        self.taught = json.loads(Path(poses_file).read_text(encoding="utf-8"))
        self.settle_speed, self.timeout = settle_speed, timeout_s

    def move_to(self, pose: BenchPose) -> None:
        self.driver.move_joints(self.taught[pose.label])

    def settle(self) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.timeout:
            if max(abs(v) for v in self.driver.joint_speeds()) < self.settle_speed:
                time.sleep(0.15)  # residual vibration of the wrist
                return
            time.sleep(0.02)
        raise TimeoutError("positioner did not settle")


def describe_pose(pose: BenchPose, board_size_m: tuple[float, float] = (0.33, 0.24)) -> str:
    """Operator wording for a planned pose (French, shop floor). board_size_m: printed area, width x height."""
    R = pose.R()
    n = R[:, 2]
    t = pose.t()
    centre = t + R @ np.array([board_size_m[0] / 2, board_size_m[1] / 2, 0.0])
    tilt_x = np.degrees(np.arctan2(n[1], n[2]))
    tilt_y = np.degrees(np.arctan2(-n[0], n[2]))
    h = "gauche" if centre[0] < -0.05 else "droite" if centre[0] > 0.05 else "centre"
    v = "haut" if centre[1] < -0.04 else "bas" if centre[1] > 0.04 else "milieu"
    return (f"mire à {np.linalg.norm(centre) * 100:.0f} cm, zone {v}-{h}, "
            f"inclinée de {tilt_x:+.0f}° (haut/bas) et {tilt_y:+.0f}° (gauche/droite)")
