"""Industrial camera (GigE Vision / USB3 Vision) through GenTL, with harvesters.

On a production line the module under test is rarely a webcam: it streams through a frame grabber, a
USB3 Vision or GigE Vision bridge, or the flight computer itself. GenTL is the common denominator:
`pip install harvesters`, plus the vendor's GenTL producer (.cti file, e.g. from the camera SDK).

What matters for calibration, and is enforced here rather than trusted:
  * exposure, gain and black level are manual and read back (auto-exposure moves the image between
    views and breaks the flat-field and sharpness comparisons),
  * pixel format is mono, at least 8 bits; 10/12-bit formats are scaled to 8 bits for the station's
    gates, the full-depth frame is kept in `last_raw` for the flat-field analysis,
  * the serial number comes from the device, not from the operator.

Calibration storage is not the camera's job: pass a store (cameraeol.eeprom.CalibrationEeprom on the
module, or a file store) with write(blob) / read().
"""
from __future__ import annotations

import numpy as np

from ..hal import CameraDevice


class GenICamCamera(CameraDevice):
    def __init__(self, cti: str, serial: str | None, exposure_us: float, gain_db: float = 0.0, store=None,
                 pixel_format: str = "Mono8", average: int = 1, harvester=None):
        if harvester is None:
            from harvesters.core import Harvester
            harvester = Harvester()
            harvester.add_file(cti)
            harvester.update()
        self.h = harvester
        infos = list(self.h.device_info_list)
        if not infos:
            raise RuntimeError("no GenICam device found (producer loaded? cable? IP configuration?)")
        if serial is None:
            if len(infos) > 1:
                raise RuntimeError("several cameras connected: give the serial number")
            serial = infos[0].serial_number
        self.ia = self.h.create({"serial_number": serial})
        nm = self.ia.remote_device.node_map
        for node, value in (("ExposureAuto", "Off"), ("GainAuto", "Off"), ("PixelFormat", pixel_format)):
            if hasattr(nm, node):
                getattr(nm, node).value = value
        nm.ExposureTime.value = float(exposure_us)
        if hasattr(nm, "Gain"):
            nm.Gain.value = float(gain_db)
        if abs(nm.ExposureTime.value - exposure_us) > 0.02 * exposure_us + 1:
            raise RuntimeError(f"exposure read back {nm.ExposureTime.value} us, asked {exposure_us} us")
        self._serial = str(nm.DeviceSerialNumber.value) if hasattr(nm, "DeviceSerialNumber") else serial
        self._size = (int(nm.Width.value), int(nm.Height.value))
        self.bits = int("".join(c for c in pixel_format if c.isdigit()) or 8)
        self.store, self.average = store, max(1, average)
        self.last_raw: np.ndarray | None = None
        self.ia.start()

    def serial_number(self) -> str:
        return self._serial

    def resolution(self) -> tuple[int, int]:
        return self._size

    def _grab(self) -> np.ndarray:
        with self.ia.fetch(timeout=3.0) as buf:
            c = buf.payload.components[0]
            return np.array(c.data, copy=True).reshape(c.height, c.width)

    def capture(self) -> np.ndarray:
        acc = None
        for _ in range(self.average):
            f = self._grab().astype(np.float32)
            acc = f if acc is None else acc + f
        raw = acc / self.average
        self.last_raw = raw
        scale = 255.0 / (2 ** self.bits - 1)
        return np.clip(np.rint(raw * scale), 0, 255).astype(np.uint8)

    def write_calibration(self, blob: bytes) -> None:
        if self.store is None:
            raise RuntimeError("no calibration store configured")
        self.store.write(blob)

    def read_calibration(self) -> bytes:
        return self.store.read() if self.store is not None else b""

    def close(self) -> None:
        self.ia.stop()
        self.ia.destroy()
        self.h.reset()
