"""Calibration files in the formats the rest of the stack loads directly."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .calibrate import CalibrationResult


def write_opencv_yaml(path: Path, serial: str, cal: CalibrationResult) -> str:
    """OpenCV FileStorage YAML (cv::FileStorage / cv2.FileStorage readable)."""
    i = cal.intrinsics
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    fs.write("serial", serial)
    fs.write("image_width", i.width)
    fs.write("image_height", i.height)
    fs.write("camera_matrix", i.K())
    fs.write("distortion_model", "plumb_bob")
    fs.write("distortion_coefficients", i.dist().reshape(1, 5))
    fs.write("reprojection_rms_px", cal.rms_px)
    fs.release()
    return path.name


def write_kalibr(path: Path, serial: str, cal: CalibrationResult) -> str:
    """Kalibr camchain (pinhole + radtan): the input format of Kalibr's camera-IMU step and of most VIO stacks."""
    i = cal.intrinsics
    text = (f"# {serial}\n"
            "cam0:\n"
            "  camera_model: pinhole\n"
            f"  intrinsics: [{i.fx:.6f}, {i.fy:.6f}, {i.cx:.6f}, {i.cy:.6f}]\n"
            "  distortion_model: radtan\n"
            f"  distortion_coeffs: [{i.k1:.8f}, {i.k2:.8f}, {i.p1:.8f}, {i.p2:.8f}]\n"
            f"  resolution: [{i.width}, {i.height}]\n"
            "  rostopic: /cam0/image_raw\n")
    path.write_text(text, encoding="utf-8")
    return path.name


def calibration_blob(serial: str, cal: CalibrationResult, product, software: str, timestamp: str) -> bytes:
    """What is written into the module: canonical JSON, so its sha256 is reproducible."""
    i = cal.intrinsics
    doc = {"format": "cameraeol.calibration/1", "serial": serial, "product": product.id, "model": "pinhole-radtan",
           "width": i.width, "height": i.height,
           "K": np.round(i.K(), 6).tolist(), "dist": np.round(i.dist(), 9).tolist(),
           "rms_px": round(cal.rms_px, 4), "limits_sha256": product.sha256, "software": software,
           "timestamp": timestamp}
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")


def read_opencv_yaml(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    d = fs.getNode("distortion_coefficients").mat()
    size = (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real()))
    fs.release()
    return K, d, size
