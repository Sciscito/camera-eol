"""Camera-IMU step for the same module the photoreal station just calibrated (PR-0001).

Trajectory: the excitation the UR5e performs in the film (blender/out/plan.json, segment 'camera-IMU').
Camera side: images from the station's analytic renderer with this module's true lens, target detected by
the station's detector, PnP with the intrinsics the photoreal station measured. IMU side: simulated gyro.

    python blender/camimu_demo.py      -> blender/out/camimu.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cameraeol import camimu                     # noqa: E402
from cameraeol.camera import Intrinsics          # noqa: E402
from cameraeol.config import load_product        # noqa: E402
from cameraeol.sim import nominal_module         # noqa: E402

OUT = ROOT / "blender" / "out"


def main():
    plan = json.loads((OUT / "plan.json").read_text())
    seg = [s for s in plan["segments"] if s["type"] == "imu"][0]
    T_wc0 = np.array(plan["cam"][seg["f0"]])
    T_wb = np.array(plan["board"])
    T_cb0 = np.linalg.inv(T_wc0) @ T_wb
    product = load_product("cam-nav-a")
    truth_module = nominal_module("PR-0001", product.nominal, np.random.default_rng(7))
    cal = json.loads((OUT / "station" / "units" / "PR-0001" / "calibration.json").read_text())
    intr_est = Intrinsics.from_opencv((cal["width"], cal["height"]), np.array(cal["K"]), np.array(cal["dist"]))
    rng = np.random.default_rng(42)
    truth = camimu.ImuTruth(np.array(plan["cam_imu_true"])[:3, :3], rng.normal(0, np.radians(0.3), 3), 0.0073)
    r = camimu.run_demo(product, truth_module, T_cb0, truth, intr_est, render_images=True)
    r["serial"] = "PR-0001"
    r["limits"] = camimu.LIMITS
    r["film_frames"] = [seg["f0"], seg["f1"]]
    tmp = OUT / "camimu.json.tmp"
    tmp.write_text(json.dumps(r))
    tmp.replace(OUT / "camimu.json")
    print(json.dumps({k: r[k] for k in ("frames_used", "frames_dropped", "median_corners", "estimate", "truth", "error", "verdict")}, indent=1))


if __name__ == "__main__":
    main()
