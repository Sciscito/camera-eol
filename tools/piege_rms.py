"""The RMS trap: a low reprojection error does not mean a good calibration.

Same module, two pose plans. With the target always facing the camera, the solver fits the images
almost perfectly and still gets the focal length wrong: focal length and distance are confounded
when the target is never tilted. A station that only checks the reprojection error accepts it.
This one looks at coverage, parameter uncertainty and views it has never seen, and refuses.

    python tools/piege_rms.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

from cameraeol.config import load_product  # noqa: E402
from cameraeol.runner import product_path, run_one  # noqa: E402
from cameraeol.sim import nominal_module  # noqa: E402


def main() -> int:
    product = load_product("cam-nav-a")
    m = nominal_module("PIEGE-RMS", product.nominal, np.random.default_rng(5))
    clean = {"motion_blur_prob": 0.0, "glare_prob": 0.0, "target_stretch": (1.0, 1.0)}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind, label in (("frontal", "mire toujours de face"), ("engineered", "plan conçu (inclinaisons, coins)")):
            rec, _ = run_one(m.to_dict(), str(product_path(product)), tmp, clean, "", "piege-rms", plan_kind=kind)
            c = rec["calibration"]
            t = m.intrinsics
            rows.append((label, c["rms_px"], c["holdout_rms_px"], c["coverage"], c["sigma"]["fx"],
                         c["intrinsics"]["fx"] - t["fx"], c["intrinsics"]["cx"] - t["cx"], rec["verdict"],
                         [x["code"] for x in rec["checks"] if x["group"] == "validity" and not x["ok"]]))
    print(f"{'plan':<34s} {'reproj':>7s} {'valid.':>7s} {'couv.':>6s} {'sigma fx':>8s} {'err fx':>7s} {'err cx':>7s}  verdict")
    for r in rows:
        print(f"{r[0]:<34s} {r[1]:7.3f} {r[2]:7.3f} {r[3]:6.2f} {r[4]:8.2f} {r[5]:+7.2f} {r[6]:+7.2f}  {r[7]}"
              + (f" ({', '.join(r[8])})" if r[8] else ""))
    print("\nerreurs en pixels, contre la vérité du simulateur. Reprojection faible dans les deux cas ;"
          " seule la station qui contrôle la validité de la mesure voit le problème.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
