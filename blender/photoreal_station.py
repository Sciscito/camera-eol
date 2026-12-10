"""Run the real station software on photoreal frames rendered in Blender.

Blender renders what an ideal pinhole at the module's position would see (blender/out/camviews,
one canvas per plan pose, linear radiance, wide field, 2x supersampled). This file turns each canvas
into what *this* module's sensor would deliver: its own lens distortion and principal point
(the hidden truth), relative illumination, PSF, photon and read noise, 8-bit quantisation. Then it
plugs those frames into the station through the same hardware interfaces (CameraDevice, Positioner,
Lighting) as the simulator and the real drivers. station.py is not modified and never sees the truth.

Honest limits: the flat-field image is still the analytic model (no light panel in the Blender cell);
the camera views are rendered at the poses the robot reaches (IK error < 0.05 mm), no robot jitter.

    python blender/photoreal_station.py [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cameraeol.config import load_product          # noqa: E402
from cameraeol.hal import CameraDevice, Lighting, Positioner  # noqa: E402
from cameraeol.render import Exposure, Optics, expose, flat_field, shading_map  # noqa: E402
from cameraeol.sim import SimClock, nominal_module   # noqa: E402
from cameraeol.station import Station                # noqa: E402

OUT = ROOT / "blender" / "out"
FRAMES = OUT / "station" / "frames"


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


class RenderedWorld:
    def __init__(self, truth, plan_segments, canvas):
        self.truth = truth
        self.intr = truth.intr()
        self.canvas = canvas
        self.pose = None
        self.mode = "target"
        self.rng = np.random.default_rng(truth.seed)
        self.storage = b""
        self.gain = None
        self.shots = {}
        self.optics = Optics(truth.blur_sigma_px, truth.shading_a, [], np.asarray(truth.hot_pixels, int).reshape(-1, 2))
        self.exposure = Exposure()
        self.shading = shading_map(self.intr, truth.shading_a)
        self.files = {s["pose_index"]: OUT / "camviews" / f"{s['label']}.png"
                      for s in plan_segments if s["type"] == "capture" and "pose_index" in s}
        # where each output pixel of THIS module looks, in canvas pixels (inverse of its distortion)
        W, H = self.intr.size
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        n = self.intr.undistort_normalized(np.column_stack([uu.ravel(), vv.ravel()]))
        f, cw, ch = canvas["fx"], canvas["width"], canvas["height"]
        SS = int(round(canvas["fx"] / self.intr.fx)) or 2
        # sample the canvas on an SS x SS grid inside each output pixel, then average (pixel integration)
        self.maps = []
        for dy in (np.arange(SS) + 0.5) / SS - 0.5:
            for dx in (np.arange(SS) + 0.5) / SS - 0.5:
                nn = self.intr.undistort_normalized(np.column_stack([uu.ravel() + dx, vv.ravel() + dy]))
                mx = (f * nn[:, 0] + cw / 2 - 0.5).reshape(H, W).astype(np.float32)
                my = (f * nn[:, 1] + ch / 2 - 0.5).reshape(H, W).astype(np.float32)
                self.maps.append((mx, my))
        self.inside = bool(np.all([(m[0].min() > 0) & (m[0].max() < cw - 1) & (m[1].min() > 0) & (m[1].max() < ch - 1)
                                   for m in self.maps]))

    def _target_white(self, acc: np.ndarray) -> float:
        """Median radiance on the printed white margin of the target (its pose is known for the commissioning)."""
        from cameraeol.board import BoardSpec
        spec = BoardSpec()
        m = spec.margin_m / 2
        xs = np.linspace(0, spec.width_m, 40)
        ys = np.linspace(0, spec.height_m, 30)
        pts = np.concatenate([np.column_stack([xs, np.full_like(xs, -m)]), np.column_stack([xs, np.full_like(xs, spec.height_m + m)]),
                              np.column_stack([np.full_like(ys, -m), ys]), np.column_stack([np.full_like(ys, spec.width_m + m), ys])])
        P = np.column_stack([pts, np.zeros(len(pts))])
        cam = (self.pose.R() @ P.T).T + self.pose.t()
        px = self.intr.project(cam)
        W, H = self.intr.size
        ok = (px[:, 0] > 2) & (px[:, 0] < W - 3) & (px[:, 1] > 2) & (px[:, 1] < H - 3)
        px = np.rint(px[ok]).astype(int)
        return float(np.median(acc[px[:, 1], px[:, 0]]))

    def frame(self) -> np.ndarray:
        raw = cv2.imread(str(self.files[self.pose.index]), cv2.IMREAD_UNCHANGED)
        if raw.ndim == 3:
            raw = raw[..., 0]
        lin = srgb_to_linear(raw.astype(np.float32) / 65535.0).astype(np.float32)
        acc = np.zeros((self.intr.height, self.intr.width), np.float32)
        for mx, my in self.maps:
            acc += cv2.remap(lin, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        acc /= len(self.maps)
        # fixed exposure, set once at commissioning like a real station: the white quiet zone of the target
        # at the first pose sits near 80 % of full scale. Brighter things (lit bench, windows) may clip.
        if self.gain is None:
            self.gain = 0.80 / max(self._target_white(acc), 1e-6)
        refl = acc * self.gain
        return expose(refl, self.intr, self.optics, self.exposure, None, self.rng, self.shading)


class RenderedCamera(CameraDevice):
    def __init__(self, w: RenderedWorld):
        self.w = w

    def serial_number(self):
        return self.w.truth.serial

    def resolution(self):
        return self.w.intr.size

    def capture(self):
        if self.w.mode == "flat":
            img = flat_field(self.w.intr, self.w.optics, self.w.exposure, self.w.rng)
            name = "flat"
        else:
            img = self.w.frame()
            n = self.w.shots.get(self.w.pose.label, 0)
            self.w.shots[self.w.pose.label] = n + 1
            name = f"{self.w.pose.index:02d}-{self.w.pose.label}-{n}"
        # every frame the station received, full resolution, for the replay page
        FRAMES.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(FRAMES / f"{name}.png"), img)
        return img

    def write_calibration(self, blob):
        self.w.storage = bytes(blob)

    def read_calibration(self):
        return self.w.storage


class RenderedPositioner(Positioner):
    def __init__(self, w, clock):
        self.w, self.clock = w, clock

    def move_to(self, pose):
        self.w.pose = pose
        self.clock.wait(1.1)

    def settle(self):
        self.clock.wait(0.15)


class RenderedLighting(Lighting):
    def __init__(self, w):
        self.w = w

    def target_mode(self):
        self.w.mode = "target"

    def flat_field_mode(self):
        self.w.mode = "flat"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--serial", default="PR-0001")
    a = ap.parse_args()
    plan = json.loads((OUT / "plan.json").read_text())
    canvas = json.loads((OUT / "camviews" / "canvas.json").read_text())
    product = load_product("cam-nav-a")
    truth = nominal_module(a.serial, product.nominal, np.random.default_rng(a.seed))
    w = RenderedWorld(truth, plan["segments"], canvas)
    if not w.inside:
        raise SystemExit("canvas too small for this module's field of view")
    clock = SimClock()
    out = OUT / "station"
    st = Station(product, RenderedCamera(w), RenderedPositioner(w, clock), RenderedLighting(w), clock, out,
                 timestamp="photoreal", software="camera-eol (photoreal bench)")
    res = st.run_unit()
    unit = out / "units" / a.serial
    cal = json.loads((unit / "calibration.json").read_text()) if (unit / "calibration.json").exists() else {}
    K, d = cal.get("K"), (cal.get("dist") or [])
    est = {"fx": K[0][0], "fy": K[1][1], "cx": K[0][2], "cy": K[1][2], "k1": d[0], "k2": d[1]} if K else {}
    rec = json.loads((unit / "unit.json").read_text())
    t = truth.intrinsics
    cmp = {k: {"truth": round(t[k], 5), "estimate": round(est.get(k, float("nan")), 5),
               "error": round(est.get(k, float("nan")) - t[k], 5)} for k in ("fx", "fy", "cx", "cy", "k1", "k2")}
    report = {"serial": a.serial, "verdict": res.get("verdict"), "truth_vs_estimate": cmp,
              "reproj_px": cal.get("rms_px"), "calibration": rec.get("calibration"), "failures": rec.get("failures"),
              "events": rec.get("events")}
    tmp = unit / "photoreal_check.json.tmp"
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(unit / "photoreal_check.json")
    print(json.dumps({k: report[k] for k in ("verdict", "truth_vs_estimate", "reproj_px", "failures")}, indent=1))


if __name__ == "__main__":
    main()
