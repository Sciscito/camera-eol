"""Proof for focus.py: the e-SFR checked against a known blur, then four modules through the robot's focus sweep.

Simulator side (it knows the truth): a chart of slanted dark squares is rendered through the nominal camera at each
robot distance, with each image zone blurred by the thin-lens defocus of that zone (lens position error, tilt of the
image plane, the lens's own blur). The station side (focus.py) only receives the 8-bit images.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.special import erf

from . import focus
from .render import Exposure, RayCache, SUPERSAMPLE, shading_map

DISTANCES_MM = (90, 105, 125, 150, 180, 215, 260)   # chart squares stay large enough for a clean edge
TILE_M, SQUARE_M, SLANT_DEG = 0.040, 0.026, 5.0
WHITE, BLACK = 0.85, 0.06


def chart_tile(texels: int = 800) -> np.ndarray:
    """One period of the sharpness chart: a dark square tilted by 5 degrees on white (ISO 12233 slanted edge)."""
    s = 4
    n = texels * s
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n * TILE_M - TILE_M / 2
    a = np.radians(SLANT_DEG)
    u, v = np.cos(a) * xx + np.sin(a) * yy, -np.sin(a) * xx + np.cos(a) * yy
    sq = (np.abs(u) <= SQUARE_M / 2) & (np.abs(v) <= SQUARE_M / 2)
    hi = np.where(sq, BLACK, WHITE).astype(np.float32)
    return cv2.resize(hi, (texels, texels), interpolation=cv2.INTER_AREA)


class Bench:
    def __init__(self, product, seed: int = 3):
        self.intr = product.nominal
        self.rays = RayCache(self.intr)
        self.tiles = [chart_tile(n) for n in (800, 400, 200, 100)]   # prefiltered levels: no aliasing far away
        self.shade = shading_map(self.intr, 0.55)
        self.exp = Exposure()
        self.rng = np.random.default_rng(seed)
        self.pitch = focus.LENS["pixel_pitch_um"] * 1e-3
        self.f_mm = self.intr.fx * self.pitch

    def _radiance(self, d_m: float, x0: int, y0: int, w: int, h: int) -> np.ndarray:
        s = SUPERSAMPLE
        X = self.rays.x[y0 * s:(y0 + h) * s, x0 * s:(x0 + w) * s] * d_m + 0.0013
        Y = self.rays.y[y0 * s:(y0 + h) * s, x0 * s:(x0 + w) * s] * d_m + 0.0021
        texels_per_px = self.tiles[0].shape[0] / TILE_M * d_m / (self.intr.fx * s)
        tile = self.tiles[int(np.clip(np.floor(np.log2(max(texels_per_px, 1.0))), 0, len(self.tiles) - 1))]
        n = tile.shape[0]
        ppm = n / TILE_M
        mx = np.mod(X * ppm - 0.5, n).astype(np.float32)
        my = np.mod(Y * ppm - 0.5, n).astype(np.float32)
        return cv2.remap(tile, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def zone_sigma(self, module: dict, d_mm: float, zx: float, zy: float) -> float:
        """Truth: Gaussian-equivalent blur of one zone for a lens at module['offset_um'] beyond its target position,
        an image plane tilted by module['tilt_deg'], a lens whose best blur is module['sigma0']."""
        f = self.f_mm
        w_t = 1.0 / (focus.LENS["focus_distance_m"] * 1000 - f)
        X, Y = (zx - self.intr.cx) * self.pitch, (zy - self.intr.cy) * self.pitch
        ty, tx = np.radians(module["tilt_deg"])
        v_lens = f + f * f * w_t + module["offset_um"] * 1e-3 + np.tan(ty) * X + np.tan(tx) * Y
        v_img = f + f * f / (d_mm - f)
        c = abs(v_lens - v_img) / focus.LENS["f_number"]
        return float(np.hypot(module["sigma0"], c / 4.0 / self.pitch))

    def image(self, module: dict, d_mm: float, half: int = 260) -> np.ndarray:
        W, H = self.intr.width, self.intr.height
        out = np.full((H, W), 40, np.uint8)
        for z, (zx, zy) in focus.zone_centres(W, H).items():
            x0, y0 = int(max(zx - half, 0)), int(max(zy - half, 0))
            w, h = int(min(zx + half, W)) - x0, int(min(zy + half, H)) - y0
            rad = cv2.resize(self._radiance(d_mm / 1000, x0, y0, w, h), (w, h), interpolation=cv2.INTER_AREA)
            img = rad * self.shade[y0:y0 + h, x0:x0 + w]
            sg = self.zone_sigma(module, d_mm, zx, zy)
            k = int(2 * np.ceil(3.5 * sg) + 1)
            img = cv2.GaussianBlur(img, (k, k), sg, borderType=cv2.BORDER_REPLICATE)
            e = self.rng.poisson(np.clip(img, 0, None) * self.exp.scene_e).astype(np.float32)
            e += self.rng.normal(0, self.exp.read_noise_e, e.shape).astype(np.float32)
            out[y0:y0 + h, x0:x0 + w] = np.clip(np.rint(e * self.exp.gain_dn_per_e), 0, 255).astype(np.uint8)
        return out

    def sweep(self, module: dict) -> list:
        return [(d, focus.measure_image(self.image(module, d))) for d in DISTANCES_MM]


def synthetic_edge(sigma: float, rng, angle_deg: float = 5.0, rows: int = 40, cols: int = 28, ss: int = 8,
                   noise_dn: float = 1.0) -> np.ndarray:
    """A slanted edge blurred by a known Gaussian, then integrated over each pixel: the answer is known exactly."""
    yy, xx = np.mgrid[0:rows * ss, 0:cols * ss]
    x, y = (xx + 0.5) / ss - 0.5, (yy + 0.5) / ss - 0.5
    a = np.radians(angle_deg)
    dist = (x - cols / 2 - np.tan(a) * (y - rows / 2)) * np.cos(a)
    hi = 30 + 170 * 0.5 * (1 + erf(dist / (np.sqrt(2) * sigma)))
    img = hi.reshape(rows, ss, cols, ss).mean(axis=(1, 3))
    return np.clip(img + rng.normal(0, noise_dn, img.shape), 0, 255)


def validate_esfr(seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    out = []
    for sg in (0.5, 0.8, 1.2, 1.8):
        meas = [focus.esfr(synthetic_edge(sg, rng)) for _ in range(6)]
        m50 = [m["mtf50"] for m in meas]
        f = meas[0]["freq"]
        sel = f <= 0.6
        out.append({"sigma_px": sg, "mtf50_true": round(focus.mtf50_of_sigma(sg), 4),
                    "mtf50_measured": round(float(np.mean(m50)), 4), "mtf50_spread": round(float(np.std(m50)), 4),
                    "freq": [round(float(x), 4) for x in f[sel]],
                    "mtf_measured": [round(float(x), 4) for x in np.mean([m["mtf"][:sel.sum()] for m in meas], 0)],
                    "mtf_true": [round(float(x), 4) for x in focus.gaussian_system_mtf(f[sel], sg)]})
    for o in out:
        o["error_pct"] = round(100 * (o["mtf50_measured"] / o["mtf50_true"] - 1), 2)
    return {"cases": out, "max_error_pct": max(abs(o["error_pct"]) for o in out)}


MODULES = {
    "bon": {"label": "Bon module", "offset_um": 2.0, "tilt_deg": (0.05, -0.04), "sigma0": 0.55},
    "defocalise": {"label": "Objectif mal vissé", "offset_um": 24.0, "tilt_deg": (0.06, 0.03), "sigma0": 0.55},
    "bascule": {"label": "Capteur basculé", "offset_um": 3.0, "tilt_deg": (0.90, 0.20), "sigma0": 0.55},
    "mou": {"label": "Objectif mou", "offset_um": 1.0, "tilt_deg": (0.03, 0.02), "sigma0": 1.25},
}


def _pack(res: focus.FocusResult, sweep: list, module: dict, bench: Bench) -> dict:
    zones = {}
    for z, v in res.zones.items():
        pts = [{"d": d, "mtf50": round(m[z]["mtf50"], 4), "sigma": round(m[z]["sigma_px"], 4)}
               for d, m in sweep if m.get(z)]
        fit = None
        if v:
            K = focus.blur_gain(bench.f_mm)
            fit = [{"d": d, "mtf50": round(focus.mtf50_of_sigma(np.sqrt(max(v["s0_2"] + K ** 2 * (
                1 / (d - bench.f_mm) - v["w_star"]) ** 2, 1e-6))), 4)} for d in np.linspace(80, 280, 51)]
            v = {k: round(float(x), 5) if isinstance(x, (float, np.floating)) else x for k, x in v.items()}
        zones[z] = {"points": pts, "fit": fit, "summary": v}
    return {"verdict": res.verdict, "failures": res.failures, "advice": res.advice,
            "offset_um": {"true": module["offset_um"], "measured": round(res.lens_offset_um, 2)},
            "tilt_deg": {"true": list(module["tilt_deg"]), "measured": [round(t, 3) for t in res.tilt_deg]},
            "sigma0": {"true": module["sigma0"], "measured": round(res.zones["centre"]["sigma0_px"], 3)
                       if res.zones.get("centre") else None},
            "turn_deg": round(res.turn_deg, 1), "zones": zones}


def run_demo(seed: int = 3) -> dict:
    from .config import load_product
    bench = Bench(load_product("cam-nav-a"), seed)
    out = {"lens": focus.LENS, "limits": focus.LIMITS, "f_mm": round(bench.f_mm, 3),
           "distances_mm": list(DISTANCES_MM), "esfr": validate_esfr(), "modules": {}}
    for key, m in MODULES.items():
        sw = bench.sweep(m)
        res = focus.analyse(sw, bench.f_mm)
        out["modules"][key] = {"label": m["label"], **_pack(res, sw, m, bench)}
        if res.verdict == "ADJUST":
            # the operator turns the lens as told, a little off (5 % and 1.5 degrees), and the station measures again
            turned = res.turn_deg * 1.05 + 1.5
            m2 = dict(m, offset_um=m["offset_um"] - turned / 360 * focus.LENS["thread_pitch_mm"] * 1000)
            sw2 = bench.sweep(m2)
            r2 = focus.analyse(sw2, bench.f_mm)
            out["modules"][key]["after"] = {"turned_deg": round(turned, 1), **_pack(r2, sw2, m2, bench)}
    sample = bench.image(MODULES["defocalise"], 180)
    out["sample_png"] = None
    out["_sample"] = sample
    return out


def main(argv=None) -> int:
    import argparse
    import base64
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="cameraeol focus")
    ap.add_argument("--out", default="runs/focus.json")
    ap.add_argument("--web", help="also write window.FOCUS=... for docs/cellule.html")
    a = ap.parse_args(argv)
    r = run_demo()
    sample = r.pop("_sample")
    zc = focus.zone_centres(sample.shape[1], sample.shape[0])
    crops = {}
    for z, (x, y) in zc.items():
        c = sample[int(y) - 64:int(y) + 64, int(x) - 64:int(x) + 64]
        ok, buf = cv2.imencode(".png", c)
        crops[z] = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()
    r["sample_crops"] = crops
    r.pop("sample_png")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.web:
        Path(a.web).write_text("window.FOCUS=" + json.dumps(r, ensure_ascii=False, separators=(",", ":")) + ";",
                               encoding="utf-8")
    e = r["esfr"]
    print(f"e-SFR contre la vérité : MTF50 à {e['max_error_pct']} % près au pire, sur {len(e['cases'])} flous connus")
    for k, m in r["modules"].items():
        print(f"  {m['label']:<20s} {m['verdict']:<7s} décalage {m['offset_um']['measured']:+.1f} µm "
              f"(vrai {m['offset_um']['true']:+.1f}) · bascule {m['tilt_deg']['measured']} (vrai {m['tilt_deg']['true']}) "
              f"· {m['advice']}")
        if "after" in m:
            print(f"  {'  après réglage':<20s} {m['after']['verdict']:<7s} décalage {m['after']['offset_um']['measured']:+.1f} µm "
                  f"(vrai {m['after']['offset_um']['true']:+.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
