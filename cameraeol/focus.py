"""Sharpness to the ISO 12233 slanted-edge method, and focus adjustment: not only judge a soft module, say how to fix it.

Three separate questions, three separate answers:
  * measure    e-SFR (ISO 12233 slanted edge): edge position on every row, edge-spread function oversampled 4x
               along the edge normal, derivative, window, Fourier transform. No blur model is assumed: the MTF curve
               is what the image says. MTF50 (cycles/pixel) is the number a lens supplier recognises.
  * diagnose   a through-focus sweep: the robot steps the module through several distances from a sharpness chart,
               five zones of the image are measured at each step. Thin lens: the image of a plane at distance d
               forms at v = f + f^2 w with w = 1/(d - f), so defocus is linear in w. The blur law of the lens design
               (f-number, pixel pitch) turns each zone's blur into the w where that zone would be sharpest, then
               into where the lens sits relative to where it should sit (focus distance of the product).
  * decide     the centre gives the focus error: adjustable with the lens thread, so the station says how many
               degrees to turn and which way. The corners give the tilt of the image plane: the thread cannot fix it,
               it comes from gluing (active alignment) or a bent holder. The best blur any zone reaches gives the lens
               itself: a soft lens is not a focus problem and must not be "adjusted".

What is assumed, said plainly: a thin lens with a flat image plane apart from tilt (real wide-angle lenses add field
curvature and astigmatism, which the reference module measures once at commissioning), the lens f-number from its
datasheet, Gaussian-equivalent blur for the through-focus fit (the verdict itself uses the measured MTF50).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LENS = {
    "pixel_pitch_um": 3.0,        # OV9281-class 1280x800 sensor
    "width_px": 1280,
    "height_px": 800,
    "f_number": 2.0,              # lens datasheet
    "thread_pitch_mm": 0.5,       # M12 x 0.5 lens thread; screwing in brings the lens closer to the sensor
    "focus_distance_m": 20.0,     # where the navigation camera must be sharp (product requirement, assumed here)
}
LIMITS = {
    "focus_tolerance_um": 5.0,    # lens position error left as is (blur it adds stays under 0.3 px)
    "mtf50_centre_min": 0.25,     # cycles/pixel, at the focus distance, after adjustment (nominal lens: 0.30)
    "mtf50_corner_min": 0.20,
    "fit_residual_max_px": 0.06,  # through-focus fit residual (blur, px rms); above it the sweep is not trusted
    "min_steps": 5,
}
ZONES = {"centre": (0.0, 0.0), "haut-gauche": (-0.7, -0.7), "haut-droite": (0.7, -0.7),
         "bas-gauche": (-0.7, 0.7), "bas-droite": (0.7, 0.7)}       # fraction of the half-width / half-height


# ---------------------------------------------------------------------------------------------- e-SFR, ISO 12233

def _centroids(img: np.ndarray) -> np.ndarray:
    d = np.zeros_like(img)
    d[:, 1:-1] = img[:, 2:] - img[:, :-2]
    w = np.abs(d) * np.hamming(img.shape[1])[None, :]
    s = w.sum(1)
    s[s == 0] = 1.0
    return (w * np.arange(img.shape[1])[None, :]).sum(1) / s


def esfr(roi: np.ndarray, oversample: int = 4) -> dict | None:
    """MTF of one near-vertical edge (dark on one side, bright on the other). Returns freq (cy/px), mtf, mtf50,
    the edge angle, or None when the edge is unusable (too straight, too few rows, too little contrast)."""
    img = roi.astype(np.float64)
    H, W = img.shape
    if H < 10 or W < 8 or np.ptp(img) < 20:
        return None
    rows = np.arange(H)
    c = _centroids(img)
    p = np.polyfit(rows, c, 1)
    # second pass, ISO 2017: window re-centred on the fitted edge of each row
    d = np.zeros_like(img)
    d[:, 1:-1] = np.abs(img[:, 2:] - img[:, :-2])
    xs = np.arange(W)[None, :] - np.polyval(p, rows)[:, None]
    win = 0.54 + 0.46 * np.cos(np.pi * np.clip(xs / (W / 2), -1, 1))
    w = d * win
    s = w.sum(1)
    s[s == 0] = 1.0
    p = np.polyfit(rows, (w * np.arange(W)[None, :]).sum(1) / s, 1)
    angle = float(np.degrees(np.arctan(p[0])))
    if abs(angle) < 1.0 or abs(angle) > 30.0:
        return None                                   # too few phases across the pixel grid, or not an edge
    dist = (np.arange(W)[None, :] - np.polyval(p, rows)[:, None]) * np.cos(np.radians(angle))
    k = np.floor(dist.ravel() * oversample).astype(int)
    k -= k.min()
    n = k.max() + 1
    cnt = np.bincount(k, minlength=n).astype(np.float64)
    esf = np.bincount(k, weights=img.ravel(), minlength=n)
    ok = cnt > 0
    if ok.sum() < 0.8 * n:
        return None
    esf = np.interp(np.arange(n), np.flatnonzero(ok), esf[ok] / cnt[ok])
    lsf = np.zeros(n)
    lsf[1:-1] = (esf[2:] - esf[:-2]) / 2.0
    lsf[0], lsf[-1] = lsf[1], lsf[-2]
    ctr = float((np.abs(lsf) * np.arange(n)).sum() / max(np.abs(lsf).sum(), 1e-12))
    win = 0.54 + 0.46 * np.cos(2 * np.pi * (np.arange(n) - ctr) / n)
    spec = np.abs(np.fft.rfft(lsf * win))
    if spec[0] <= 0:
        return None
    freq = np.arange(len(spec)) * oversample / n     # cycles per pixel
    corr = np.sinc(2 * freq / oversample)             # central difference over two bins
    mtf = spec / spec[0] / np.where(corr > 0.1, corr, 1.0)
    keep = freq <= 1.0
    freq, mtf = freq[keep], mtf[keep]
    return {"freq": freq, "mtf": mtf, "mtf50": _crossing(freq, mtf, 0.5), "angle_deg": angle}


def _crossing(freq: np.ndarray, mtf: np.ndarray, level: float) -> float:
    below = np.flatnonzero(mtf < level)
    if len(below) == 0:
        return float(freq[-1])
    i = int(below[0])
    if i == 0:
        return 0.0
    f0, f1, m0, m1 = freq[i - 1], freq[i], mtf[i - 1], mtf[i]
    return float(f0 + (m0 - level) * (f1 - f0) / (m0 - m1))


def gaussian_system_mtf(freq: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian blur followed by the pixel's own square aperture: the reference against which e-SFR is checked."""
    return np.exp(-2 * np.pi ** 2 * sigma_px ** 2 * freq ** 2) * np.abs(np.sinc(freq))


def mtf50_of_sigma(sigma_px: float) -> float:
    f = np.linspace(0, 1, 4001)
    return _crossing(f, gaussian_system_mtf(f, sigma_px), 0.5)


_SIG = np.linspace(0.05, 6.0, 1200)
_M50 = None


def sigma_of_mtf50(mtf50: float) -> float:
    """Gaussian-equivalent blur with the same MTF50 (pixel aperture included). MTF50 is read where the signal is
    strong; a fit over the whole curve would be pulled by the noise floor at high frequency."""
    global _M50
    if _M50 is None:
        _M50 = np.array([mtf50_of_sigma(x) for x in _SIG])
    return float(np.interp(-mtf50, -_M50, _SIG))


# ----------------------------------------------------------------------------- edges of a slanted-square chart

def zone_edges(gray: np.ndarray, centre_xy: tuple[float, float]) -> list[np.ndarray]:
    """Edge regions around one image zone: the dark slanted square nearest the zone centre gives a near-vertical
    edge (its left side) and a near-horizontal one (its top side, returned transposed). The search window grows
    until a whole square fits in it (squares look larger when the robot brings the module close)."""
    for half in (90, 170, 250):
        e = _zone_edges(gray, centre_xy, half)
        if e:
            return e
    return []


def _zone_edges(gray: np.ndarray, centre_xy: tuple[float, float], half: int) -> list[np.ndarray]:
    H, W = gray.shape
    cx, cy = int(round(centre_xy[0])), int(round(centre_xy[1]))
    x0, y0 = max(cx - half, 0), max(cy - half, 0)
    crop = gray[y0:min(cy + half, H), x0:min(cx + half, W)]
    _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bw)
    best, bd = None, 1e9
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 150 or x == 0 or y == 0 or x + w >= crop.shape[1] or y + h >= crop.shape[0]:
            continue
        dd = np.hypot(cent[i][0] - (cx - x0), cent[i][1] - (cy - y0))
        if dd < bd:
            best, bd = i, dd
    if best is None:
        return []
    cnts, _ = cv2.findContours((lab == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    quad = cv2.approxPolyDP(cnts[0], 0.04 * cv2.arcLength(cnts[0], True), True).reshape(-1, 2).astype(np.float64)
    if len(quad) != 4:
        return []
    side = float(np.mean([np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]))
    hw = int(max(4, min(24, 0.22 * side)))                    # across the edge: stay clear of the neighbours
    out = []
    for axis, pick in ((0, 0), (0, -1), (1, 0), (1, -1)):     # left, right, top, bottom sides
        order = np.argsort(quad[:, axis])
        a, b = (quad[order[0]], quad[order[1]]) if pick == 0 else (quad[order[-1]], quad[order[-2]])
        mx, my = (a + b) / 2 + (x0, y0)
        t = b - a
        slope = abs(t[axis] / t[1 - axis]) if abs(t[1 - axis]) > 1e-6 else 1.0
        hl = int(max(6, min(0.30 * side, 0.45 * hw / max(slope, 0.02))))   # the edge drifts at most ~hw/2 sideways
        if axis == 0:
            r = gray[int(my) - hl:int(my) + hl, int(mx) - hw:int(mx) + hw + 1]
            if r.shape == (2 * hl, 2 * hw + 1):
                out.append(r)
        else:
            r = gray[int(my) - hw:int(my) + hw + 1, int(mx) - hl:int(mx) + hl]
            if r.shape == (2 * hw + 1, 2 * hl):
                out.append(r.T)
    return out


def zone_centres(width: int, height: int) -> dict:
    return {z: (width / 2 * (1 + fx), height / 2 * (1 + fy)) for z, (fx, fy) in ZONES.items()}


def measure_image(gray: np.ndarray) -> dict:
    """MTF50 and Gaussian-equivalent blur of each zone of one image of the sharpness chart."""
    out = {}
    for z, c in zone_centres(gray.shape[1], gray.shape[0]).items():
        res = [r for r in (esfr(e) for e in zone_edges(gray, c)) if r is not None]
        if not res:
            out[z] = None
            continue
        out[z] = {"mtf50": float(np.median([r["mtf50"] for r in res])),
                  "sigma_px": float(np.median([sigma_of_mtf50(r["mtf50"]) for r in res])),
                  "edges": len(res), "curve": res[0]}
    return out


# ------------------------------------------------------------------------------------------ through-focus fit

def _w(d_mm: float, f_mm: float) -> float:
    return 1.0 / (d_mm - f_mm)


def blur_gain(f_mm: float, lens: dict = LENS) -> float:
    """Blur (Gaussian-equivalent, px) per unit of w (1/mm): defocus f^2 w, blur disc of diameter defocus / N,
    a uniform disc of diameter c has a one-dimensional standard deviation c / 4."""
    return f_mm ** 2 / lens["f_number"] / 4.0 / (lens["pixel_pitch_um"] * 1e-3)


def _fit(w: np.ndarray, sigma_px: np.ndarray, K2: float) -> tuple[float, float, np.ndarray]:
    y = sigma_px ** 2 - K2 * w ** 2
    A = np.column_stack([np.ones_like(w), w])
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    w_star = -b / (2 * K2)
    s0_2 = a - K2 * w_star ** 2
    pred = np.sqrt(np.clip(s0_2 + K2 * (w - w_star) ** 2, 1e-9, None))
    return float(w_star), float(s0_2), sigma_px - pred


def fit_zone(dist_mm: np.ndarray, sigma_px: np.ndarray, f_mm: float, lens: dict = LENS, min_steps: int = 5) -> dict:
    """sigma^2 = s0^2 + K^2 (w - w*)^2 with K from the lens design: linear in w once K^2 w^2 is moved left.
    One step whose blur disagrees with the others (a dust speck on the chart, a bad edge) is set aside, never more,
    and only while enough steps remain; the residual left decides whether the sweep is trusted."""
    w = np.array([_w(d, f_mm) for d in dist_mm])
    K2 = blur_gain(f_mm, lens) ** 2
    keep = np.ones(len(w), bool)
    w_star, s0_2, res = _fit(w, sigma_px, K2)
    dropped = None
    rms = float(np.sqrt(np.mean(res ** 2)))
    if len(w) > min_steps and rms > 0.03:
        best = None
        for k in range(len(w)):                               # leave each step out in turn, keep the best fit
            m = np.arange(len(w)) != k
            fit = _fit(w[m], sigma_px[m], K2)
            r = float(np.sqrt(np.mean(fit[2] ** 2)))
            if best is None or r < best[0]:
                best = (r, k, fit)
        if best[0] < rms / 2:
            keep[best[1]] = False
            dropped = float(dist_mm[best[1]])
            w_star, s0_2, res = best[2]
    return {"w_star": w_star, "sigma0_px": float(np.sqrt(max(s0_2, 0.0))), "s0_2": s0_2,
            "residual_px": float(np.sqrt(np.mean(res ** 2))), "dropped_mm": dropped, "steps": int(keep.sum())}


def _fr(x: float, d: int) -> str:
    return f"{x:.{d}f}".replace(".", ",")


@dataclass
class FocusResult:
    verdict: str                  # PASS, ADJUST, FAIL, RETEST
    failures: list
    advice: str
    lens_offset_um: float         # + : lens too far from the sensor (sharp too close)
    turn_deg: float               # signed: + screw in, - screw out
    tilt_deg: tuple               # image-plane tilt about the image y axis (left/right) and x axis (top/bottom)
    zones: dict                   # per zone: w_star, sigma0, residual, predicted MTF50 now and after adjustment


def analyse(sweep: list[tuple[float, dict]], f_mm: float, lens: dict = LENS, limits: dict = LIMITS) -> FocusResult:
    """sweep: [(distance_mm, measure_image(...)), ...] from the robot's through-focus steps."""
    pitch = lens["pixel_pitch_um"] * 1e-3
    w_t = _w(lens["focus_distance_m"] * 1000.0, f_mm)
    K = blur_gain(f_mm, lens)
    zones, fails = {}, []
    for z in ZONES:
        pts = [(d, m[z]["sigma_px"]) for d, m in sweep
               if m.get(z) and m[z]["edges"] >= 3 and np.isfinite(m[z]["sigma_px"])]   # three edges that agree
        if len(pts) < limits["min_steps"]:
            zones[z] = None
            continue
        d, s = map(np.array, zip(*pts))
        zones[z] = fit_zone(d, s, f_mm, lens, limits["min_steps"])
    if any(v is None for v in zones.values()):
        return FocusResult("RETEST", ["FOCUS_SWEEP_INCOMPLETE"], "Balayage incomplet : refaire la mesure.", 0, 0, (0, 0),
                           zones)
    if max(v["residual_px"] for v in zones.values()) > limits["fit_residual_max_px"]:
        return FocusResult("RETEST", ["FOCUS_FIT"], "Mesure incohérente avec la loi de flou : refaire la mesure.",
                           0, 0, (0, 0), zones)
    wc = zones["centre"]["w_star"]
    offset_um = f_mm ** 2 * (wc - w_t) * 1000.0         # lens sits this far beyond where it should be
    turn = offset_um / 1000.0 / lens["thread_pitch_mm"] * 360.0
    half_x = ZONES["bas-droite"][0] * lens["width_px"] / 2 * pitch    # zone centres in mm on the sensor
    half_y = ZONES["bas-droite"][1] * lens["height_px"] / 2 * pitch
    vz = {z: f_mm ** 2 * v["w_star"] for z, v in zones.items()}
    dx = (vz["haut-droite"] + vz["bas-droite"] - vz["haut-gauche"] - vz["bas-gauche"]) / 2
    dy = (vz["bas-gauche"] + vz["bas-droite"] - vz["haut-gauche"] - vz["haut-droite"]) / 2
    tilt = (float(np.degrees(np.arctan(dx / (2 * half_x)))), float(np.degrees(np.arctan(dy / (2 * half_y)))))
    for z, v in zones.items():
        now = np.sqrt(v["s0_2"] + K ** 2 * (w_t - v["w_star"]) ** 2)
        after = np.sqrt(v["s0_2"] + K ** 2 * (v["w_star"] - wc) ** 2)     # lens moved so the centre is in focus
        v.update({"mtf50_now": mtf50_of_sigma(now), "mtf50_after": mtf50_of_sigma(after),
                  "mtf50_best": mtf50_of_sigma(v["sigma0_px"]), "lim": limits["mtf50_centre_min" if z == "centre"
                                                                              else "mtf50_corner_min"]})
    if zones["centre"]["mtf50_best"] < limits["mtf50_centre_min"]:
        fails.append("SOFT_LENS")
    elif any(v["mtf50_after"] < v["lim"] for v in zones.values()):
        fails.append("IMAGE_PLANE_TILT")
    if fails:
        why = ("objectif mou : même au meilleur point, le centre n'atteint pas la limite ; ce n'est pas un réglage"
               if "SOFT_LENS" in fails else
               f"plan image basculé de {_fr(abs(tilt[0]), 2)}° / {_fr(abs(tilt[1]), 2)}° : la bague ne corrige pas un "
               "basculement, il vient du collage ou du support")
        return FocusResult("FAIL", fails, why, offset_um, turn, tilt, zones)
    if abs(offset_um) <= limits["focus_tolerance_um"] and all(v["mtf50_now"] >= v["lim"] for v in zones.values()):
        return FocusResult("PASS", [], "Mise au point dans la tolérance : rien à régler.", offset_um, turn, tilt, zones)
    sens = "visser" if turn > 0 else "dévisser"
    adv = (f"{sens.capitalize()} l'objectif de {abs(turn):.0f}° ({_fr(abs(offset_um), 1)} µm "
           f"{'vers le' if turn > 0 else 'loin du'} capteur), puis remesurer.")
    return FocusResult("ADJUST", ["FOCUS"], adv, offset_um, turn, tilt, zones)
