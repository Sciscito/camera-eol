"""Image formation for the simulated bench.

Each output pixel is traced back through the distortion model to a ray, the ray is intersected
with the target plane, and the printed reflectance is sampled there. Rendering is done at 2x
and box-filtered down (pixel integration), then optics and sensor effects are applied in the
order they happen physically: lens shading and blur, motion during exposure, photon and read
noise, sensor defects, 8-bit quantisation.

This is an independent forward model: the calibration code never sees anything from here except
the final 8-bit images.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Intrinsics

SUPERSAMPLE = 2


@dataclass
class Optics:
    blur_sigma_px: float = 0.55          # lens + focus PSF, Gaussian sigma in pixels
    shading_a: float = 0.55              # relative illumination 1 / (1 + a r^2)^2, r normalised to the half-diagonal
    dust: list = field(default_factory=list)       # [(x, y, radius_px, depth 0..1)] particles on the cover glass
    hot_pixels: np.ndarray | None = None  # (N, 2) int pixel coordinates stuck high


@dataclass
class Exposure:
    gain_dn_per_e: float = 0.025         # 8-bit DN per electron (full well ~10 ke- -> 255 DN)
    read_noise_e: float = 6.0
    scene_e: float = 8500.0              # electrons for a reflectance-1 surface at the image centre


@dataclass
class Disturbance:
    """Bench-side, transient effects. They are not module defects and must not fail a module."""
    motion_px: tuple[float, float] = (0.0, 0.0)  # image-space smear during the exposure
    glare: tuple[float, float, float, float] | None = None  # (x, y, sigma_px, amplitude in reflectance units)


class RayCache:
    """Undistorted ray for every super-sampled pixel of one camera. Computed once per module."""

    def __init__(self, intr: Intrinsics):
        s = SUPERSAMPLE
        W, H = intr.width * s, intr.height * s
        # Fine pixel j has its centre at output coordinate (j + 0.5) / s - 0.5. Every ray is solved
        # exactly: interpolating a coarse grid with cv2.remap would quantise positions to 1/32 of a cell.
        u = (np.arange(W, dtype=np.float64) + 0.5) / s - 0.5
        v = (np.arange(H, dtype=np.float64) + 0.5) / s - 0.5
        U, V = np.meshgrid(u, v)
        n = intr.undistort_normalized(np.column_stack([U.ravel(), V.ravel()]))
        self.x = n[:, 0].reshape(H, W).astype(np.float32)
        self.y = n[:, 1].reshape(H, W).astype(np.float32)
        self.intr = intr


class TexturePyramid:
    def __init__(self, texture: np.ndarray, texels_per_m: float, margin_m: float,
                 scale: tuple[float, float] = (1.0, 1.0)):
        self.levels = [texture]
        # 2x2 box averages keep texel edges aligned across levels (pyrDown shifts centres by half a texel)
        while min(self.levels[-1].shape) > 64:
            a = self.levels[-1]
            h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
            a = a[:h, :w]
            self.levels.append(((a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) * 0.25)
                               .astype(np.float32))
        self.ppm = texels_per_m
        self.margin = margin_m
        self.scale = scale  # physical print scale in x and y (1.0 = exact)


def render_target(rays: RayCache, R: np.ndarray, t: np.ndarray, tex: TexturePyramid,
                  background: float = 0.18) -> np.ndarray:
    """Reflectance seen by each super-sampled pixel (float32, H*s x W*s).

    R, t: board-to-camera rotation (3x3) and translation (3,) in metres.
    """
    Hm = np.column_stack([R[:, 0], R[:, 1], t])  # board (X, Y, 1) -> normalised image (homogeneous)
    Hinv = np.linalg.inv(Hm).astype(np.float32)
    x, y = rays.x, rays.y
    b0 = Hinv[0, 0] * x + Hinv[0, 1] * y + Hinv[0, 2]
    b1 = Hinv[1, 0] * x + Hinv[1, 1] * y + Hinv[1, 2]
    b2 = Hinv[2, 0] * x + Hinv[2, 1] * y + Hinv[2, 2]
    front = b2 > 1e-9
    b2s = np.where(front, b2, 1.0)
    X = b0 / b2s / tex.scale[0]
    Y = b1 / b2s / tex.scale[1]
    # choose the texture level whose texel roughly matches one super-sampled pixel
    depth = float(np.linalg.norm(t))
    texels_per_px = tex.ppm * depth / (rays.intr.fx * SUPERSAMPLE)
    level = int(np.clip(np.floor(np.log2(max(texels_per_px, 1.0))), 0, len(tex.levels) - 1))
    img = tex.levels[level]
    ppm = tex.ppm / (2 ** level)
    mapx = ((X + tex.margin) * ppm - 0.5).astype(np.float32)
    mapy = ((Y + tex.margin) * ppm - 0.5).astype(np.float32)
    mapx[~front] = -1e6
    out = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
    bg = np.float32(background)
    return np.where(out < 0, bg, out).astype(np.float32)


def shading_map(intr: Intrinsics, a: float) -> np.ndarray:
    yy, xx = np.mgrid[0:intr.height, 0:intr.width].astype(np.float32)
    r2 = ((xx - intr.cx) ** 2 + (yy - intr.cy) ** 2) / ((intr.width / 2) ** 2 + (intr.height / 2) ** 2)
    return (1.0 / (1.0 + a * r2) ** 2).astype(np.float32)


def _gaussian(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return img
    k = int(2 * np.ceil(3.5 * sigma) + 1)
    return cv2.GaussianBlur(img, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)


def _motion(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    L = float(np.hypot(dx, dy))
    if L < 0.3:
        return img
    n = int(np.ceil(L)) * 2 + 1
    k = np.zeros((n, n), np.float32)
    c = n // 2
    steps = max(8, int(L * 4))
    for s in np.linspace(-0.5, 0.5, steps):
        px, py = c + s * dx, c + s * dy
        x0, y0 = int(np.floor(px)), int(np.floor(py))
        fx, fy = px - x0, py - y0
        for (xi, yi, w) in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)),
                            (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xi < n and 0 <= yi < n:
                k[yi, xi] += w
    k /= k.sum()
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)


def expose(radiance_ss: np.ndarray, intr: Intrinsics, optics: Optics, exposure: Exposure,
           disturbance: Disturbance | None, rng: np.random.Generator, shading: np.ndarray | None = None) -> np.ndarray:
    """Super-sampled reflectance -> 8-bit sensor image."""
    img = cv2.resize(radiance_ss, (intr.width, intr.height), interpolation=cv2.INTER_AREA)
    d = disturbance or Disturbance()
    if d.glare is not None:
        gx, gy, gs, ga = d.glare
        yy, xx = np.mgrid[0:intr.height, 0:intr.width].astype(np.float32)
        img = img + ga * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * gs * gs)).astype(np.float32)
    img = img * (shading if shading is not None else shading_map(intr, optics.shading_a))
    img = _gaussian(img, optics.blur_sigma_px)
    img = _motion(img, *d.motion_px)
    for (x, y, r, depth) in optics.dust:
        # a particle on the cover glass casts a soft shadow, a few pixels wide, on the sensor
        yy, xx = np.ogrid[0:intr.height, 0:intr.width]
        img = img * (1.0 - depth * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * r * r))).astype(np.float32)
    electrons = np.clip(img, 0, None) * exposure.scene_e
    electrons = rng.poisson(electrons).astype(np.float32)
    electrons += rng.normal(0.0, exposure.read_noise_e, electrons.shape).astype(np.float32)
    dn = electrons * exposure.gain_dn_per_e
    if optics.hot_pixels is not None and len(optics.hot_pixels):
        hp = optics.hot_pixels
        dn[hp[:, 1], hp[:, 0]] = 230.0 + 25.0 * rng.random(len(hp))
    return np.clip(np.rint(dn), 0, 255).astype(np.uint8)


def flat_field(intr: Intrinsics, optics: Optics, exposure: Exposure, rng: np.random.Generator,
               level: float = 0.55) -> np.ndarray:
    """Image of a uniform diffuse light panel filling the field of view."""
    rad = np.full((intr.height * SUPERSAMPLE, intr.width * SUPERSAMPLE), level, np.float32)
    return expose(rad, intr, optics, exposure, None, rng)
