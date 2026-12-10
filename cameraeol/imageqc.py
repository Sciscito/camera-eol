"""Image-level measurements: edge sharpness, frame gates, and flat-field tests.

Sharpness is measured on the target's own square edges (no extra chart): the edge spread function
is sampled across each edge and fitted with a Gaussian-blurred model of the square edge and the
marker border next to it. The fitted sigma gives the 10-90 % edge width and, under a Gaussian-PSF
assumption, an MTF50 estimate. A simplified cousin of the ISO 12233 slanted-edge method: it separates
a focused module from a defocused one, it does not replace an MTF bench. Checked against images of
known blur in tests/test_detection.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .board import Board

ERF_10_90 = 2.5631  # 10-90 % width of a Gaussian edge, in sigmas
MTF50_K = 0.18739   # MTF50 (cycles/pixel) = K / sigma for a Gaussian PSF


@dataclass
class EdgeStats:
    n: int
    width_px: float           # median 10-90 % edge width
    sigma_px: float
    anisotropy: float         # ratio of edge widths, normals near-horizontal vs near-vertical
    mtf50_cpp: float          # cycles per pixel, Gaussian-PSF estimate


@dataclass
class FrameGate:
    ok: bool
    reasons: list = field(default_factory=list)
    n_corners: int = 0
    saturated_frac: float = 0.0
    edge: EdgeStats | None = None


def _erf(x: np.ndarray) -> np.ndarray:
    """Vectorised erf (Abramowitz and Stegun 7.1.26, |error| < 1.5e-7)."""
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
        * np.exp(-a * a)
    return s * y


def _phi(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf(z / np.sqrt(2.0)))


def _band_fit(u: np.ndarray, profiles: np.ndarray, weights: np.ndarray, w0: np.ndarray,
              iters: int = 20) -> np.ndarray:
    """Fit lo + (hi - lo) * [Phi((u - u0) / s) - Phi((u - u0 - w) / s)] to each profile (weighted).

    The profile crosses a black square edge (u = u0) into the white band that separates it from the
    ArUco marker, whose black border starts at u0 + w. On this target the band is only 4-6 px wide in
    typical views: a single-edge model would read the marker border as part of the edge and
    under-estimate the blur exactly where it matters (near the limit). Both edges share the same PSF.
    The band width w is not fitted: it is known from the target geometry and the local square size, which
    keeps the fit well conditioned even when the blur is as wide as the band (defocused modules).
    Returns sigma per profile, NaN where the fit is not usable.
    """
    n = profiles.shape[0]
    U = u[None, :]
    Wt = weights
    lo = np.array([np.percentile(p[m > 0], 5) for p, m in zip(profiles, weights)])
    hi = np.array([np.percentile(p[(m > 0) & (u >= 0) & (u <= w)], 95) if ((m > 0) & (u >= 0) & (u <= w)).any()
                   else p.max() for p, m, w in zip(profiles, weights, w0)])
    u0 = np.zeros(n)
    s = np.full(n, 1.0)
    w = w0.astype(float).copy()
    for _ in range(iters):
        z1 = (U - u0[:, None]) / s[:, None]
        z2 = (U - u0[:, None] - w[:, None]) / s[:, None]
        A = _phi(z1) - _phi(z2)
        g1 = np.exp(-0.5 * z1 * z1) / np.sqrt(2 * np.pi)
        g2 = np.exp(-0.5 * z2 * z2) / np.sqrt(2 * np.pi)
        c = (hi - lo)[:, None]
        r = profiles - (lo[:, None] + c * A)
        J = np.stack([1.0 - A, A,
                      c * (-g1 + g2) / s[:, None],
                      c * (-g1 * z1 + g2 * z2) / s[:, None]], axis=2)
        Jw = J * Wt[..., None]
        JTJ = np.einsum("npi,npj->nij", Jw, J) + 1e-6 * np.eye(4)[None]
        JTr = np.einsum("npi,np->ni", Jw, r)
        try:
            d = np.linalg.solve(JTJ, JTr[..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        lo, hi = lo + d[:, 0], hi + d[:, 1]
        u0 = np.clip(u0 + d[:, 2], -3, 3)
        s = np.clip(s + d[:, 3], 0.2, 8.0)
    A = _phi((U - u0[:, None]) / s[:, None]) - _phi((U - u0[:, None] - w[:, None]) / s[:, None])
    res = (profiles - (lo[:, None] + (hi - lo)[:, None] * A)) * Wt
    rms = np.sqrt((res ** 2).sum(1) / np.maximum(Wt.sum(1), 1))
    contrast = hi - lo
    bad = (contrast < 25) | (np.abs(u0) > 1.5) | (rms > 0.12 * np.abs(contrast))
    return np.where(bad, np.nan, s)


def edge_sharpness(gray: np.ndarray, board: Board, ids: np.ndarray, corners: np.ndarray) -> EdgeStats | None:
    """Edge-spread measurement on the chessboard edges between detected corners.

    Each profile starts inside the black square and runs across the edge, through the white band,
    to the start of the marker's black border, and is fitted with a two-edge model (see _band_fit).
    """
    if len(ids) < 4:
        return None
    pos = {int(i): c for i, c in zip(ids, corners)}
    sq, mk = board.spec.square_m, board.spec.marker_m
    clear = (sq - mk) / 2 / sq                 # white band between square edge and marker, in squares
    border = mk / 7 / sq                       # marker black border (1 of 7 cells for 5x5 markers), in squares
    img = gray.astype(np.float32)
    step = 0.25
    u = np.arange(-5.0, 16.0 + 1e-9, step)
    profiles, weights, w0s, normals = [], [], [], []
    for i, p1 in pos.items():
        r, c = board.grid_index(i)
        for (dr, dc) in ((0, 1), (1, 0)):
            j = board.corner_id(r + dr, c + dc)
            if j is None or j not in pos:
                continue
            p2 = pos[j]
            seg = p2 - p1
            L = float(np.linalg.norm(seg))
            if clear * L < 2.5 or L < 12:
                continue
            d = seg / L
            nrm = np.array([-d[1], d[0]])
            c0 = p1 + 0.5 * seg
            pts = c0[None, :] + np.outer(np.arange(-clear * L - 3, clear * L + 3 + 1e-9, 0.5), nrm)
            probe = cv2.remap(img, pts[:, 0].astype(np.float32)[None], pts[:, 1].astype(np.float32)[None],
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
            k = len(probe) // 2
            side = 1.0 if probe[k + 1:].mean() > probe[:k].mean() else -1.0   # which side is the white square
            # Square size across the edge, on the white side: under perspective it differs from the size
            # along the edge, so it is measured on the neighbouring corners of the next row (or column).
            across = []
            for base, (br, bc) in ((p1, (r, c)), (p2, (r + dr, c + dc))):
                for sgn in (1, -1):
                    q = board.corner_id(br + sgn * dc, bc + sgn * dr)
                    if q is not None and q in pos:
                        t = float(np.dot(pos[q] - base, nrm * side))
                        if t > 0:
                            across.append(t)
            if not across:
                continue
            Ln = float(np.mean(across))
            w0 = clear * Ln
            if w0 < 2.5:
                continue
            for f in (0.35, 0.5, 0.65):
                c0 = p1 + f * seg
                pts = c0[None, :] + np.outer(u * side, nrm)
                prof = cv2.remap(img, pts[:, 0].astype(np.float32)[None], pts[:, 1].astype(np.float32)[None],
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
                lim_in = min(w0 + 0.8 * border * Ln, w0 + 4.0)     # stop inside the marker border
                wt = ((u >= -min(5.0, 0.4 * L)) & (u <= lim_in)).astype(np.float64)
                profiles.append(prof)
                weights.append(wt)
                w0s.append(w0)
                normals.append(np.arctan2(nrm[1], nrm[0]))
    if len(profiles) < 8:
        return None
    sig = _band_fit(u, np.array(profiles, dtype=np.float64), np.array(weights), np.array(w0s))
    ang = np.array(normals)
    ok = np.isfinite(sig)
    if ok.sum() < 8:
        return None
    sig, ang = sig[ok], ang[ok]
    horiz = np.abs(np.cos(ang)) > np.abs(np.sin(ang))  # edge normal mostly along x
    wh = np.median(sig[horiz]) if horiz.sum() >= 4 else np.nan
    wv = np.median(sig[~horiz]) if (~horiz).sum() >= 4 else np.nan
    aniso = float(max(wh, wv) / min(wh, wv)) if np.isfinite(wh) and np.isfinite(wv) else 1.0
    s = float(np.median(sig))
    return EdgeStats(int(ok.sum()), s * ERF_10_90, s, aniso, MTF50_K / s)


def saturated_fraction(gray: np.ndarray, corners: np.ndarray, level: int = 250) -> float:
    if len(corners) < 3:
        return 0.0
    hull = cv2.convexHull(corners.astype(np.float32))
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(mask, hull.astype(np.int32), 1)
    area = int(mask.sum())
    if area == 0:
        return 0.0
    return float(((gray >= level) & (mask > 0)).sum()) / area


def gate_frame(gray: np.ndarray, board: Board, ids: np.ndarray, corners: np.ndarray, limits: dict) -> FrameGate:
    reasons = []
    if len(ids) < limits["frame_min_corners"]:
        reasons.append("TOO_FEW_CORNERS")
    sat = saturated_fraction(gray, corners)
    if sat > limits["frame_max_saturated"]:
        reasons.append("GLARE")
    edge = edge_sharpness(gray, board, ids, corners) if len(ids) >= 8 else None
    if edge is not None and edge.anisotropy > limits["frame_max_blur_anisotropy"]:
        reasons.append("MOTION_BLUR")
    return FrameGate(not reasons, reasons, int(len(ids)), sat, edge)


@dataclass
class FlatFieldResult:
    relative_illumination: float     # darkest corner / centre
    blemishes: list                  # [(x, y, area_px, depth)]
    hot_pixels: int
    hot_pixel_list: list
    mean_dn: float


def analyse_flat_field(flat: np.ndarray, limits: dict) -> FlatFieldResult:
    f = flat.astype(np.float32)
    H, W = f.shape
    # 1. pixel defects: compare each pixel with its 3x3 neighbourhood median
    med3 = cv2.medianBlur(flat, 3).astype(np.float32)
    hot = np.argwhere((f - med3) > limits["hot_pixel_dn"])
    # 2. low-frequency shading, robust to small dark blobs
    small = cv2.resize(flat, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    shade = cv2.resize(cv2.GaussianBlur(cv2.medianBlur(small, 15).astype(np.float32), (0, 0), 6), (W, H),
                       interpolation=cv2.INTER_LINEAR)
    shade = np.maximum(shade, 1.0)
    ratio = cv2.GaussianBlur(cv2.medianBlur(flat, 3).astype(np.float32), (0, 0), 1.2) / shade
    # 3. blemishes: connected dark regions deeper than the threshold
    mask = (ratio < 1.0 - limits["blemish_depth"]).astype(np.uint8)
    mask[:8, :] = 0
    mask[-8:, :] = 0
    mask[:, :8] = 0
    mask[:, -8:] = 0
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    blem = []
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area >= limits["blemish_min_area_px"]:
            depth = float(1.0 - ratio[lab == k].min())
            blem.append((float(cents[k][0]), float(cents[k][1]), area, depth))
    # 4. relative illumination
    p = 48
    c = shade[H // 2 - p:H // 2 + p, W // 2 - p:W // 2 + p].mean()
    corners = [shade[:2 * p, :2 * p], shade[:2 * p, -2 * p:], shade[-2 * p:, :2 * p], shade[-2 * p:, -2 * p:]]
    ri = float(min(q.mean() for q in corners) / c)   # worst corner: a shifted filter darkens one side only
    return FlatFieldResult(ri, blem, int(len(hot)), [(int(x), int(y)) for y, x in hot[:200]], float(f.mean()))
