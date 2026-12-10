"""Error budget: what limits the accuracy of a real station, and by how much.

    python -m cameraeol budget            # about a minute, writes runs/budget.json

Every source is applied alone on top of a clean baseline (engineered 21-view plan, corner noise 0.08 px,
flat target, exact print), on synthetic corners projected through the true model, then calibrated by the
station's own solver. Monte Carlo over modules and noise draws.

The figure of merit is what the navigation filter sees: the direction of the ray behind each pixel.
For a grid of pixels, the angle between the ray of the estimated model and the true one, after removing
the best common rotation (a uniform rotation is absorbed by the camera-IMU calibration done afterwards
with the same intrinsics). Reported as the 95th percentile over the image, in arcminutes, and as the
lateral offset it makes at 100 m.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .board import Board
from .calibrate import View, calibrate
from .camera import Intrinsics
from .camimu import kabsch
from .poses import calibration_plan

BASE = {"noise_px": 0.08, "sag_mm": 0.0, "scale_aniso": 0.0, "plan": "engineered", "views": None}

SOURCES = [
    ("Bruit de détection des coins", "noise_px", [0.04, 0.08, 0.15, 0.3], "px", "image nette et bien exposée : 0,05 à 0,1 px ; flou ou bruit : plus"),
    ("Planéité de la mire (flèche au centre)", "sag_mm", [0.05, 0.3, 1.0], "mm", "verre ou panneau usiné : quelques centièmes ; papier collé : jusqu'au millimètre"),
    ("Échelle d'impression x / y différente", "scale_aniso", [0.0005, 0.002], "", "imprimante grand format : entraînement papier et tête n'ont pas la même échelle"),
    ("Nombre de vues de calibration", "views", [8, 12, 17], "vues", "plan de la station : 17 vues de calibration + 4 réservées"),
    ("Plan de prises", "plan", ["frontal"], "", "habitude à la main : mire de face, au centre, toujours à la même distance"),
]


def _grid(intr: Intrinsics, nx: int = 17, ny: int = 11) -> np.ndarray:
    xs, ys = np.linspace(8, intr.width - 8, nx), np.linspace(8, intr.height - 8, ny)
    return np.array([[x, y] for y in ys for x in xs], np.float64)


def _rays(intr: Intrinsics, px: np.ndarray) -> np.ndarray:
    n = cv2.undistortPoints(px.reshape(-1, 1, 2), intr.K(), intr.dist()).reshape(-1, 2)
    v = np.column_stack([n, np.ones(len(n))])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def ray_error_arcmin(est: Intrinsics, truth: Intrinsics) -> tuple[float, float]:
    """(95th percentile with common rotation removed, raw 95th percentile), arcminutes over a pixel grid."""
    px = _grid(truth)
    a, b = _rays(est, px), _rays(truth, px)
    raw = np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1))) * 60
    R = kabsch(a, b)
    a2 = (R @ a.T).T
    rot = np.degrees(np.arccos(np.clip((a2 * b).sum(1), -1, 1))) * 60
    return float(np.percentile(rot, 95)), float(np.percentile(raw, 95))


def _target_points(board: Board, sag_mm: float, scale_aniso: float) -> np.ndarray:
    P = board.corners_3d.copy()
    c = P[:, :2].mean(0)
    if scale_aniso:
        P[:, 0] = c[0] + (P[:, 0] - c[0]) * (1 + scale_aniso / 2)
        P[:, 1] = c[1] + (P[:, 1] - c[1]) * (1 - scale_aniso / 2)
    if sag_mm:
        r2 = ((P[:, :2] - c) ** 2).sum(1)
        P[:, 2] = -sag_mm / 1000 * (1 - r2 / r2.max())       # bowed toward the camera
    return P


def trial(product, cfg: dict, seed: int) -> dict:
    from .sim import nominal_module
    rng = np.random.default_rng(seed)
    truth = nominal_module(f"B-{seed}", product.nominal, rng).intr()
    board = Board(product.board)
    plan = calibration_plan(product.nominal, product.board, cfg["plan"])
    if cfg["views"]:
        cal = [p for p in plan if not p.holdout][:cfg["views"]]
        plan = cal + [p for p in plan if p.holdout]
    P = _target_points(board, cfg["sag_mm"], cfg["scale_aniso"])
    views = []
    for p in plan:
        jr = cv2.Rodrigues(rng.normal(0, np.radians(0.3), 3))[0]
        R, t = jr @ p.R(), p.t() + rng.normal(0, 0.002, 3)
        cam = (R @ P.T).T + t
        px = truth.project(cam)
        ok = (px[:, 0] > 2) & (px[:, 0] < truth.width - 2) & (px[:, 1] > 2) & (px[:, 1] < truth.height - 2) & (cam[:, 2] > 0)
        ids = np.nonzero(ok)[0]
        if len(ids) < 12:
            continue
        views.append(View(p.index, p.label, p.holdout, ids, px[ids] + rng.normal(0, cfg["noise_px"], (len(ids), 2))))
    cal = calibrate(views, board, truth.size, product.nominal, fix_k3=product.fix_k3)
    e_rot, e_raw = ray_error_arcmin(cal.intrinsics, truth)
    return {"fx_err_px": cal.intrinsics.fx - truth.fx, "cx_err_px": cal.intrinsics.cx - truth.cx,
            "ray_arcmin": e_rot, "ray_raw_arcmin": e_raw, "rms_px": cal.rms_px, "sigma_fx": cal.sigma.get("fx", np.nan)}


def run(product, trials: int = 12, out: Path | None = None) -> dict:
    def summarise(cfg):
        rs = [trial(product, cfg, 100 + k) for k in range(trials)]
        ray = np.array([r["ray_arcmin"] for r in rs])
        fx = np.array([r["fx_err_px"] for r in rs])
        return {"ray_arcmin": round(float(np.median(ray)), 3), "ray_arcmin_p90": round(float(np.percentile(ray, 90)), 3),
                "fx_err_rms_px": round(float(np.sqrt((fx ** 2).mean())), 3),
                "ray_raw_arcmin": round(float(np.median([r["ray_raw_arcmin"] for r in rs])), 3),
                "rms_px": round(float(np.median([r["rms_px"] for r in rs])), 3),
                "lateral_cm_100m": round(float(np.median(ray)) / 60 * np.pi / 180 * 100 * 100, 2)}
    res = {"baseline": BASE | summarise(BASE), "sources": [], "trials": trials}
    for name, key, values, unit, note in SOURCES:
        rows = [{"value": v} | summarise(BASE | {key: v}) for v in values]
        res["sources"].append({"name": name, "key": key, "unit": unit, "note": note, "rows": rows})
    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out)
    return res
