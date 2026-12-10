"""Acceptance criteria. Every check is a record: what was measured, against which limit, with what margin.

Three outcomes, kept separate on purpose:
  PASS    every product criterion met by a valid measurement
  FAIL    the measurement is valid and the module is out of specification: reject the part
  RETEST  the measurement itself cannot be trusted (coverage, uncertainty, prediction error, light
          level): the module is neither accepted nor rejected, it goes back through the station

Two families of product checks:
  - geometric (focal, centre, distortion): only meaningful if the calibration is valid
  - image (sharpness, shading, blemishes, hot pixels): measured without the calibration; a dusty
    sensor is rejected even when the target views could not be calibrated, provided the measurement
    itself (light level, sharpness measurable) is valid

"marginal" flags a value inside the limit but closer to it than guard_band_sigma times its own
uncertainty. It is an early-warning flag for drift, not a guard band that changes the verdict.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .calibrate import CalibrationResult
from .camera import Intrinsics
from .imageqc import FlatFieldResult

PASS, FAIL, RETEST = "PASS", "FAIL", "RETEST"
IMAGE_CHECKS = {"SHARPNESS", "SHADING", "BLEMISH", "HOT_PIXELS"}


@dataclass
class Check:
    code: str          # stable identifier, used in reports and statistics
    label: str         # French label for the operator screen
    group: str         # "validity" or "product"
    value: float
    limit: str         # human-readable limit
    ok: bool
    unit: str = ""
    sigma: float | None = None
    marginal: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        if isinstance(d["value"], float) and not math.isfinite(d["value"]):
            d["value"] = None          # JSON has no NaN
        return d


def _range_check(code, label, value, lo, hi, unit="", sigma=None, guard=2.0, fmt="{:.3f}"):
    ok = lo <= value <= hi
    marginal = sigma is not None and ok and (value - lo < guard * sigma or hi - value < guard * sigma)
    return Check(code, label, "product", float(value), f"[{fmt.format(lo)} ; {fmt.format(hi)}]", bool(ok), unit,
                 sigma, bool(marginal))


def _max_check(code, label, value, hi, group="product", unit="", sigma=None, guard=2.0, fmt="{:.3f}"):
    ok = value <= hi                       # False for NaN: an unmeasured value never passes
    marginal = sigma is not None and ok and hi - value < guard * sigma
    return Check(code, label, group, float(value), f"<= {fmt.format(hi)}", bool(ok), unit, sigma, bool(marginal))


def image_checks(edge_width_px: float, flat: FlatFieldResult, limits: dict) -> list[Check]:
    """Checks that do not depend on the calibration: their own validity first, then the product."""
    L = limits
    lo, hi = L.get("flat_level_min_dn", 60), L.get("flat_level_max_dn", 200)
    checks = [
        Check("FLAT_LEVEL", "Niveau du champ plat", "validity", flat.mean_dn, f"[{lo} ; {hi}] DN",
              bool(lo <= flat.mean_dn <= hi), "DN"),
        Check("SHARP_MEAS", "Netteté mesurable", "validity", edge_width_px, "mesurée sur la mire",
              bool(math.isfinite(edge_width_px)), "px"),
    ]
    if math.isfinite(edge_width_px):
        checks.append(_max_check("SHARPNESS", "Largeur de bord 10-90 %", edge_width_px, L["edge_width_max_px"],
                                 unit="px", fmt="{:.2f}"))
    if lo <= flat.mean_dn <= hi:
        checks += [
            Check("SHADING", "Éclairement relatif du coin le plus sombre", "product", flat.relative_illumination,
                  f">= {L['relative_illumination_min']:.2f}", flat.relative_illumination >= L["relative_illumination_min"]),
            Check("BLEMISH", "Taches (poussière, défaut capteur)", "product", len(flat.blemishes),
                  f"<= {L['blemish_max']}", len(flat.blemishes) <= L["blemish_max"]),
            Check("HOT_PIXELS", "Pixels chauds", "product", flat.hot_pixels, f"<= {L['hot_pixels_max']}",
                  flat.hot_pixels <= L["hot_pixels_max"]),
        ]
    return checks


def verdict_of(checks: list[Check]) -> str:
    validity = [c for c in checks if c.group == "validity"]
    geometric_valid = all(c.ok for c in validity if c.code not in ("FLAT_LEVEL", "SHARP_MEAS"))
    image_fail = any(not c.ok for c in checks if c.code in IMAGE_CHECKS)
    geometric_fail = any(not c.ok for c in checks if c.group == "product" and c.code not in IMAGE_CHECKS)
    if image_fail or (geometric_valid and geometric_fail):
        return FAIL
    if not all(c.ok for c in validity):
        return RETEST
    return PASS


def evaluate(cal: CalibrationResult, nominal: Intrinsics, edge_width_px: float, flat: FlatFieldResult,
             limits: dict, n_views: int) -> tuple[str, list[Check]]:
    L = limits
    g = L.get("guard_band_sigma", 2.0)
    m = cal.intrinsics
    s = cal.sigma
    checks: list[Check] = []

    # ---- validity of the geometric measurement
    checks += [
        Check("VIEWS", "Vues utilisées par le solveur", "validity", n_views, f">= {L['min_views']}",
              n_views >= L["min_views"]),
        Check("COVERAGE", "Couverture de l'image", "validity", cal.coverage, f">= {L['coverage_min']:.2f}",
              cal.coverage >= L["coverage_min"]),
        _max_check("SIGMA_F", "Incertitude focale (fx, fy)", max(s.get("fx", np.inf), s.get("fy", np.inf)),
                   L["focal_sigma_max_px"], "validity", "px"),
        _max_check("SIGMA_PP", "Incertitude centre optique", max(s.get("cx", np.inf), s.get("cy", np.inf)),
                   L["principal_point_sigma_max_px"], "validity", "px"),
        _max_check("REPROJ", "Erreur de reprojection", cal.rms_px, L["reproj_rms_max_px"], "validity", "px"),
        _max_check("HOLDOUT", "Erreur sur vues de validation", cal.holdout_rms_px, L["holdout_rms_max_px"],
                   "validity", "px"),
    ]

    # ---- the product, geometry
    f_rel = m.fx / nominal.fx - 1.0
    dx, dy = m.cx - nominal.cx, m.cy - nominal.cy
    pp = float(np.hypot(dx, dy))
    # uncertainty of the radial offset (first-order propagation), not of each axis added in quadrature
    pp_sigma = float(np.hypot(dx * s.get("cx", 0), dy * s.get("cy", 0)) / pp) if pp > 1e-9 else float(s.get("cx", 0))
    pt = float(np.hypot(m.p1, m.p2))       # tangential magnitude, same tolerance whatever the tilt direction
    pt_sigma = float(np.hypot(m.p1 * s.get("p1", 0), m.p2 * s.get("p2", 0)) / pt) if pt > 1e-12 else float(s.get("p1", 0))
    checks += [
        _range_check("FOCAL", "Focale (écart relatif)", f_rel, -L["focal_rel_tol"], L["focal_rel_tol"],
                     "", s.get("fx", 0) / nominal.fx, g, "{:+.4f}"),
        _max_check("ASPECT", "Rapport fy/fx", abs(m.fy / m.fx - 1.0), L["aspect_tol"], unit="", fmt="{:.4f}"),
        _max_check("PP_OFFSET", "Décentrage du centre optique", pp, L["principal_point_tol_px"], unit="px",
                   sigma=pp_sigma, guard=g, fmt="{:.1f}"),
        _range_check("K1", "Distorsion radiale k1", m.k1, L["k1_min"], L["k1_max"], "", s.get("k1"), g),
        _range_check("K2", "Distorsion radiale k2", m.k2, L["k2_min"], L["k2_max"], "", s.get("k2"), g),
        _max_check("TANGENTIAL", "Distorsion tangentielle |p|", pt, L["tangential_max"], sigma=pt_sigma, guard=g,
                   fmt="{:.4f}"),
    ]
    checks += image_checks(edge_width_px, flat, L)
    return verdict_of(checks), checks


def failure_codes(checks: list[Check]) -> list[str]:
    """Product criteria the module failed, counting geometric ones only if the geometry was measured validly."""
    geometric_valid = all(c.ok for c in checks if c.group == "validity" and c.code not in ("FLAT_LEVEL", "SHARP_MEAS"))
    return [c.code for c in checks if not c.ok and c.group == "product"
            and (c.code in IMAGE_CHECKS or geometric_valid)]
