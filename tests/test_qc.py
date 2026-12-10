"""The judgement alone, on hand-made measurements: no images, so every rule is tested in isolation."""
from dataclasses import replace

from helpers import PRODUCT

from cameraeol.calibrate import CalibrationResult
from cameraeol.imageqc import FlatFieldResult
from cameraeol.qc import FAIL, PASS, RETEST, evaluate, failure_codes

L = PRODUCT.limits
NOM = PRODUCT.nominal
SIGMA = {"fx": 0.2, "fy": 0.2, "cx": 0.15, "cy": 0.15, "k1": 0.0005, "k2": 0.0008, "p1": 0.00005, "p2": 0.00005}
CLEAN_FLAT = FlatFieldResult(0.60, [], 3, [], 140.0)


def cal(**kw) -> CalibrationResult:
    intr = replace(NOM, **{k: v for k, v in kw.items() if k in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2")})
    base = dict(intrinsics=intr, sigma=dict(SIGMA), rms_px=0.08, holdout_rms_px=0.07, coverage=1.0,
                coverage_grid=[], n_views=17, n_corners=900)
    base.update({k: v for k, v in kw.items() if k in base})
    return CalibrationResult(**base)


def judge(c, flat=CLEAN_FLAT, edge=1.9, views=17):
    v, checks = evaluate(c, NOM, edge, flat, L, views)
    return v, {x.code for x in checks if not x.ok}, {x.code: x for x in checks}


def test_good_module_passes():
    v, bad, _ = judge(cal())
    assert v == PASS and not bad


def test_decentred_lens_rejected():
    for shift in ({"cx": NOM.cx + 15.0}, {"cy": NOM.cy - 15.0}, {"cx": NOM.cx + 9.0, "cy": NOM.cy + 9.0}):
        v, bad, _ = judge(cal(**shift))
        assert v == FAIL and bad == {"PP_OFFSET"}, shift


def test_focal_out_of_tolerance_rejected():
    v, bad, _ = judge(cal(fx=NOM.fx * 1.03, fy=NOM.fy * 1.03))
    assert v == FAIL and "FOCAL" in bad


def test_wrong_distortion_rejected():
    v, bad, _ = judge(cal(k1=L["k1_min"] - 0.01))
    assert v == FAIL and bad == {"K1"}
    v, bad, _ = judge(cal(k2=L["k2_max"] + 0.01))
    assert v == FAIL and bad == {"K2"}


def test_tangential_tolerance_does_not_depend_on_tilt_direction():
    m = 0.8 * L["tangential_max"]
    v, bad, _ = judge(cal(p1=m, p2=m))          # 45 degrees: magnitude 1.13 x the limit
    assert v == FAIL and bad == {"TANGENTIAL"}
    v, _, _ = judge(cal(p1=m, p2=0.0))
    assert v == PASS


def test_square_pixels_expected():
    v, bad, _ = judge(cal(fy=NOM.fx * (1 + 2 * L["aspect_tol"])))
    assert v == FAIL and "ASPECT" in bad


def test_untrustworthy_measurement_is_retest_not_pass():
    v, bad, _ = judge(cal(holdout_rms_px=0.6))
    assert v == RETEST and bad == {"HOLDOUT"}


def test_large_uncertainty_is_retest():
    s = dict(SIGMA, fy=L["focal_sigma_max_px"] * 2)
    v, bad, _ = judge(cal(sigma=s))
    assert v == RETEST and bad == {"SIGMA_F"}


def test_untrustworthy_measurement_cannot_reject_on_geometry():
    """A module must not be scrapped on a parameter the station could not measure reliably."""
    c = cal(cx=NOM.cx + 15.0, coverage=0.4)
    v, checks = evaluate(c, NOM, 1.9, CLEAN_FLAT, L, 17)
    assert v == RETEST and failure_codes(checks) == []


def test_flat_field_defect_rejects_even_without_valid_calibration():
    dusty = FlatFieldResult(0.60, [(300, 200, 40, 0.2)], 3, [], 140.0)
    v, bad, _ = judge(cal(coverage=0.4), flat=dusty)
    assert v == FAIL and "BLEMISH" in bad


def test_shading_and_hot_pixels_rejected():
    v, bad, _ = judge(cal(), flat=FlatFieldResult(L["relative_illumination_min"] - 0.05, [], 3, [], 140.0))
    assert v == FAIL and bad == {"SHADING"}
    v, bad, _ = judge(cal(), flat=FlatFieldResult(0.6, [], L["hot_pixels_max"] + 1, [], 140.0))
    assert v == FAIL and bad == {"HOT_PIXELS"}


def test_dark_flat_field_is_a_bench_problem_not_a_module_defect():
    """Light panel off: the flat field is meaningless, the module must not be rejected for blemishes."""
    dark = FlatFieldResult(0.10, [(300, 200, 40, 0.5)] * 5, 300, [], 12.0)
    v, bad, _ = judge(cal(), flat=dark)
    assert v == RETEST and bad == {"FLAT_LEVEL"}


def test_unmeasurable_sharpness_is_retest_not_reject():
    v, bad, _ = judge(cal(), edge=float("nan"))
    assert v == RETEST and bad == {"SHARP_MEAS"}


def test_blurry_module_rejected():
    v, bad, _ = judge(cal(), edge=3.5)
    assert v == FAIL and bad == {"SHARPNESS"}


def test_near_limit_is_flagged_marginal():
    _, _, checks = judge(cal(cx=NOM.cx + L["principal_point_tol_px"] - 0.1))
    assert checks["PP_OFFSET"].ok and checks["PP_OFFSET"].marginal
    _, _, checks = judge(cal(cx=NOM.cx + 2.0))
    assert not checks["PP_OFFSET"].marginal


def test_too_few_views_is_retest():
    v, bad, _ = judge(cal(), views=L["min_views"] - 1)
    assert v == RETEST and "VIEWS" in bad
