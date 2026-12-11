"""Sharpness to ISO 12233 and focus adjustment: the measurement against a known blur, then four modules."""
import helpers  # noqa: F401  (puts the package on the path)
from cameraeol import focus, focusdemo

R = focusdemo.run_demo()
M = R["modules"]


def test_esfr_matches_a_known_blur():
    # slanted edges blurred by a known Gaussian, integrated over the pixel: the exact MTF is known
    assert R["esfr"]["max_error_pct"] < 5.0, R["esfr"]["cases"]


def test_good_module_needs_nothing():
    assert M["bon"]["verdict"] == "PASS", M["bon"]["advice"]
    assert abs(M["bon"]["offset_um"]["measured"] - M["bon"]["offset_um"]["true"]) < 2.0


def test_defocused_module_gets_the_right_turn_and_passes_after():
    m = M["defocalise"]
    assert m["verdict"] == "ADJUST"
    assert abs(m["offset_um"]["measured"] - m["offset_um"]["true"]) < 1.5, m["offset_um"]
    true_turn = m["offset_um"]["true"] / 1000 / focus.LENS["thread_pitch_mm"] * 360
    assert abs(m["turn_deg"] - true_turn) < 1.5 and m["advice"].startswith("Visser")
    assert m["after"]["verdict"] == "PASS"


def test_tilted_sensor_is_rejected_not_adjusted():
    m = M["bascule"]
    assert m["verdict"] == "FAIL" and m["failures"] == ["IMAGE_PLANE_TILT"]
    assert abs(m["tilt_deg"]["measured"][0] - m["tilt_deg"]["true"][0]) < 0.1, m["tilt_deg"]


def test_soft_lens_is_rejected_not_adjusted():
    m = M["mou"]
    assert m["verdict"] == "FAIL" and m["failures"] == ["SOFT_LENS"]
