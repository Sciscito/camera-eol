"""Magnetometer calibration on the robot cell: hard and soft iron, mounting rotation, the flange trap, coverage."""
import helpers  # noqa: F401  (puts the package on the path)
from cameraeol import magcal

R = magcal.run_demo()


def test_good_module_is_calibrated_and_passes():
    m = R["module"]
    assert m["hard_iron_error_ut"] < 0.2, m
    assert m["mount_error_deg"] < 0.2, m
    assert abs(m["anisotropy"] - m["anisotropy_true"]) < 0.01, m
    assert R["heading_p95_deg"]["calibrated"] < 0.5, R["heading_p95_deg"]
    assert R["verdicts"]["calibrated"] == "PASS", [c for c in R["checks"] if not c["ok"]]


def test_flange_field_is_measured_at_commissioning():
    err = [abs(a - b) for a, b in zip(R["flange"]["true_ut"], R["flange"]["estimated_ut"])]
    assert max(err) < 0.2, R["flange"]


def test_calibrating_on_the_robot_without_flange_compensation_is_caught():
    # the robot's field is baked into the module's hard iron: wrong heading once the module leaves the cell
    assert R["heading_p95_deg"]["on_robot_no_flange_comp"] > 5.0
    assert R["verdicts"]["no_flange_comp"] == "FAIL"


def test_camera_views_alone_do_not_cover_the_sphere():
    # tiny residual, wrong calibration: the station must refuse to write it
    assert R["coverage"]["views_only"] < magcal.LIMITS["coverage_min"] < R["coverage"]["with_wrist_turns"]
    assert R["verdicts"]["views_only"] == "RETEST"


def test_magnetised_screw_is_rejected_for_the_right_reason():
    bad = {c["code"] for c in R["checks_bad"] if not c["ok"]}
    assert R["verdicts"]["magnetised_screw"] == "FAIL" and bad == {"MAG_HARD_IRON"}, bad


def test_calibrated_field_has_the_local_magnitude_in_every_orientation():
    c = R["norms_ut"]["corrected"]
    assert max(abs(v - R["site"]["magnitude_ut"]) for v in c) < 1.0, (min(c), max(c))
