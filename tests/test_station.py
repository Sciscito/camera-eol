"""The whole station on simulated modules whose truth is known."""
import hashlib
import json

import numpy as np

from helpers import PRODUCT, unit, unit_dir

from cameraeol.artifacts import read_opencv_yaml


def test_good_module_passes_and_parameters_match_truth():
    rec, truth = unit()
    assert rec["verdict"] == "PASS", rec["failures"]
    cal = rec["calibration"]
    for p in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"):
        err = cal["intrinsics"][p] - truth["intrinsics"][p]
        assert abs(err) <= 4 * cal["sigma"][p] + 1e-9, (p, err, cal["sigma"][p])
    assert abs(cal["intrinsics"]["fx"] - truth["intrinsics"]["fx"]) < 1.0


def test_holdout_views_never_given_to_solver():
    rec, _ = unit()
    cal = rec["calibration"]
    accepted = [v for v in rec["views"] if v["accepted"]]
    assert cal["n_views"] == sum(1 for v in accepted if not v["holdout"])
    assert any(v["holdout"] for v in accepted)
    assert np.isfinite(cal["holdout_rms_px"]) and cal["holdout_rms_px"] < PRODUCT.limits["holdout_rms_max_px"]


def test_decentred_lens_caught():
    rec, _ = unit("lens_decenter")
    assert rec["verdict"] == "FAIL" and "PP_OFFSET" in rec["failures"]


def test_sensor_dust_caught():
    rec, _ = unit("sensor_dust")
    assert rec["verdict"] == "FAIL" and "BLEMISH" in rec["failures"]


def test_files_are_loadable_and_match_the_verdict():
    rec, _ = unit()
    d = unit_dir(rec)
    K, dist, size = read_opencv_yaml(d / "camera_opencv.yaml")
    i = rec["calibration"]["intrinsics"]
    assert size == (PRODUCT.nominal.width, PRODUCT.nominal.height)
    assert np.allclose([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], [i["fx"], i["fy"], i["cx"], i["cy"]], atol=1e-6)
    assert np.allclose(dist.ravel()[:4], [i["k1"], i["k2"], i["p1"], i["p2"]], atol=1e-9)
    blob = (d / "calibration.json").read_bytes()
    assert json.loads(blob)["serial"] == rec["serial"]


def test_corrupted_write_to_module_is_not_accepted():
    """The module's memory returns something else than what was written: the unit must not leave as PASS."""
    from helpers import TMP
    from cameraeol.sim import BenchFaults, make_devices, nominal_module
    from cameraeol.station import Station
    m = nominal_module("TEST-CORRUPT", PRODUCT.nominal, np.random.default_rng(11))
    cam, pos, light, clock, _ = make_devices(m, PRODUCT.board, BenchFaults(0.0, 0.0))
    original = cam.read_calibration

    def flipped():
        b = bytearray(original())
        b[len(b) // 2] ^= 0x01
        return bytes(b)
    cam.read_calibration = flipped
    rec = Station(PRODUCT, cam, pos, light, clock, TMP / "corrupt", software="test").run_unit()
    assert rec["verdict"] == "RETEST"
    assert "calibration" not in rec["files"]
    assert original() == b""          # nothing valid-looking left in the module


def test_certificate_hashes_match_the_images():
    rec, _ = unit()
    d = unit_dir(rec)
    cert = json.loads((d / "certificate.json").read_text(encoding="utf-8"))
    assert cert["verdict"] == rec["verdict"] and cert["limits_sha256"] == PRODUCT.sha256
    assert "corners.npz" in cert["files_sha256"]
    for name, h in cert["files_sha256"].items():
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == h
    assert hashlib.sha256((d / "certificate.json").read_bytes()).hexdigest() == rec["certificate_sha256"]


def test_rejected_module_leaves_without_calibration():
    from helpers import TMP
    from cameraeol.sim import BenchFaults, apply_defect, make_devices, nominal_module
    from cameraeol.station import Station
    m = nominal_module("TEST-ERASE", PRODUCT.nominal, np.random.default_rng(12))
    apply_defect(m, "lens_decenter", 1.0, np.random.default_rng(13))
    cam, pos, light, clock, _ = make_devices(m, PRODUCT.board, BenchFaults(0.0, 0.0))
    cam.write_calibration(b'{"old": "calibration from an earlier pass"}')
    rec = Station(PRODUCT, cam, pos, light, clock, TMP / "erase", software="test").run_unit()
    assert rec["verdict"] == "FAIL" and cam.read_calibration() == b""


def test_rough_bench_never_rejects_a_good_module():
    """Robot often still moving (35 %), light often glaring (25 %), five to seven times the lot rates.
    Frames are refused and retaken. When a pose runs out of attempts the measurement is declared
    unreliable (RETEST): a good module may be sent back, it is never rejected, and when it passes its
    calibration is right."""
    passed = 0
    for seed in (11, 12):
        rec, truth = unit(seed=seed, bench="rough")
        refused = [a for v in rec["views"] for a in v["attempts"] if not a["ok"]]
        assert len(refused) >= 3
        assert {r for a in refused for r in a["reasons"]} & {"MOTION_BLUR", "GLARE", "BLUR_OUTLIER"}
        for v in rec["views"]:          # the frame the solver got is the last one, and it passed every check
            if v["accepted"]:
                assert v["attempts"][-1]["ok"] and not v["attempts"][-1]["reasons"], (seed, v["label"], v["attempts"])
        assert rec["verdict"] in ("PASS", "RETEST"), (seed, rec["verdict"], rec["failures"])
        if rec["verdict"] == "PASS":
            passed += 1
            assert abs(rec["calibration"]["intrinsics"]["fx"] - truth["intrinsics"]["fx"]) < 1.0
    assert passed >= 1


def test_kalibr_file_has_the_right_order():
    rec, _ = unit()
    text = (unit_dir(rec) / "camchain_kalibr.yaml").read_text(encoding="utf-8")
    i = rec["calibration"]["intrinsics"]
    line = next(ln for ln in text.splitlines() if "intrinsics:" in ln)
    vals = [float(x) for x in line.split("[")[1].rstrip("]").split(",")]
    assert np.allclose(vals, [i["fx"], i["fy"], i["cx"], i["cy"]], atol=1e-5)    # Kalibr: fu, fv, pu, pv
    line = next(ln for ln in text.splitlines() if "distortion_coeffs:" in ln)
    vals = [float(x) for x in line.split("[")[1].rstrip("]").split(",")]
    assert np.allclose(vals, [i["k1"], i["k2"], i["p1"], i["p2"]], atol=1e-7)    # radtan: k1, k2, r1, r2


def test_every_defect_type_is_caught_for_its_own_reason():
    from cameraeol.sim import DEFECTS
    for kind in ("tilted_lens", "focal_spacer", "wrong_lens", "defocus", "hot_pixels", "vignetting"):
        rec, _ = unit(kind)
        assert rec["verdict"] == "FAIL", (kind, rec["verdict"], rec["failures"])
        assert set(rec["failures"]) & set(DEFECTS[kind]["expect"]), (kind, rec["failures"])