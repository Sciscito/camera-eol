"""Real-camera path (screen target, webcam, photos), run on synthetic images whose camera is known."""
import json

import cv2
import numpy as np

from helpers import TMP

import cameraeol.realcam as rc
from cameraeol.camera import Intrinsics
from cameraeol.poses import _pose
from cameraeol.render import Exposure, Optics, RayCache, TexturePyramid, expose, render_target

SQ = 36.0
TRUTH = Intrinsics(1920, 1080, 1480.0, 1478.0, 955.0, 548.0, -0.12, 0.09, 0.0004, -0.0003, 0.0)
_board = rc.screen_board(SQ)
_tex, _ppm = _board.texture(px_per_mm=8.0)
_pyr = TexturePyramid(_tex, _ppm, _board.spec.margin_m)
_rays = RayCache(TRUTH)
W, H = TRUTH.size


def _shot(k, aim, dist, tilt, rng):
    p = _pose(k, TRUTH, _board.spec, (aim[0] * W, aim[1] * H), dist, tilt, f"p{k}")
    return p, expose(render_target(_rays, p.R(), p.t(), _pyr), TRUTH, Optics(0.7, 0.3), Exposure(), None, rng)


def _calibrated_folder():
    rng = np.random.default_rng(3)
    caps = TMP / "realcam" / "captures"
    caps.mkdir(parents=True, exist_ok=True)
    aims = [(0.3, 0.3), (0.5, 0.3), (0.7, 0.3), (0.3, 0.5), (0.5, 0.5), (0.7, 0.5), (0.3, 0.7), (0.5, 0.7),
            (0.7, 0.7), (0.4, 0.4), (0.6, 0.6), (0.4, 0.6), (0.6, 0.4), (0.5, 0.45), (0.45, 0.55), (0.55, 0.5)]
    for k, aim in enumerate(aims):
        tilt = (rng.uniform(-28, 28), rng.uniform(-30, 30), rng.uniform(-6, 6))
        _, img = _shot(k, aim, rng.uniform(0.75, 1.0), tilt, rng)
        cv2.imwrite(str(caps / f"cap_{k:02d}.png"), img)
    return rc.calibrate_folder(caps, SQ, TMP / "realcam" / "calib", "test <synthétique>"), rng


def test_photo_folder_recovers_the_camera_and_measures_lengths():
    out, rng = _calibrated_folder()
    c = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    i = c["intrinsics"]
    assert abs(i["fx"] - TRUTH.fx) < 1.0 and abs(i["cx"] - TRUTH.cx) < 2.0 and abs(i["k1"] - TRUTH.k1) < 0.01
    assert all(x["ok"] for x in c["checks"]), c["checks"]
    assert np.isfinite(c["holdout_rms_px"])
    html = (out / "rapport.html").read_text(encoding="utf-8")
    assert "test &lt;synthétique&gt;" in html and "<synthétique>" not in html      # names are escaped
    fs = cv2.FileStorage(str(out / "camera_opencv.yaml"), cv2.FILE_STORAGE_READ)
    assert np.allclose(fs.getNode("camera_matrix").mat()[0, 0], i["fx"], atol=1e-6)
    fs.release()
    # a known segment on the target plane, clicked exactly
    p, img = _shot(99, (0.62, 0.42), 0.8, (15, -20, 4), rng)
    cv2.imwrite(str(TMP / "realcam" / "objet.png"), img)
    A, B = _board.corners_3d[0], _board.corners_3d[_board.corner_id(6, 12)]
    clicks = TRUTH.project((p.R() @ np.array([A, B]).T).T + p.t())
    true_len = float(np.linalg.norm(B - A) * 1000)
    r = rc.measure_object(out, TMP / "realcam" / "objet.png", 2, round(true_len, 1), "segment", clicks=clicks.tolist())
    assert abs(r["measured_mm"][0] - true_len) < 0.5, (r["measured_mm"], true_len)
    assert abs(r["naive_mm"][0] - true_len) > abs(r["measured_mm"][0] - true_len)


def test_validity_refuses_a_calibration_without_validation():
    class Cal:
        intrinsics = TRUTH
        coverage, rms_px, holdout_rms_px = 0.8, 0.2, float("nan")
        sigma = {"fx": 0.5, "cx": 0.5, "cy": 0.5}
    rows = {r["label"]: r["ok"] for r in rc._validity(Cal())}
    assert rows["Erreur sur photos de validation (px)"] is False


def test_webcam_loop_keeps_still_views_with_a_fake_camera():
    """The live loop: half-resolution detection, steadiness, auto-capture. Ten poses held still, twelve frames each."""
    rng = np.random.default_rng(5)
    aims = [(0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7), (0.5, 0.5), (0.5, 0.3), (0.5, 0.7), (0.3, 0.5),
            (0.7, 0.5), (0.4, 0.4)]
    frames = []
    for k, aim in enumerate(aims):
        _, img = _shot(k, aim, 0.85, (rng.uniform(-25, 25), rng.uniform(-25, 25), 0), rng)
        frames += [cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)] * 12

    class FakeCap:
        def __init__(self, *a): self.i = 0
        def set(self, *a): return True
        def isOpened(self): return True
        def release(self): pass
        def read(self):
            f = frames[min(self.i, len(frames) - 1)]
            self.i += 1
            return True, f

    calls = {"n": 0}

    def wait(ms):
        calls["n"] += 1
        return ord("q") if calls["n"] > len(frames) + 5 else -1

    patch = {"VideoCapture": FakeCap, "imshow": lambda *a: None, "namedWindow": lambda *a: None,
             "setWindowProperty": lambda *a: None, "destroyAllWindows": lambda *a: None, "waitKey": wait}
    saved = {k: getattr(cv2, k) for k in patch}
    beep = rc._beep
    try:
        for k, v in patch.items():
            setattr(cv2, k, v)
        rc._beep = lambda *a: None
        out = rc.capture_webcam(0, TMP / "realcam-live" / "captures", _board, n_target=24)
    finally:
        for k, v in saved.items():
            setattr(cv2, k, v)
        rc._beep = beep
    kept = sorted(out.glob("*.png"))
    # a pose is kept only if it adds image cells or a new tilt: some of these ten overlap and are skipped
    assert 6 <= len(kept) <= 10, len(kept)
    for f in kept[:3]:                                      # full-resolution frames still give the full target
        ids, _ = _board.detect(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
        assert len(ids) >= 12
