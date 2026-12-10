"""Detection and frame gates, on images whose exact geometry is known."""
import numpy as np

from helpers import PRODUCT

from cameraeol.board import Board
from cameraeol.imageqc import edge_sharpness, gate_frame
from cameraeol.poses import calibration_plan
from cameraeol.render import Disturbance, Exposure, Optics, RayCache, TexturePyramid, expose, render_target

_board = Board(PRODUCT.board)
_tex, _ppm = _board.texture()
_pyr = TexturePyramid(_tex, _ppm, PRODUCT.board.margin_m)
_rays = RayCache(PRODUCT.nominal)
_plan = calibration_plan(PRODUCT.nominal, PRODUCT.board, PRODUCT.plan_kind)


def _frame(pose, disturbance=None, seed=3, blur=0.55):
    ss = render_target(_rays, pose.R(), pose.t(), _pyr)
    return expose(ss, PRODUCT.nominal, Optics(blur_sigma_px=blur), Exposure(), disturbance, np.random.default_rng(seed))


def test_corners_within_a_tenth_of_a_pixel():
    errs = []
    for pose in (_plan[0], _plan[4], _plan[12]):
        img = _frame(pose)
        ids, c = _board.detect(img)
        assert len(ids) >= 40
        P = (pose.R() @ _board.corners_3d[ids].T).T + pose.t()
        errs.append(np.linalg.norm(c - PRODUCT.nominal.project(P), axis=1))
    e = np.concatenate(errs)
    assert e.mean() < 0.10, e.mean()
    assert abs(np.mean([x.mean() for x in errs])) < 0.10


def test_clean_frame_accepted():
    img = _frame(_plan[4])
    ids, c = _board.detect(img)
    g = gate_frame(img, _board, ids, c, PRODUCT.limits)
    assert g.ok, g.reasons


def test_motion_blur_frame_refused():
    img = _frame(_plan[4], Disturbance(motion_px=(3.0, 0.0)))
    ids, c = _board.detect(img)
    g = gate_frame(img, _board, ids, c, PRODUCT.limits)
    assert "MOTION_BLUR" in g.reasons


def test_glare_on_target_refused():
    pose = _plan[4]
    ids, c = _board.detect(_frame(pose))
    x, y = c.mean(axis=0)
    img = _frame(pose, Disturbance(glare=(float(x), float(y), 40.0, 1.6)))
    ids, c = _board.detect(img)
    g = gate_frame(img, _board, ids, c, PRODUCT.limits)
    assert "GLARE" in g.reasons


def test_sharpness_follows_known_blur_without_saturating():
    """Measured edge sigma against the optical blur put into the image (plus 1-px pixel integration).
    The renderer adds about 0.1 px of its own (texture filtering), hence the offset tolerance."""
    measured = []
    for blur in (0.6, 1.0, 1.4):
        img = _frame(_plan[0], blur=blur)
        ids, c = _board.detect(img)
        e = edge_sharpness(img, _board, ids, c)
        assert e is not None
        expected = float(np.hypot(blur, 0.2887))
        assert -0.05 < e.sigma_px - expected < 0.25, (blur, e.sigma_px, expected)
        measured.append(e.sigma_px)
    assert measured[2] - measured[1] > 0.3 and measured[1] - measured[0] > 0.25   # no saturation near the limit


def test_clean_tilted_view_is_isotropic():
    img = _frame(_plan[10])
    ids, c = _board.detect(img)
    e = edge_sharpness(img, _board, ids, c)
    assert e.anisotropy < 1.1