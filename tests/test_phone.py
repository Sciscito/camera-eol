"""Guided phone trial: drawing of the pages and reception of the photos, without opening a window."""
import json
import shutil
import urllib.error
import urllib.request

import cv2
import numpy as np

from helpers import TMP

import cameraeol.phone as ph
import cameraeol.realcam as rc


def test_plan_covers_the_image_and_the_sketch_is_never_taken_for_the_target():
    plan = ph.shot_plan()
    assert len(plan) == 21 and sum(1 for s in plan if s["az"] or s["el"]) == 12
    board = rc.screen_board()
    for k in (0, 9, 20):
        ids, _ = board.detect(cv2.cvtColor(ph.shot_page(1920, 1080, k, plan), cv2.COLOR_BGR2GRAY))
        assert len(ids) == board.n_corners                      # the target itself is intact
    ids, _ = board.detect(cv2.cvtColor(ph.sketch(plan[4], 600), cv2.COLOR_BGR2GRAY))
    assert len(ids) == 0


def test_photos_are_received_checked_and_kept_byte_for_byte():
    root = TMP / "phone"
    shutil.rmtree(root, ignore_errors=True)
    box = ph.Inbox(root, {"square_mm": 21.5, "half_range_mm": 0.01})
    srv, url = ph.serve(box, "127.0.0.1")
    try:
        def post(data, to=url):
            with urllib.request.urlopen(urllib.request.Request(to, data=data, method="POST"), timeout=20) as r:
                return json.loads(r.read())["why"]
        target = cv2.imencode(".jpg", cv2.resize(rc._target_canvas(1920, 1080)[0], (1600, 900)))[1].tobytes()
        blank = cv2.imencode(".jpg", np.full((900, 1600), 200, np.uint8))[1].tobytes()
        assert post(target) is None and post(target) is None    # sent twice, kept once
        assert "damier" in post(blank) and "JPEG" in post(b"ftypheic")
        assert [f.read_bytes() for f in (root / "photos").iterdir()] == [target]
        assert rc._square_mm(None, root / rc.SCALE_FILE.name) == 21.5
        try:
            post(target, url[:-3])
            raise AssertionError("the page must not answer without its full address")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()
    assert cv2.QRCodeDetector().detectAndDecode(ph.send_page(1920, 1080, url, box, 21))[0] == url


def test_a_photo_from_another_lens_is_refused():
    from PIL import Image
    d = TMP / "lens"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    im = Image.fromarray(cv2.resize(rc._target_canvas(1920, 1080)[0], (1600, 900)))
    for k, focal in enumerate((6.86, 6.86, 2.22)):              # main lens twice, then ultra-wide (macro mode)
        ex = Image.Exif()
        ex.get_ifd(0x8769)[0x920A] = focal
        im.save(d / f"{k}.jpg", exif=ex)
    views, rejected, _, _ = rc.load_views(sorted(d.iterdir()), rc.screen_board())
    assert len(views) == 2 and rejected[0][0] == "2.jpg" and "objectif" in rejected[0][1]
