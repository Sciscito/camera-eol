"""Real camera, real images: the same detection and calibration code as the station, on your own webcam or phone.

    python -m cameraeol.realcam target                      # full-screen ChArUco target on this monitor
    python -m cameraeol.realcam webcam                      # guided capture + calibration + report
    python -m cameraeol.realcam photos DIR                  # same from phone photos (JPEG/PNG)
    python -m cameraeol.realcam measure RUN_DIR PHOTO --ref-mm 140 --name stylo   # measure any object on the target plane

The target is shown on a screen: a monitor is flatter than any printed sheet. Its physical scale (one
square, in mm) comes from the size the monitor declares in its EDID, or from a ruler (--square-mm). It only
matters for metric measurements: intrinsics do not depend on it, a planar target fixes shape, not size.
"""
from __future__ import annotations

import argparse
import base64
from html import escape as _escape
import datetime as dt
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .artifacts import write_opencv_yaml
from .board import Board, BoardSpec
from .calibrate import View, calibrate
from .camera import Intrinsics

SCREEN_SQUARES = (14, 8)
WIN = "cameraeol"
# Sensor axes, whatever the EXIF orientation says: a phone turned over must not move the optical centre.
READ_GRAY = cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION
SCALE_FILE = Path("runs/mire-ecran.json")      # scale of the last target shown, read back by `photos`


def screen_board(square_mm: float = 30.0) -> Board:
    s = square_mm / 1000.0
    return Board(BoardSpec(squares_x=SCREEN_SQUARES[0], squares_y=SCREEN_SQUARES[1], square_m=s, marker_m=0.75 * s,
                           dictionary="DICT_5X5_100", margin_m=0.0, target_id=f"SCREEN-{SCREEN_SQUARES[0]}x"
                                                                                  f"{SCREEN_SQUARES[1]}"))


# ------------------------------------------------------------------------------------------------- target
def _screen_size() -> tuple[int, int]:
    """Physical pixels of the main screen. The target is drawn at exactly this size: a full-screen window
    stretches its image to fill the screen, and a 16:9 image on a 16:10 screen would show rectangular
    squares, hence a wrong fy / fx."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)      # real pixels, not the scaled desktop
        except Exception:
            pass                                                # already set, or an old Windows
        try:
            w, h = (ctypes.windll.user32.GetSystemMetrics(k) for k in (0, 1))
            if w > 0 and h > 0:
                return int(w), int(h)
        except Exception:
            pass
    return 1920, 1080


def _square_px(screen_w: int, screen_h: int) -> int:
    return int(min(screen_w * 0.875 / SCREEN_SQUARES[0], screen_h * 8 / 9 / SCREEN_SQUARES[1]))   # white border kept


def pitch_from_edid(edid: bytes, screen: tuple[int, int]) -> tuple[float, float] | None:
    """Pixel pitch (mm) and its half-range, from the native timing of a monitor's EDID.

    The EDID gives the active area in whole millimetres. Pixels are square, so width and height bound the
    same pitch, and the overlap of the two intervals is narrower than either. None when the screen does not
    run at its native resolution (the image is then rescaled) or when the size is not credible: many
    televisions declare "16 x 9 mm", or one size for every panel."""
    if len(edid) < 128 or edid[:8] != b"\x00\xff\xff\xff\xff\xff\xff\x00" or not (edid[54] or edid[55]):
        return None
    d = edid[54:72]
    px = (d[2] | (d[4] & 0xF0) << 4, d[5] | (d[7] & 0xF0) << 4)
    mm = (d[12] | (d[14] & 0xF0) << 4, d[13] | (d[14] & 0x0F) << 8)
    if px != tuple(screen) or min(mm) < 100:
        return None
    lo = max((m - 0.5) / n for m, n in zip(mm, px))
    hi = min((m + 0.5) / n for m, n in zip(mm, px))
    return ((lo + hi) / 2, (hi - lo) / 2) if lo < hi else None


def _main_screen_edid() -> bytes | None:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        import winreg
        from ctypes import wintypes

        class Device(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("DeviceName", wintypes.WCHAR * 32),
                        ("DeviceString", wintypes.WCHAR * 128), ("StateFlags", wintypes.DWORD),
                        ("DeviceID", wintypes.WCHAR * 128), ("DeviceKey", wintypes.WCHAR * 128)]

        enum = ctypes.windll.user32.EnumDisplayDevicesW
        k = 0
        while True:
            gpu = Device(cb=ctypes.sizeof(Device))
            if not enum(None, k, ctypes.byref(gpu), 0):
                return None
            k += 1
            if not gpu.StateFlags & 4:                          # DISPLAY_DEVICE_PRIMARY_DEVICE
                continue
            mon, other = Device(cb=ctypes.sizeof(Device)), Device(cb=ctypes.sizeof(Device))
            if not enum(gpu.DeviceName, 0, ctypes.byref(mon), 1):       # 1: interface name, i.e. the registry path
                return None
            if enum(gpu.DeviceName, 1, ctypes.byref(other), 1):         # duplicated desktop: which one is looked at?
                return None
            _, model, instance, _ = mon.DeviceID.split("#")
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"SYSTEM\CurrentControlSet\Enum\DISPLAY\{model}\{instance}"
                                                           r"\Device Parameters") as key:
                return bytes(winreg.QueryValueEx(key, "EDID")[0])
    except Exception:
        return None


def screen_scale() -> dict | None:
    """Size of one target square on the main screen, without a ruler. None when the monitor cannot be trusted."""
    size, edid = _screen_size(), _main_screen_edid()
    pitch = pitch_from_edid(edid, size) if edid else None
    if pitch is None:
        return None
    sq = _square_px(*size)
    return {"square_mm": round(sq * pitch[0], 4), "half_range_mm": round(sq * pitch[1], 4), "square_px": sq,
            "pitch_mm": round(pitch[0], 6), "screen_px": list(size)}


def _square_mm(given: float | None, saved: Path | None = None) -> float:
    """The ruler if given, else the scale saved when the target was shown, else the current screen."""
    if given is not None:
        return given
    if saved and saved.exists():
        s, where = json.loads(saved.read_text(encoding="utf-8")), "écran où la mire a été affichée"
    else:
        s, where = screen_scale(), "écran principal actuel"
    if not s:
        raise SystemExit("La taille de l'écran n'est pas connue : mesurer 10 cases à la règle et passer --square-mm.")
    print(f"Case : {s['square_mm']:.2f} mm ± {s['half_range_mm']:.2f} ({where})")
    return s["square_mm"]


def _target_canvas(screen_w: int = 1920, screen_h: int = 1080) -> tuple[np.ndarray, int, int]:
    b = screen_board()
    sq = _square_px(screen_w, screen_h)
    w, h = SCREEN_SQUARES[0] * sq, SCREEN_SQUARES[1] * sq
    img = b.cv_board.generateImage((w, h), marginSize=0, borderBits=1)
    canvas = np.full((screen_h, screen_w, 3), 255, np.uint8)
    y0, x0 = (screen_h - h) // 2, (screen_w - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img[:, :, None]
    return canvas, x0, y0 + h


def _fullscreen(img: np.ndarray) -> None:
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(WIN, img)


def show_target() -> None:
    canvas, x0, yb = _target_canvas(*_screen_size())
    scale = screen_scale()
    if scale:
        SCALE_FILE.parent.mkdir(parents=True, exist_ok=True)
        SCALE_FILE.write_text(json.dumps(scale, indent=1), encoding="utf-8")
        text = f"Case : {scale['square_mm']:.2f} mm, d'apres la taille de l'ecran. Rien a mesurer.   Echap = quitter"
    else:
        SCALE_FILE.unlink(missing_ok=True)                      # never reuse the scale of another screen
        text = "Mesure 10 cases a la regle, bord a bord, et divise par 10 : c'est --square-mm.   Echap = quitter"
    cv2.putText(canvas, text, (x0, yb + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 90, 90), 1, cv2.LINE_AA)
    _fullscreen(canvas)
    while cv2.waitKey(50) not in (27, ord("q")):
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


# ------------------------------------------------------------------------------------------------ capture
def _rough_K(size: tuple[int, int]) -> np.ndarray:
    W, H = size
    f = 0.9 * W
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def _beep(freq: int = 1400, ms: int = 90) -> None:
    try:
        import winsound
        winsound.Beep(freq, ms)
    except Exception:
        print("", end="", flush=True)


def capture_webcam(index: int, out: Path, board: Board, n_target: int = 24, width: int = 1920,
                   height: int = 1080) -> Path:
    """Guided capture with a single screen: the screen shows the target, the camera is moved in front of it.

    A frame is kept automatically (with a beep) when the target is still for 8 frames and the view brings
    something new: unexplored image cells or a new tilt. The status line under the target says what the
    camera sees. SPACE keeps a frame anyway, Q or Esc ends."""
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # Autofocus moves the lens, and so changes the focal length between frames: lock it if the driver allows.
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if not cap.isOpened():
        raise RuntimeError(f"webcam {index} introuvable")
    base, x0, yb = _target_canvas(*_screen_size())
    cols, rows = 8, 5
    covered = np.zeros((rows, cols), bool)
    tilts: list[np.ndarray] = []
    kept, still, flash = 0, 0, 0
    prev, K = None, None
    gx = gy = None
    okp, rv = False, None
    while kept < n_target:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        K = K if K is not None else _rough_K((W, H))
        small = cv2.resize(gray, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        ids, c = board.detect(small)
        c = c * 2.0 + 0.5  # back to full-resolution pixel centres
        useful = False
        if len(ids) >= 12:
            moved = np.inf
            if prev is not None and np.array_equal(prev[0], ids):
                moved = float(np.linalg.norm(prev[1] - c, axis=1).mean())
            still = still + 1 if moved < 1.0 else 0
            prev = (ids, c)
            okp, rv, _ = cv2.solvePnP(board.corners_3d[ids], c, K, None)
            gx = np.clip((c[:, 0] / W * cols).astype(int), 0, cols - 1)
            gy = np.clip((c[:, 1] / H * rows).astype(int), 0, rows - 1)
            fresh = ~covered[gy, gx]
            new_cells = len(set(zip(gy[fresh].tolist(), gx[fresh].tolist())))
            new_tilt = okp and all(np.linalg.norm(cv2.Rodrigues(rv)[0].T @ cv2.Rodrigues(t)[0] - np.eye(3)) > 0.16
                                   for t in tilts)
            useful = new_cells >= 2 or bool(new_tilt)
            status = (f"{len(ids)} coins vus  |  {'immobile' if still >= 8 else 'tiens la camera immobile'}  |  "
                      f"{'vue utile' if useful else 'deja vu : change d angle ou de zone'}")
        else:
            still, prev = 0, None
            status = "mire non vue : vise l'ecran"
        canvas = base.copy()
        cv2.putText(canvas, f"{kept}/{n_target} vues   {status}   (ESPACE garder, Q terminer)", (x0, yb + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 40), 2, cv2.LINE_AA)
        # coverage map of the CAMERA image, top-left margin
        cw, ch = 16, 9
        for r in range(rows):
            for k in range(cols):
                col = (60, 180, 60) if covered[r, k] else (215, 215, 215)
                cv2.rectangle(canvas, (x0 + k * (cw + 2), 10 + r * (ch + 2)),
                              (x0 + k * (cw + 2) + cw, 10 + r * (ch + 2) + ch), col, -1)
        if flash:
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, canvas.shape[0] - 1), (60, 200, 60), 14)
            flash -= 1
        _fullscreen(canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        force = key == ord(" ") and len(ids) >= 12
        if len(ids) >= 12 and ((still >= 8 and useful) or force):
            cv2.imwrite(str(out / f"cap_{kept:02d}.png"), frame)
            covered[gy, gx] = True
            if okp:
                tilts.append(rv)
            kept += 1
            still, flash = 0, 4
            _beep()
    cap.release()
    cv2.destroyAllWindows()
    _beep(900, 250)
    return out


# --------------------------------------------------------------------------------------------- calibrate
def _lens(f: Path) -> str | None:
    """Lens and zoom written by the phone (EXIF), when Pillow is there to read them."""
    try:
        from PIL import Image
        with Image.open(f) as im:
            e = im.getexif().get_ifd(0x8769)
        parts = [str(e[k]) for k in (0xA434, 0x920A, 0xA405) if k in e]     # model, focal (mm), 35 mm equivalent
        return " / ".join(parts) or None
    except Exception:
        return None


def load_views(files: list[Path], board: Board, every_holdout: int = 5):
    views, rejected, size = [], [], None
    shots = []
    lens = {f: _lens(f) for f in files}
    known = [v for v in lens.values() if v]
    usual = max(set(known), key=known.count) if known else None
    for f in files:
        if lens[f] and lens[f] != usual:                        # macro or zoom: another lens, another calibration
            rejected.append((f.name, f"autre objectif ou zoom : {lens[f]}"))
            continue
        img = cv2.imread(str(f), READ_GRAY)
        if img is None:
            rejected.append((f.name, "illisible (HEIC ? exporter en JPEG)"))
            continue
        if size is None:
            size = (img.shape[1], img.shape[0])
        if (img.shape[1], img.shape[0]) != size:
            rejected.append((f.name, f"taille {img.shape[1]}x{img.shape[0]} différente"))
            continue
        ids, c = board.detect(img)
        if len(ids) < 12:
            rejected.append((f.name, f"mire non trouvée ({len(ids)} coins)"))
            continue
        k = len(views)
        views.append(View(k, f.name, holdout=(k % every_holdout == every_holdout - 1), ids=ids, corners=c))
        shots.append((f, img))
    return views, rejected, size, shots


def calibrate_folder(folder: Path, square_mm: float, out: Path | None = None, camera_name: str = "") -> Path:
    folder = Path(folder)
    out = Path(out or folder.parent / (folder.name + "-calib"))
    out.mkdir(parents=True, exist_ok=True)
    board = screen_board(square_mm)
    files = sorted([p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif")])
    views, rejected, size, shots = load_views(files, board)
    if len(views) < 8:
        raise SystemExit(f"Seulement {len(views)} vues exploitables : il en faut au moins 8. Refus : {rejected}")
    train = [v for v in views if not v.holdout]          # the validation views never reach any estimator
    obj = [board.corners_3d[v.ids].astype(np.float32) for v in train]
    img = [v.corners.astype(np.float32).reshape(-1, 1, 2) for v in train]
    K0 = cv2.initCameraMatrix2D(obj, img, size)
    guess = Intrinsics.from_opencv(size, K0, np.zeros(5))
    cal = calibrate(views, board, size, guess, fix_k3=True)
    i = cal.intrinsics
    straight = _line_straightness(views, board, i)
    checks = _validity(cal)
    result = {
        "camera": camera_name or "caméra", "date": dt.datetime.now().isoformat(timespec="seconds"),
        "size": size, "square_mm": square_mm, "files": [f.name for f in files], "rejected": rejected,
        "intrinsics": i.to_dict(), "sigma": cal.sigma, "rms_px": cal.rms_px, "holdout_rms_px": cal.holdout_rms_px,
        "coverage": cal.coverage, "coverage_grid": cal.coverage_grid, "n_views": cal.n_views,
        "n_corners": cal.n_corners, "dropped": cal.dropped_views, "per_view": cal.per_view,
        "hfov_deg": i.horizontal_fov_deg(), "straightness": straight, "checks": checks,
    }
    (out / "calibration.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    write_opencv_yaml(out / "camera_opencv.yaml", camera_name or "camera", cal)
    _save_before_after(shots, views, i, out)
    write_report(out)
    return out


def _validity(cal) -> list[dict]:
    i = cal.intrinsics
    rows = [
        ("Couverture de l'image", cal.coverage, ">= 0.60", cal.coverage >= 0.60),
        ("Erreur de reprojection (px)", cal.rms_px, "<= 0.50", cal.rms_px <= 0.50),
        ("Erreur sur photos de validation (px)", cal.holdout_rms_px, "<= 0.70",
         bool(np.isfinite(cal.holdout_rms_px)) and cal.holdout_rms_px <= 0.70),   # no validation = not valid
        ("Incertitude focale (% de f)", 100 * cal.sigma["fx"] / i.fx, "<= 0.30", 100 * cal.sigma["fx"] / i.fx <= 0.30),
        ("Incertitude centre optique (px)", max(cal.sigma["cx"], cal.sigma["cy"]), "<= 3.0",
         max(cal.sigma["cx"], cal.sigma["cy"]) <= 3.0),
    ]
    return [{"label": a, "value": float(b), "limit": c, "ok": bool(d)} for a, b, c, d in rows]


def _line_straightness(views, board: Board, intr: Intrinsics) -> dict:
    """How far the target's straight rows bend in the raw image, and after correction (px, max over rows)."""
    cols = board.spec.squares_x - 1
    raw, cor = [], []
    for v in views:
        und = intr.undistort_normalized(v.corners)
        und_px = np.column_stack([und[:, 0] * intr.fx + intr.cx, und[:, 1] * intr.fy + intr.cy])
        rows = v.ids // cols
        for r in np.unique(rows):
            m = rows == r
            if m.sum() < 6:
                continue
            for pts, acc in ((v.corners[m], raw), (und_px[m], cor)):
                p = pts - pts.mean(0)
                _, _, vt = np.linalg.svd(p, full_matrices=False)
                acc.append(float(np.abs(p @ vt[1]).max()))
    return {"raw_max_px": max(raw) if raw else None, "raw_median_px": float(np.median(raw)) if raw else None,
            "corrected_max_px": max(cor) if cor else None,
            "corrected_median_px": float(np.median(cor)) if cor else None}


def _save_before_after(shots, views, intr: Intrinsics, out: Path) -> None:
    # pick the view whose corners reach furthest from the centre: that is where distortion shows
    W, H = intr.size
    best = max(range(len(views)), key=lambda k: np.max(np.hypot(views[k].corners[:, 0] - W / 2,
                                                              views[k].corners[:, 1] - H / 2)))
    img = shots[best][1]
    newK, _ = cv2.getOptimalNewCameraMatrix(intr.K(), intr.dist(), (W, H), 0.0)
    und = cv2.undistort(img, intr.K(), intr.dist(), None, newK)
    for name, im in (("avant.jpg", img), ("apres.jpg", und)):
        c = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        for y in np.linspace(0, H - 1, 9)[1:-1]:
            cv2.line(c, (0, int(y)), (W - 1, int(y)), (40, 170, 255), 1, cv2.LINE_AA)
        for x in np.linspace(0, W - 1, 13)[1:-1]:
            cv2.line(c, (int(x), 0), (int(x), H - 1), (40, 170, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / name), cv2.resize(c, (960, int(960 * H / W)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    for k, (f, im) in enumerate(shots):
        th = cv2.cvtColor(cv2.resize(im, (320, int(320 * H / W)), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        s = 320 / W
        for p in views[k].corners:
            cv2.circle(th, (int(p[0] * s), int(p[1] * s)), 2, (0, 200, 255), -1)
        cv2.imwrite(str(out / f"thumb_{k:02d}.jpg"), th, [cv2.IMWRITE_JPEG_QUALITY, 80])


# ----------------------------------------------------------------------------------------------- measure
def _refine_side(gray: np.ndarray, a: np.ndarray, b: np.ndarray, half: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Fit a straight line to an object edge between two clicked corners (the corners themselves are excluded)."""
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    pts = []
    for f in np.linspace(0.15, 0.85, 40):
        c = a + f * (b - a)
        offs = np.arange(-half, half + 1e-9, 0.25)
        q = c[None] + offs[:, None] * n[None]
        prof = cv2.remap(g, q[:, 0].astype(np.float32).reshape(1, -1), q[:, 1].astype(np.float32).reshape(1, -1),
                         cv2.INTER_LINEAR).ravel()
        grad = np.abs(np.gradient(prof))
        k = int(np.argmax(grad))
        if 1 <= k < len(grad) - 1:
            y0, y1, y2 = grad[k - 1], grad[k], grad[k + 1]
            den = y0 - 2 * y1 + y2
            sub = 0.5 * (y0 - y2) / den if abs(den) > 1e-9 else 0.0
            pts.append(c + (offs[k] + sub * 0.25) * n)
    P = np.array(pts)
    for _ in range(3):  # robust line fit: drop points far from the current line
        m = P.mean(0)
        _, _, vt = np.linalg.svd(P - m)
        dist = np.abs((P - m) @ vt[1])
        keep = dist < max(0.75, 2.5 * np.median(dist))
        P = P[keep]
    m = P.mean(0)
    _, _, vt = np.linalg.svd(P - m)
    return m, vt[0]


def _intersect(l1, l2) -> np.ndarray:
    (p, u), (q, v) = l1, l2
    A = np.column_stack([u, -v])
    s = np.linalg.solve(A, q - p)
    return p + s[0] * u


def measure_object(run_dir: Path, photo: Path, n_points: int = 2, ref_mm: float | None = None,
                   name: str = "objet", clicks: list | None = None, plane_offset_mm: float = 0.0) -> dict:
    """Measure an everyday object lying flat on the target plane, from a single photo.

    n_points = 2: length between two clicked points (a pen, from tip to cap).
    n_points = 4: a rectangular object (a sheet of paper): its edges are fitted by straight lines and
    its corners are the intersections, so the clicks only need to be roughly right.
    ref_mm: the same length measured with a ruler, for comparison (optional).
    plane_offset_mm: how far the object's top face sits in front of the target (its thickness).
    """
    run_dir = Path(run_dir)
    calib = json.loads((run_dir / "calibration.json").read_text(encoding="utf-8"))
    intr = Intrinsics.from_dict(calib["intrinsics"])
    board = screen_board(calib["square_mm"])
    gray = cv2.imread(str(photo), READ_GRAY)
    if gray is None:
        raise SystemExit(f"photo illisible : {photo}")
    if (gray.shape[1], gray.shape[0]) != tuple(intr.size):
        raise SystemExit(f"la photo fait {gray.shape[1]}x{gray.shape[0]} px, la calibration {intr.size}")
    ids, c = board.detect(gray)
    if len(ids) < 8:
        raise SystemExit("mire trop peu visible autour de l'objet (8 coins minimum)")
    if clicks is None:
        clicks = _click_points(gray, n_points, name)
    P = np.array(clicks, dtype=float)
    if n_points == 4:
        ctr = P.mean(0)
        P = P[np.argsort(np.arctan2(P[:, 1] - ctr[1], P[:, 0] - ctr[0]))]
        sides = [_refine_side(gray, P[k], P[(k + 1) % 4]) for k in range(4)]
        P = np.array([_intersect(sides[(k - 1) % 4], sides[k]) for k in range(4)])

    def lengths(K, dist) -> list[float]:
        ok, rv, tv = cv2.solvePnP(board.corners_3d[ids], c, K, dist)
        R = cv2.Rodrigues(rv)[0]
        n = R[:, 2]
        p0 = tv.ravel() - n * (plane_offset_mm / 1000.0)   # object face, slightly in front of the target
        und = cv2.undistortPoints(P.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
        rays = np.column_stack([und, np.ones(len(P))])
        X = np.array([r * (n @ p0) / (n @ r) for r in rays])
        if len(P) == 2:
            return [float(np.linalg.norm(X[1] - X[0]) * 1000)]
        e = [np.linalg.norm(X[(k + 1) % 4] - X[k]) * 1000 for k in range(4)]
        a, b = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
        return [float(max(a, b)), float(min(a, b))]

    meas = lengths(intr.K(), intr.dist())
    W, H = intr.size
    naive = np.array([[0.9 * W, 0, W / 2], [0, 0.9 * W, H / 2], [0, 0, 1]])
    meas0 = lengths(naive, np.zeros(5))
    res = {"photo": Path(photo).name, "name": name, "n_points": n_points, "measured_mm": meas,
           "naive_mm": meas0, "ref_mm": ref_mm, "error_mm": (meas[0] - ref_mm) if ref_mm else None,
           "naive_error_mm": (meas0[0] - ref_mm) if ref_mm else None, "plane_offset_mm": plane_offset_mm,
           "points": P.tolist()}
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    pts = np.round(P).astype(np.int32)
    if n_points == 4:
        cv2.polylines(vis, [pts], True, (40, 200, 255), 3, cv2.LINE_AA)
    else:
        cv2.line(vis, tuple(pts[0]), tuple(pts[1]), (40, 200, 255), 3, cv2.LINE_AA)
    for q in pts:
        cv2.circle(vis, tuple(q), 7, (40, 200, 255), 2, cv2.LINE_AA)
    for q in c:
        cv2.circle(vis, (int(q[0]), int(q[1])), 3, (60, 200, 60), -1)
    Wv = 960
    cv2.imwrite(str(run_dir / "mesure.jpg"), cv2.resize(vis, (Wv, int(Wv * gray.shape[0] / gray.shape[1]))),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    (run_dir / "mesure.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(run_dir)
    return res


def _click_points(gray: np.ndarray, n: int, name: str) -> list:
    pts = []
    H, W = gray.shape
    sc = min(1.0, 1500 / W)
    disp = cv2.cvtColor(cv2.resize(gray, (int(W * sc), int(H * sc))), cv2.COLOR_GRAY2BGR)

    def on(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x / sc, y / sc))
            cv2.circle(disp, (x, y), 6, (0, 0, 255), 2)
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on)
    what = "les 2 extremites" if n == 2 else "les 4 coins (a peu pres suffit)"
    while len(pts) < n:
        show = disp.copy()
        cv2.putText(show, f"{name} : clique {what}  ({len(pts)}/{n})   Echap = annuler", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow(WIN, show)
        if cv2.waitKey(20) == 27:
            raise SystemExit("mesure annulée")
    cv2.destroyAllWindows()
    return pts


# ------------------------------------------------------------------------------------------------ report
def _b64(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode() if path.exists() else ""


def write_report(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    E = _escape                # every string that comes from a file name or the command line
    c = json.loads((run_dir / "calibration.json").read_text(encoding="utf-8"))
    m = json.loads((run_dir / "mesure.json").read_text(encoding="utf-8")) if (run_dir / "mesure.json").exists() else None
    i, s = c["intrinsics"], c["sigma"]
    st = c["straightness"]
    ok_all = all(x["ok"] for x in c["checks"])
    thumbs = "".join(
        f'<figure><img src="{_b64(run_dir / f"thumb_{k:02d}.jpg")}"><figcaption>{E(v["label"])}'
        f'{" · validation" if v["holdout"] else ""} · {v["rms"]:.2f} px</figcaption></figure>'
        for k, v in enumerate(sorted(c["per_view"], key=lambda v: v["index"])))
    grid = "".join("<tr>" + "".join(f'<td class="{"on" if x else ""}"></td>' for x in row) + "</tr>"
                   for row in c["coverage_grid"])
    checks = "".join(f'<tr><td>{E(x["label"])}</td><td class="num">{x["value"]:.3f}</td><td class="num">{x["limit"]}</td>'
                     f'<td class="{"ok" if x["ok"] else "ko"}">{"OK" if x["ok"] else "NON"}</td></tr>' for x in c["checks"])
    meas = ""
    if m:
        dims = " × ".join(f"{x:.1f}" for x in m["measured_mm"])
        dims0 = " × ".join(f"{x:.1f}" for x in m["naive_mm"])
        ref = (f'<div class="kpi"><span>À la règle</span><b>{m["ref_mm"]:.1f} mm</b><em>référence</em></div>'
               if m.get("ref_mm") else "")
        err = f'écart {m["error_mm"]:+.2f} mm' if m.get("error_mm") is not None else "mesure sur le plan de la mire"
        err0 = f'écart {m["naive_error_mm"]:+.2f} mm' if m.get("naive_error_mm") is not None else ""
        meas = f"""
<section><h2>Mesure d'un objet du quotidien : {E(m['name'])}</h2>
<p class="lead">L'objet est posé à plat sur le plan de la mire. Une seule photo suffit : la mire donne la position du plan, la calibration transforme chaque pixel en rayon, et l'intersection donne des millimètres.</p>
<div class="kpis">{ref}
<div class="kpi"><span>Avec la calibration</span><b>{dims} mm</b><em>{err}</em></div>
<div class="kpi"><span>Sans calibration (focale devinée, sans distorsion)</span><b>{dims0} mm</b><em>{err0}</em></div>
</div>
<img class="wide" src="{_b64(run_dir / 'mesure.jpg')}" style="margin-top:12px">
</section>"""
    html = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Calibration réelle · {E(c['camera'])}</title>
<style>
:root{{--bg:#0d0f12;--card:#161a1f;--line:#262c34;--txt:#e8ecf1;--mut:#8b96a3;--ok:#3ecf8e;--ko:#ff5d5d;--acc:#ffb020}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--txt);font:15px/1.55 system-ui,Segoe UI,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:32px 20px 60px}}h1{{font-size:26px;font-weight:600;margin:0 0 4px}}h2{{font-size:18px;font-weight:600;margin:0 0 12px}}
.sub{{color:var(--mut);margin:0 0 24px}}section{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin:0 0 18px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}}.kpi{{background:#0f1216;border:1px solid var(--line);border-radius:10px;padding:12px 14px}}
.kpi span{{display:block;color:var(--mut);font-size:12.5px}}.kpi b{{display:block;font-size:20px;font-weight:600;font-variant-numeric:tabular-nums;margin-top:2px}}.kpi em{{color:var(--mut);font-style:normal;font-size:12.5px}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left}}.num{{font-variant-numeric:tabular-nums;text-align:right}}
.ok{{color:var(--ok);font-weight:600}}.ko{{color:var(--ko);font-weight:600}}.pill{{display:inline-block;padding:3px 10px;border-radius:99px;font-weight:600;font-size:13px}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}.pair img,.wide{{width:100%;border-radius:8px;border:1px solid var(--line)}}
.thumbs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px}}figure{{margin:0}}figure img{{width:100%;border-radius:6px}}figcaption{{color:var(--mut);font-size:12px}}
.cov td{{width:12.5%;height:26px;border:1px solid var(--line);background:#0f1216}}.cov td.on{{background:#1f6f4a}}
.lead{{color:var(--mut);margin:-4px 0 14px}}.note{{color:var(--mut);font-size:13px}}
</style></head><body><main>
<h1>Calibration réelle · {E(c['camera'])}</h1>
<p class="sub">{c['date']} · {c['size'][0]}×{c['size'][1]} px · {c['n_views']} photos de calibration · mire ChArUco affichée sur un écran, case de {c['square_mm']:.2f} mm · même code de détection et de calibration que le banc</p>
<section><h2>Résultat <span class="pill" style="background:{'#13392a' if ok_all else '#3a1717'};color:{'var(--ok)' if ok_all else 'var(--ko)'}">{'MESURE VALIDE' if ok_all else 'MESURE À REFAIRE'}</span></h2>
<div class="kpis">
<div class="kpi"><span>Focale fx</span><b>{i['fx']:.1f} px</b><em>± {s['fx']:.2f} px (1σ)</em></div>
<div class="kpi"><span>Centre optique</span><b>{i['cx']:.1f} , {i['cy']:.1f}</b><em>± {s['cx']:.2f} , {s['cy']:.2f} px</em></div>
<div class="kpi"><span>Distorsion k1 , k2</span><b>{i['k1']:+.4f} , {i['k2']:+.4f}</b><em>± {s['k1']:.4f} , {s['k2']:.4f}</em></div>
<div class="kpi"><span>Champ horizontal</span><b>{c['hfov_deg']:.1f}°</b><em>tangentielle {i['p1']:+.5f} , {i['p2']:+.5f}</em></div>
<div class="kpi"><span>Reprojection</span><b>{c['rms_px']:.3f} px</b><em>validation {c['holdout_rms_px']:.3f} px</em></div>
</div></section>
<section><h2>Les lignes droites redeviennent droites</h2>
<p class="lead">Courbure des rangées de la mire : {st['raw_max_px']:.2f} px dans l'image brute, {st['corrected_max_px']:.2f} px une fois corrigée (maximum sur toutes les photos).</p>
<div class="pair"><figure><img src="{_b64(run_dir / 'avant.jpg')}"><figcaption>Image brute, grille droite superposée</figcaption></figure>
<figure><img src="{_b64(run_dir / 'apres.jpg')}"><figcaption>Image corrigée avec la calibration</figcaption></figure></div></section>
{meas}
<section><h2>Peut-on faire confiance à cette mesure ?</h2>
<table><tr><th>Critère</th><th class="num">Valeur</th><th class="num">Limite</th><th></th></tr>{checks}</table>
<p class="note">Les photos de validation (une sur cinq) ne servent pas au calcul : elles vérifient que le modèle prédit des images qu'il n'a jamais vues.</p>
<h2 style="margin-top:18px">Couverture de l'image</h2><table class="cov">{grid}</table></section>
<section><h2>Photos utilisées</h2><div class="thumbs">{thumbs}</div>
{('<p class="note">Refusées : ' + '; '.join(f'{E(a)} ({E(b)})' for a, b in c['rejected']) + '</p>') if c['rejected'] else ''}</section>
</main></body></html>"""
    p = run_dir / "rapport.html"
    p.write_text(html, encoding="utf-8")
    return p


# ------------------------------------------------------------------------------------------------------ cli
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m cameraeol.realcam", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("target", help="affiche la mire en plein écran")
    w = sub.add_parser("webcam", help="capture guidée puis calibration")
    w.add_argument("--index", type=int, default=0)
    w.add_argument("--square-mm", type=float, help="une case à la règle ; par défaut, taille lue dans l'écran")
    w.add_argument("--n", type=int, default=24)
    w.add_argument("--out", default="runs/webcam")
    w.add_argument("--name", default="webcam")
    ph = sub.add_parser("photos", help="calibration à partir de photos (téléphone)")
    ph.add_argument("folder")
    ph.add_argument("--square-mm", type=float, help="une case à la règle ; par défaut, taille lue dans l'écran")
    ph.add_argument("--out")
    ph.add_argument("--name", default="téléphone")
    me = sub.add_parser("measure", help="mesure d'un objet posé sur le plan de la mire")
    me.add_argument("run_dir")
    me.add_argument("photo")
    me.add_argument("--points", type=int, choices=(2, 4), default=2, help="2 = longueur, 4 = rectangle")
    me.add_argument("--ref-mm", type=float, help="la même longueur mesurée à la règle")
    me.add_argument("--name", default="objet")
    me.add_argument("--offset-mm", type=float, default=0.0, help="épaisseur de l'objet au-dessus de la mire")
    a = ap.parse_args(argv)
    cv2.setNumThreads(4)
    if a.cmd == "target":
        show_target()
    elif a.cmd == "webcam":
        out, square_mm = Path(a.out), _square_mm(a.square_mm)
        cap_dir = capture_webcam(a.index, out / "captures", screen_board(square_mm), a.n)
        r = calibrate_folder(cap_dir, square_mm, out / "calib", a.name)
        print(f"Rapport : {(r / 'rapport.html').resolve()}")
    elif a.cmd == "photos":
        r = calibrate_folder(Path(a.folder), _square_mm(a.square_mm, next(
            (f for f in (Path(a.folder).parent / SCALE_FILE.name, SCALE_FILE) if f.exists()), None)), Path(a.out) if a.out else None, a.name)
        print(f"Rapport : {(r / 'rapport.html').resolve()}")
    elif a.cmd == "measure":
        res = measure_object(Path(a.run_dir), Path(a.photo), a.points, a.ref_mm, a.name, plane_offset_mm=a.offset_mm)
        line = f"{a.name} : " + " x ".join(f"{x:.1f}" for x in res["measured_mm"]) + " mm"
        if a.ref_mm:
            line += f" (règle {a.ref_mm:.1f} mm, écart {res['error_mm']:+.2f} mm)"
        print(line)


if __name__ == "__main__":
    main()
