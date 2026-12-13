"""Phone trial from end to end, on one full-screen window: guide the 21 photos, then receive them over Wi-Fi.

    python -m cameraeol.phone

The target is drawn pixel for pixel on the main screen and its scale is read from the monitor (see
`realcam.screen_scale`). Under it, a sketch shows how the target must sit in the photo. At the end, a QR code
opens an upload page served by this computer on the local network only: the photos go through no other service.
Needs Pillow, for the text."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from . import realcam as rc

MAX_BYTES = 60_000_000
INK, MUTED, GREEN, RED = (25, 25, 25), (110, 110, 110), (40, 130, 50), (40, 40, 200)      # BGR


# -------------------------------------------------------------------------------------------------- shots
def shot_plan() -> list[dict]:
    """21 photos. aim: where the target centre falls in the photo (0 to 1). az, el: side the phone stands on (deg)."""
    plan = []
    for y, row in ((0.24, "en haut"), (0.5, "au milieu"), (0.76, "en bas")):
        for x, col in ((0.29, "à gauche"), (0.5, "au centre"), (0.71, "à droite")):
            where = "au centre" if (x, y) == (0.5, 0.5) else f"{row}, {col}"
            plan.append({"aim": (x, y), "az": 0, "el": 0, "title": f"Damier {where} de la photo",
                         "help": "Téléphone bien en face de l'écran."})
    for az, el, side in ((0, 28, "au-dessus"), (0, -28, "en dessous"), (-28, 0, "à gauche"), (28, 0, "à droite"),
                         (-21, 19, "en haut à gauche"), (21, 19, "en haut à droite"),
                         (-21, -19, "en bas à gauche"), (21, -19, "en bas à droite")):
        plan.append({"aim": (0.5, 0.5), "az": az, "el": el, "title": f"Téléphone décalé {side}",
                     "help": "Vise le centre du damier, en biais."})
    for x, y, az, el, corner in ((0.31, 0.27, -14, 14, "en haut à gauche"), (0.69, 0.27, 14, 14, "en haut à droite"),
                                 (0.31, 0.73, -14, -14, "en bas à gauche"), (0.69, 0.73, 14, -14, "en bas à droite")):
        plan.append({"aim": (x, y), "az": az, "el": el, "title": f"Damier dans le coin {corner} de la photo",
                     "help": f"Téléphone un peu décalé {corner}, un peu en biais."})
    return plan


def sketch(shot: dict, height: int) -> np.ndarray:
    """The photo to take: a 4:3 frame and the outline of the target (plain, so that it is never detected)."""
    W, H = int(height * 4 / 3), height
    az, el = np.radians([shot["az"], shot["el"]])
    half = np.array([7.0, 4.0]) / 14.0                          # target width = 1
    C = 1.39 * np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])     # x right, y up, z out
    z = -C / np.linalg.norm(C)
    x = np.cross(z, [0, 1, 0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)                                          # image axes: x right, y down

    def px(u, v):
        d = np.array([u, v, 0.0]) - C
        f = 0.693 * W                                           # 24 mm equivalent
        return (np.array([f * (d @ x) / (d @ z) + shot["aim"][0] * W, f * (d @ y) / (d @ z) + shot["aim"][1] * H]) * 16)

    img = np.full((H, W, 3), 232, np.uint8)
    quad = np.array([px(a * half[0], b * half[1]) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
    cv2.fillPoly(img, [np.round(quad).astype(np.int32)], (205, 150, 60), cv2.LINE_AA, 4)
    for t in np.linspace(-1, 1, 8)[1:-1]:
        a, b = px(t * half[0], half[1]), px(t * half[0], -half[1])
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (235, 205, 150), 1, cv2.LINE_AA, 4)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (90, 90, 90), 2)
    return img


# ------------------------------------------------------------------------------------------------- drawing
def _text(img: np.ndarray, lines: list[tuple]) -> np.ndarray:
    """lines: (text, x, y, size, BGR colour, bold)."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(im)
    for s, x, y, size, col, bold in lines:
        font = None
        for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
            try:
                font = ImageFont.truetype(name, int(size))
                break
            except OSError:
                continue
        d.text((int(x), int(y)), s, font=font or ImageFont.load_default(int(size)), fill=tuple(col[::-1]))
    return np.array(im)[:, :, ::-1].copy()


def intro_page(w: int, h: int, scale: dict | None) -> np.ndarray:
    u = h / 1000
    x = int(0.12 * w)
    rows = [("Essai avec l'iPhone", 60, INK, True),
            ("21 photos du damier, environ 5 minutes.", 32, MUTED, False), ("", 22, INK, False),
            ("1.  Appareil photo normal, zoom ×1, sans flash.", 34, INK, False),
            ("2.  iPhone couché (à l'horizontale), toujours dans le même sens.", 34, INK, False),
            ("3.  Reste à 40 cm de l'écran environ. Jamais plus près que 30 cm.", 34, INK, False),
            ("4.  Appuie longtemps sur le damier : « Verrouillage AE/AF » doit s'afficher.", 34, INK, False),
            ("5.  Pas de lampe ni de fenêtre qui se reflète dans l'écran.", 34, INK, False), ("", 22, INK, False),
            ("Un petit dessin sous le damier montre la photo à prendre.", 34, INK, False),
            ("Le damier peut être un peu coupé, ce n'est pas grave.", 34, INK, False), ("", 22, INK, False),
            ("ESPACE  commencer          E  photos déjà prises, les envoyer          ÉCHAP  quitter", 30, GREEN, True)]
    if scale is None:
        rows.append(("Taille de l'écran inconnue : il faudra mesurer une case à la règle (docs/ESSAI-WEBCAM.md).", 30, RED, True))
    lines, y = [], 0.09 * h
    for s, size, col, bold in rows:
        lines.append((s, x, y, size * u, col, bold))
        y += size * u * 1.65
    return _text(np.full((h, w, 3), 255, np.uint8), lines)


def shot_page(w: int, h: int, k: int, plan: list[dict]) -> np.ndarray:
    canvas, x0, yb = rc._target_canvas(w, h)
    band = h - yb
    th = int(band * 0.86)
    s = sketch(plan[k], th)
    y = yb + (band - th) // 2 + int(band * 0.04)
    canvas[y:y + th, x0:x0 + s.shape[1]] = s[:h - y]
    tx = x0 + s.shape[1] + int(band * 0.25)
    return _text(canvas, [
        (f"{k + 1} / {len(plan)}   {plan[k]['title']}", tx, yb + band * 0.13, band * 0.27, INK, True),
        (plan[k]["help"] + "  Prends la photo, puis ESPACE.   (Retour : flèche effacer)", tx, yb + band * 0.53,
         band * 0.19, MUTED, False)])


def send_page(w: int, h: int, url: str, box: "Inbox", n: int) -> np.ndarray:
    u = h / 1000
    img = np.full((h, w, 3), 255, np.uint8)
    qr = cv2.QRCodeEncoder.create().encode(url)
    m = int(0.56 * h) // qr.shape[0]
    qr = cv2.resize(qr, None, fx=m, fy=m, interpolation=cv2.INTER_NEAREST)
    x0, y0 = int(0.07 * w), (h - qr.shape[0]) // 2
    img[y0:y0 + qr.shape[0], x0:x0 + qr.shape[1]] = qr[:, :, None]
    x, good, bad = x0 + qr.shape[1] + int(0.05 * w), box.good(), box.bad()
    done = len(good) >= n
    rows = [("Envoie les photos au PC", 54, INK, True), ("", 10, INK, False),
            ("1.  iPhone sur le même Wi-Fi que ce PC.", 32, INK, False),
            ("2.  Scanne ce code avec l'appareil photo, ouvre la page.", 32, INK, False),
            ("3.  Choisis les photos du damier, puis attends la fin.", 32, INK, False), ("", 16, INK, False),
            (f"{len(good)} / {n} photos bonnes", 60, GREEN if done else INK, True)]
    rows += [(f"À refaire : {name} ({why})", 26, RED, False) for name, why in bad[-4:]]
    rows += [("", 10, INK, False), ("C'est bon. ÉCHAP pour fermer." if done else
                                    "Si la page ne s'ouvre pas : copier les photos sur le PC par câble.",
                                    30 if done else 24, GREEN if done else MUTED, done)]
    lines, y = [], 0.2 * h
    for s, size, col, bold in rows:
        lines.append((s, x, y, size * u, col, bold))
        y += size * u * 1.6
    return _text(img, lines)


# ------------------------------------------------------------------------------------------------- receive
class Inbox:
    """Photos received from the phone, kept byte for byte; each one is checked at once."""

    def __init__(self, root: Path, scale: dict | None):
        self.root, self.scale, self.lock = Path(root), scale, threading.Lock()
        self.seen: dict[str, tuple[str, str | None]] = {}       # sha256 -> (name, reason of refusal)
        self.board, self.size = rc.screen_board(), None

    def good(self) -> list[str]:
        return [n for n, why in list(self.seen.values()) if why is None]

    def bad(self) -> list[tuple[str, str]]:
        return [(n, why) for n, why in list(self.seen.values()) if why]

    def add(self, data: bytes) -> tuple[str, str | None]:
        with self.lock:
            key = hashlib.sha256(data).hexdigest()
            if key in self.seen:
                return self.seen[key]
            name = f"photo_{len(self.seen) + 1:02d}.jpg"
            if data[:3] != b"\xff\xd8\xff":
                why = "pas un JPEG"
            else:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), rc.READ_GRAY)
                why = self._check(img)
                photos = self.root / ("photos" if why is None else "refusees")
                photos.mkdir(parents=True, exist_ok=True)
                if self.scale:
                    (self.root / rc.SCALE_FILE.name).write_text(json.dumps(self.scale, indent=1), encoding="utf-8")
                tmp = photos / (name + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(photos / name)
            self.seen[key] = (name, why)
            return name, why

    def _check(self, img: np.ndarray | None) -> str | None:
        if img is None:
            return "illisible"
        size = (img.shape[1], img.shape[0])
        if self.size and size != self.size:
            return f"taille {size[0]}x{size[1]} différente des autres"
        ids, _ = self.board.detect(img)
        if len(ids) < 12:
            return "damier pas assez visible"
        self.size = size
        return None


PAGE = """<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Photos du damier</title><style>body{font:18px/1.5 -apple-system,system-ui,sans-serif;margin:0;padding:28px 22px;color:#191919}
h1{font-size:26px;margin:0 0 8px}label{display:block;margin:26px 0;padding:20px;border-radius:14px;background:#1f6f4a;color:#fff;text-align:center;font-weight:600;font-size:20px}
input{display:none}#s{font-size:20px;font-weight:600}li{color:#b3261e}</style>
<h1>Photos du damier</h1><p>Choisis toutes les photos d'un coup. Garde cette page ouverte jusqu'à la fin.</p>
<label>Choisir les photos<input id="f" type="file" accept="image/jpeg" multiple></label><p id="s"></p><ul id="e"></ul>
<script>const f=document.getElementById('f'),s=document.getElementById('s'),e=document.getElementById('e');
f.onchange=async()=>{const L=[...f.files];let ok=0;e.innerHTML='';for(let i=0;i<L.length;i++){s.textContent='Envoi '+(i+1)+' / '+L.length+'…';
let m='envoi coupé, recommence';try{const r=await fetch(location.pathname,{method:'POST',body:L[i]});const j=await r.json();m=j.why}catch(x){}
if(m){const li=document.createElement('li');li.textContent='Photo '+(i+1)+' : '+m;e.append(li)}else ok++}
s.textContent=ok+' / '+L.length+' photos bonnes. Regarde le PC.';f.value=''}</script></html>"""


def serve(box: Inbox, host: str, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    path = "/" + secrets.token_urlsafe(9)                       # only who sees the QR code can reach the page

    class Handler(BaseHTTPRequestHandler):
        timeout = 120

        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, kind: str):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            ok = self.path == path
            self._send(200 if ok else 404, PAGE.encode() if ok else b"", "text/html; charset=utf-8")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_BYTES:
                self.close_connection = True
                return self._send(413, b"", "text/plain")
            data = self.rfile.read(n)                           # read in full even if refused, else the reply is lost
            if self.path != path:
                return self._send(404, b"", "text/plain")
            if len(data) != n:
                return                                          # cut on the way: the page reports it
            name, why = box.add(data)
            self._send(200, json.dumps({"name": name, "why": why}).encode(), "application/json")

    srv = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://{host}:{srv.server_port}{path}"


def lan_address() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))                             # UDP connect sends nothing: it only picks the interface
        return s.getsockname()[0]


# ---------------------------------------------------------------------------------------------------- run
def run(root: Path, host: str | None = None) -> Path:
    scale, (w, h) = rc.screen_scale(), rc._screen_size()
    plan, box = shot_plan(), Inbox(root, scale)
    srv, url = serve(box, host or lan_address())
    page, last, state = -1, None, None                          # -1: intro, 0..20: photos, 21: upload
    img = None
    try:
        while True:
            state = (page, len(box.seen), w, h)
            if state != last:
                img = (intro_page(w, h, scale) if page < 0 else shot_page(w, h, page, plan) if page < len(plan)
                       else send_page(w, h, url, box, len(plan)))
                last = state
                rc._fullscreen(img)
            key = cv2.waitKey(40) & 0xFF
            if cv2.getWindowProperty(rc.WIN, cv2.WND_PROP_VISIBLE) < 1 or key == 27:
                break
            rect = cv2.getWindowImageRect(rc.WIN)
            if (rect[2], rect[3]) != (w, h) and min(rect[2:]) > 400:
                # Whatever the window really measures, the target is drawn at that size, one image pixel per screen pixel.
                w, h = int(rect[2]), int(rect[3])
                if scale:
                    sq = rc._square_px(w, h)
                    scale.update(square_mm=round(sq * scale["pitch_mm"], 4), square_px=sq)
                continue
            if key in (ord(" "), 13):
                page = min(page + 1, len(plan))
            elif key == 8:
                page = max(page - 1, -1)
            elif key in (ord("e"), ord("E")):
                page = len(plan)
    finally:
        srv.shutdown()
        cv2.destroyAllWindows()
    return root


def main() -> None:
    cv2.setNumThreads(4)
    root = run(Path("runs/telephone") / dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    if (root / "photos").exists():
        print(f"Photos reçues : {(root / 'photos').resolve()}")
        print(f"Calcul : python -m cameraeol.realcam photos {(root / 'photos').as_posix()}")


if __name__ == "__main__":
    main()
