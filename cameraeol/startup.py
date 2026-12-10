"""Shift start (prise de poste): nothing is measured before the station has proven it can measure.

What a real end-of-line station does at the start of every shift, in this order:
  1. environment     the libraries the measurement depends on are present, at known versions
  2. software        the code running is the released code: version, commit, no local change
  3. configuration   the product limits load, are self-consistent, and their fingerprint is recorded
  4. self-test       one synthetic image with a known answer goes through the real detection code:
                     the corners found must land within 0.10 px of where they are
  5. golden sample   the reference module is measured; if it drifts, the bench is wrong, not the parts

The record is written to runs/_station/shift.json. `lot` refuses to start without a passed record less
than SHIFT_HOURS old, for the same code and the same limits: change one line of code or one limit and
the shift must be started again.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .config import PRODUCTS, ROOT, Product

STATION_DIR = ROOT / "runs" / "_station"
SHIFT_FILE = STATION_DIR / "shift.json"
SHIFT_HOURS = 12
PKG = Path(__file__).parent


# ------------------------------------------------------------------------------------------------ helpers
def code_fingerprint() -> tuple[str, list[str]]:
    """sha256 over every source file of the package and every product file, in a fixed order."""
    files = sorted([*PKG.rglob("*.py"), *PKG.glob("report_assets/*"), *PRODUCTS.glob("*.toml")])
    h = hashlib.sha256()
    names = []
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        names.append(rel)
        h.update(rel.encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest(), names


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=8, cwd=ROOT)
        return r.stdout.rstrip() if r.returncode == 0 else None  # rstrip: porcelain lines start with a space
    except Exception:
        return None


def local_changes() -> list[str] | None:
    """Files of the station changed since the last commit (None if git is not available)."""
    out = _git("status", "--porcelain", "--", "cameraeol", "config")
    if out is None:
        return None
    return [Path(ln[3:].strip('"')).name for ln in out.splitlines() if ln.strip()]


class Step:
    def __init__(self, code: str, title: str):
        self.code, self.title, self.ok, self.lines, self.data, self.warn = code, title, True, [], {}, False

    def line(self, ok: bool | None, text: str) -> None:
        self.lines.append((ok, text))
        if ok is False:
            self.ok = False

    def to_dict(self) -> dict:
        return {"code": self.code, "title": self.title, "ok": self.ok, "warn": self.warn,
                "lines": [{"ok": o, "text": t} for o, t in self.lines], "data": self.data}


# ------------------------------------------------------------------------------------------------ steps
def step_environment() -> Step:
    s = Step("ENV", "Environnement")
    v = sys.version_info
    s.line(v >= (3, 11), f"Python {platform.python_version()} (>= 3.11)")
    s.line(True, f"numpy {np.__version__}")
    try:
        import cv2
        ver = tuple(int(x) for x in cv2.__version__.split(".")[:2])
        s.line(ver >= (4, 8), f"OpenCV {cv2.__version__} (>= 4.8)")
        s.line(hasattr(cv2, "aruco") and hasattr(cv2.aruco, "CharucoDetector"), "détecteur ChArUco disponible")
        s.data["opencv"] = cv2.__version__
    except ImportError:
        s.line(False, "OpenCV absent : pip install -r requirements.txt")
    s.line(True, f"{os.cpu_count()} processeurs, {platform.system()} {platform.release()}")
    s.data.update(python=platform.python_version(), numpy=np.__version__)
    return s


def step_software(dev: bool) -> Step:
    s = Step("SOFT", "Logiciel")
    fp, files = code_fingerprint()
    commit = _git("rev-parse", "--short", "HEAD")
    changes = local_changes()
    s.data.update(version=__version__, commit=commit, code_sha256=fp, files=len(files), changes=changes or [])
    s.line(True, f"version {__version__}, commit {commit or 'inconnu'}")
    s.line(True, f"empreinte du code {fp[:16]} ({len(files)} fichiers)")
    s.data["verified"] = changes is not None and not changes
    if changes is None:
        s.warn = True
        s.line(None, "git absent : impossible de prouver que ce code est celui d'un commit ; l'empreinte est enregistrée")
    elif changes:
        msg = f"{len(changes)} fichier(s) modifié(s) depuis le commit : {', '.join(changes[:4])}" + (" (...)" if len(changes) > 4 else "")
        if dev:
            s.warn = True
            s.line(None, msg + " (mode --dev : accepté et tracé)")
        else:
            s.line(False, msg + ". En production la station refuse un code non publié ; --dev pour l'accepter en le traçant.")
    else:
        s.line(True, "aucune modification locale : le code qui tourne est celui du commit")
    return s


def step_configuration(product: Product) -> Step:
    s = Step("CONF", "Configuration produit")
    L, n = product.limits, product.nominal
    s.data.update(product=product.id, limits_sha256=product.sha256)
    s.line(True, f"{product.id} : {product.description}")
    s.line(True, f"limites sha256 {product.sha256[:16]}")
    checks = [
        (L["k1_min"] < n.k1 < L["k1_max"], f"k1 nominal {n.k1} dans [{L['k1_min']} ; {L['k1_max']}]"),
        (L["k2_min"] < n.k2 < L["k2_max"], f"k2 nominal {n.k2} dans [{L['k2_min']} ; {L['k2_max']}]"),
        (L["holdout_rms_max_px"] >= L["reproj_rms_max_px"], "limite de validation >= limite de reprojection"),
        (0 < L["coverage_min"] <= 1, f"couverture minimale {L['coverage_min']}"),
        (L["min_views"] >= 10, f"au moins {L['min_views']} vues exigées"),
    ]
    for ok, t in checks:
        s.line(ok, t)
    spec = product.board
    s.line(True, f"mire {spec.target_id} : {spec.squares_x}x{spec.squares_y} cases de {spec.square_m * 1000:.1f} mm, "
                 f"empreinte {spec.fingerprint()[:12]}")
    return s


def step_selftest(product: Product) -> Step:
    """Known answer test: render one view with known geometry, detect with the production code, compare."""
    from .board import Board
    from .poses import calibration_plan
    from .render import Exposure, Optics, RayCache, TexturePyramid, expose, render_target
    s = Step("SELF", "Autotest de la chaîne de mesure")
    t0 = time.perf_counter()
    intr = product.nominal
    board = Board(product.board)
    tex, ppm = board.texture()
    pyr = TexturePyramid(tex, ppm, product.board.margin_m)
    rays = RayCache(intr)
    plan = calibration_plan(intr, product.board, product.plan_kind)
    errs, n_corners = [], 0
    for pose in (plan[0], plan[len(plan) // 2]):
        img = expose(render_target(rays, pose.R(), pose.t(), pyr), intr, Optics(), Exposure(), None,
                     np.random.default_rng(7))
        ids, c = board.detect(img)
        if len(ids) == 0:
            s.line(False, f"vue {pose.label} : aucun coin détecté")
            continue
        P = (pose.R() @ board.corners_3d[ids].T).T + pose.t()
        errs.append(np.linalg.norm(c - intr.project(P), axis=1))
        n_corners += len(ids)
    if errs:
        e = np.concatenate(errs)
        s.data.update(corners=int(n_corners), err_mean_px=float(e.mean()), err_p99_px=float(np.percentile(e, 99)))
        s.line(n_corners >= 100, f"{n_corners} coins détectés sur 2 vues de référence")
        s.line(float(e.mean()) < 0.10, f"erreur moyenne de position {e.mean():.3f} px (< 0.10)")
        s.line(float(np.percentile(e, 99)) < 0.30, f"99e centile {np.percentile(e, 99):.3f} px (< 0.30)")
    s.line(True, f"durée {time.perf_counter() - t0:.1f} s")
    return s


def step_golden(product: Product, out: Path, timestamp: str, software: str) -> Step:
    from .runner import golden_check
    from .sim import BenchFaults
    s = Step("GOLD", "Module étalon")
    g = golden_check(product, out, BenchFaults(), timestamp, software)
    s.data = g
    for d in g.get("deltas", []):
        s.line(d["ok"], f"{d['param']:3s} écart {d['delta']:+.4f} (limite ±{d['limit']})")
    s.line(g["ok"], f"{g.get('serial', '')} : " + ("dans ses limites de contrôle" if g["ok"] else g["reason"]))
    return s


# ------------------------------------------------------------------------------------------------ driver
def run_shift(product: Product, operator: str = "", dev: bool = False, quick: bool = False,
              echo=print) -> dict:
    from .runner import software_id
    STATION_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    echo(f"PRISE DE POSTE  {now.isoformat()}  produit {product.id}" + (f"  opérateur {operator}" if operator else ""))
    steps = []
    runners = [lambda: step_environment(), lambda: step_software(dev), lambda: step_configuration(product),
               lambda: step_selftest(product)]
    if not quick:
        runners.append(lambda: step_golden(product, STATION_DIR / "golden", now.isoformat(), software_id()))
    for i, r in enumerate(runners, 1):
        st = r()
        steps.append(st)
        echo(f"\n{i}. {st.title} {'OK' if st.ok else 'ÉCHEC'}{' (avec réserve)' if st.warn else ''}")
        for ok, t in st.lines:
            echo(f"   {'[ok]' if ok else '[--]' if ok is None else '[KO]'} {t}")
        if not st.ok:
            echo("\nArrêt : une étape a échoué, la station ne mesurera aucun module.")
            break
    ok = all(st.ok for st in steps) and len(steps) == len(runners) and not quick
    soft = next(st for st in steps if st.code == "SOFT") if len(steps) > 1 else None
    doc = {"ok": ok, "date": now.date().isoformat(), "timestamp": now.isoformat(), "operator": operator,
           "product": product.id, "limits_sha256": product.sha256, "dev": dev, "quick": quick,
           "code_sha256": soft.data["code_sha256"] if soft else None,
           "code_verified": bool(soft and soft.data.get("verified")),
           "software": software_id(), "steps": [st.to_dict() for st in steps]}
    tmp = SHIFT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(SHIFT_FILE)
    echo("\n" + ("POSTE OUVERT : la station peut tester des modules." if ok
                 else "Contrôle rapide terminé, sans étalon : poste NON ouvert." if quick and all(st.ok for st in steps)
                 else "POSTE NON OUVERT.")
         + f"  Enregistrement : {SHIFT_FILE.relative_to(ROOT).as_posix()}")
    return doc


def shift_status(product: Product) -> tuple[bool, str, dict | None]:
    """Is there a valid shift record for this product, today, for this exact code and these limits?"""
    if not SHIFT_FILE.exists():
        return False, "aucune prise de poste", None
    doc = json.loads(SHIFT_FILE.read_text(encoding="utf-8"))
    if not doc.get("ok") or doc.get("quick"):
        return False, "la dernière prise de poste n'a pas ouvert le poste", doc
    age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(doc["timestamp"])).total_seconds() / 3600
    if age_h > SHIFT_HOURS:
        return False, f"prise de poste vieille de {age_h:.0f} h (validité {SHIFT_HOURS} h)", doc
    if doc.get("product") != product.id or doc.get("limits_sha256") != product.sha256:
        return False, "les limites du produit ont changé depuis la prise de poste", doc
    if doc.get("code_sha256") != code_fingerprint()[0]:
        return False, "le code a changé depuis la prise de poste", doc
    return True, f"poste ouvert à {doc['timestamp'][11:16]} UTC" + (" (mode dev)" if doc.get("dev") else ""), doc
