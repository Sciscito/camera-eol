"""Lot dashboard: one HTML file, no external dependency, opens offline from the run folder.

Images stay next to it (units/<serial>/...), so the page is light and every pixel shown is a file
an auditor can open on its own.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .camera import Intrinsics
from .runner import load_records
from .sim import DEFECTS

ASSETS = Path(__file__).parent / "report_assets"


def _flat_visual(flat_png: Path, out_jpg: Path) -> None:
    """Flat field normalised by its own low-frequency shading, contrast x8: dust and hot pixels pop out."""
    f = cv2.imread(str(flat_png), cv2.IMREAD_GRAYSCALE)
    if f is None:
        return
    H, W = f.shape
    small = cv2.resize(f, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    shade = cv2.resize(cv2.GaussianBlur(cv2.medianBlur(small, 15).astype(np.float32), (0, 0), 6), (W, H))
    ratio = cv2.GaussianBlur(f.astype(np.float32), (0, 0), 0.8) / np.maximum(shade, 1)
    vis = np.clip(128 + (ratio - 1.0) * 128 * 8, 0, 255).astype(np.uint8)
    vis = cv2.resize(vis, (640, 400), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_jpg), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])


def _distortion_field(intr: dict) -> list:
    i = Intrinsics.from_dict(intr)
    xs = np.linspace(40, i.width - 40, 16)
    ys = np.linspace(40, i.height - 40, 10)
    P = np.array([(x, y) for y in ys for x in xs])
    d = i.distortion_shift(P)
    return [[round(float(x), 1), round(float(y), 1), round(float(dx), 2), round(float(dy), 2)]
            for (x, y), (dx, dy) in zip(P, d)]


def build_report(out: Path, single_file: Path | None = None) -> Path:
    """Write out/index.html (images next to it). With single_file, write one self-contained page instead:
    every image inlined, openable anywhere without the lot folder."""
    out = Path(out)
    lot = json.loads((out / "lot.json").read_text(encoding="utf-8"))
    records = load_records(out) if lot.get("units") else []
    verif_path = out / "verification.json"
    verif = json.loads(verif_path.read_text(encoding="utf-8")) if verif_path.exists() else None
    rep_path = out / "repeatability.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else None
    truth_rows = {r["serial"]: r for r in verif["rows"]} if verif else {}

    units = []
    for r in records:
        s = r["serial"]
        udir = out / "units" / s
        hero_png = udir / "hero.png"
        if hero_png.exists() and not (udir / "hero.jpg").exists():
            img = cv2.imread(str(hero_png), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(str(udir / "hero.jpg"), cv2.resize(img, (960, 600), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 86])
        if (udir / "flat.png").exists() and not (udir / "flat_norm.jpg").exists():
            _flat_visual(udir / "flat.png", udir / "flat_norm.jpg")
        cal = r["calibration"]
        hero = None
        views_rms = []
        if cal:
            for pv in cal["per_view"]:
                views_rms.append({"label": pv["label"], "rms": pv["rms"], "holdout": pv["holdout"]})
                if pv["label"] == "region-00":
                    hero = pv["residuals"]
        u = {
            "serial": s, "verdict": r["verdict"], "failures": r["failures"], "checks": r["checks"],
            "cycle": r["cycle_time_s"], "compute": r["compute_s"],
            "intr": cal["intrinsics"] if cal else None, "sigma": cal["sigma"] if cal else None,
            "rms": cal["rms_px"] if cal else None, "holdout": cal["holdout_rms_px"] if cal else None,
            "coverage": cal["coverage"] if cal else None, "grid": cal["coverage_grid"] if cal else None,
            "dropped": cal["dropped_views"] if cal else [],
            "sharp": r["sharpness"], "flat": {k: r["flat"][k] for k in ("relative_illumination", "blemishes",
                                                                         "hot_pixels", "hot_pixel_list")},
            "views": [{"label": v["label"], "holdout": v["holdout"], "accepted": v["accepted"],
                       "attempts": [{"file": a["file"], "ok": a["ok"], "reasons": a["reasons"],
                                     "corners": a["corners"]} for a in v["attempts"]]} for v in r["views"]],
            "views_rms": views_rms, "hero": hero, "hero_img": f"units/{s}/hero.jpg" if hero_png.exists() else None,
            "flat_img": f"units/{s}/flat_norm.jpg", "events": r["events"], "files": r["files"],
            "cert_sha": r.get("certificate_sha256", ""),
            "dfield": _distortion_field(cal["intrinsics"]) if cal else None,
        }
        if s in truth_rows:
            t = truth_rows[s]
            u["truth"] = {"defects": [{"type": d["type"], "label": DEFECTS[d["type"]]["label"], "detail": d["detail"]}
                                      for d in t["truth_defects"]],
                          "outcome": t["outcome"], "expected": t["expected"], "err": t["param_error"],
                          "bench": t["bench_events"]}
        units.append(u)

    from .codemap import GROUPS, boundary_violations, module_info
    code = [{"group": title, "files": [{"file": f"cameraeol/{m}.py", "role": role,
                                        "lines": module_info(m)["lines"], "imports": module_info(m)["imports"]}
                                       for m, role in mods if (Path(__file__).parent / f"{m}.py").exists()]}
            for title, mods in GROUPS]
    sab_path = Path(__file__).resolve().parent.parent / "runs" / "_station" / "sabotage.json"
    sabotage = json.loads(sab_path.read_text(encoding="utf-8")) if sab_path.exists() else None
    data = {"lot": {k: v for k, v in lot.items() if k not in ("units",)}, "units": units,
            "code": {"groups": code, "violations": boundary_violations()}, "sabotage": sabotage,
            "verification": {k: verif[k] for k in ("truth_sealed_ok", "truth_sha256", "confusion", "accuracy",
                                                   "bench_events")} if verif else None,
            "repeatability": rep, "defects": DEFECTS}
    if single_file:
        _inline_images(out, units)
    html = (ASSETS / "template.html").read_text(encoding="utf-8")
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    js = (ASSETS / "app.js").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("/*__CSS__*/", css).replace("/*__DATA__*/", f"window.EOL={payload};").replace("/*__JS__*/", js)
    _write_csv(out / "lot.csv", records)
    path = Path(single_file) if single_file else out / "index.html"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(path)
    return path


CSV_PARAMS = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2")


def _write_csv(path: Path, records: list[dict]) -> None:
    """One line per module, for a traceability system or a spreadsheet: verdict, causes, parameters with their
    1-sigma uncertainty, the measured quality figures and the certificate fingerprint."""
    import csv
    cols = (["serial", "verdict", "failures", "timestamp", "software", "cycle_s"]
            + [p for q in CSV_PARAMS for p in (q, q + "_sigma")]
            + ["reproj_rms_px", "holdout_rms_px", "coverage", "edge_width_px", "blemishes", "hot_pixels",
               "certificate_sha256"])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in records:
            cal = r.get("calibration") or {}
            i, sg = cal.get("intrinsics", {}), cal.get("sigma", {})
            w.writerow([r["serial"], r["verdict"], " ".join(r["failures"]), r.get("timestamp", ""),
                        r.get("software", ""), r.get("cycle_time_s", "")]
                       + [x for q in CSV_PARAMS for x in (i.get(q, ""), sg.get(q, ""))]
                       + [cal.get("rms_px", ""), cal.get("holdout_rms_px", ""), cal.get("coverage", ""),
                          (r.get("sharpness") or {}).get("edge_width_px", ""), len(r["flat"]["blemishes"]),
                          r["flat"]["hot_pixels"], r.get("certificate_sha256", "")])

def _inline_images(out: Path, units: list[dict]) -> None:
    """Replace every image path of the dashboard by a data URI (JPEG files only, they are small)."""
    import base64

    def uri(rel: str) -> str:
        f = out / rel
        return "data:image/jpeg;base64," + base64.b64encode(f.read_bytes()).decode() if f.exists() else rel

    for u in units:
        base = f"units/{u['serial']}/"
        for k in ("hero_img", "flat_img"):
            if u.get(k):
                u[k] = uri(u[k])
        for v in u["views"]:
            for a in v["attempts"]:
                a["file"] = uri(a["file"] if a["file"].startswith("units/") else base + a["file"])
        u["files"] = {}            # calibration files stay in the lot folder
