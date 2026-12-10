"""Collect everything the two web pages need into docs/media/ (images, film, one JSON).

    python blender/export_web.py
Inputs: blender/out (stills, film frames or cell.mp4, plan.json, station run PR-0001, camimu.json),
        docs/vitrine (the 50-module demo lot).
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "blender" / "out"
MEDIA = ROOT / "docs" / "media"
UNIT = OUT / "station" / "units" / "PR-0001"


def jpg(src: Path, dst: Path, width: int, q: int = 84):
    im = cv2.imread(str(src), cv2.IMREAD_COLOR)
    h = int(round(im.shape[0] * width / im.shape[1]))
    im = cv2.resize(im, (width, h), interpolation=cv2.INTER_AREA)
    tmp = dst.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), im, [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    tmp.replace(dst)


def r(x, n=4):
    return None if x is None else round(float(x), n)


def main():
    (MEDIA / "frames").mkdir(parents=True, exist_ok=True)
    for k, name in (("wide", "cell-wide"), ("module", "module"), ("tray", "tray")):
        jpg(OUT / f"still_{k}.png", MEDIA / f"{name}.jpg", 1920)
        jpg(OUT / f"still_{k}.png", MEDIA / f"{name}-960.jpg", 960, 80)
    if (OUT / "cell.mp4").exists():
        shutil.copyfile(OUT / "cell.mp4", MEDIA / "cell.mp4")
        jpg(OUT / "film" / "f_0000.jpg", MEDIA / "cell-poster.jpg", 1280, 80)

    plan = json.loads((OUT / "plan.json").read_text())
    fps = plan["fps"]
    segs = [{"type": s["type"], "label": s["label"], "t0": round(s["f0"] / fps, 3), "t1": round((s["f1"] + 1) / fps, 3),
             **({"pose": s["pose_index"], "holdout": s["holdout"]} if "pose_index" in s else {})} for s in plan["segments"]]

    unit = json.loads((UNIT / "unit.json").read_text(encoding="utf-8"))
    z = np.load(UNIT / "corners.npz")
    corners = {}
    for key in z.files:
        if key.endswith("_xy"):
            corners[int(key[1:3])] = np.round(z[key], 1).tolist()
    # frames the station received (full resolution), 640x400 for the page
    frames = {}
    for f in sorted((OUT / "station" / "frames").glob("*.png")):
        jpg(f, MEDIA / "frames" / f"{f.stem}.jpg", 640, 82)
        frames[f.stem] = f"media/frames/{f.stem}.jpg"
    views = []
    for v in unit["views"]:
        atts = []
        for a in v["attempts"]:
            stem = Path(a["file"]).stem
            atts.append({"frame": frames.get(stem), "ok": a["ok"], "reasons": a["reasons"], "corners": a["corners"]})
        views.append({"index": v["index"], "label": v["label"], "holdout": v["holdout"], "accepted": v["accepted"], "attempts": atts})
    cal = unit["calibration"]
    check = json.loads((UNIT / "photoreal_check.json").read_text())
    data = {
        "film": {"src": "media/cell.mp4", "poster": "media/cell-poster.jpg", "seconds": round(plan["n"] / fps, 2),
                 "joint_speed_max_rad_s": r(plan["joint_speed_max_rad_s"], 2)},
        "segments": segs,
        "joints": {"hz": fps / 2, "q": [[round(x, 3) for x in q] for q in plan["q"][::2]]},
        "unit": {"serial": unit["serial"], "verdict": unit["verdict"], "failures": unit["failures"],
                 "events": unit["events"], "checks": unit["checks"], "views": views, "flat": frames.get("flat"),
                 "cycle_time_s": unit["cycle_time_s"], "certificate_sha256": unit["certificate_sha256"],
                 "limits_sha256": unit["limits_sha256"], "files": unit["files"],
                 "calibration": {"intrinsics": {k: r(v, 5) for k, v in cal["intrinsics"].items() if isinstance(v, (int, float))},
                                 "sigma": {k: r(v, 5) for k, v in cal["sigma"].items()}, "rms_px": r(cal["rms_px"]),
                                 "holdout_rms_px": r(cal["holdout_rms_px"]), "coverage": r(cal["coverage"], 3),
                                 "coverage_grid": cal["coverage_grid"], "n_views": cal["n_views"], "n_corners": cal["n_corners"]}},
        "corners": corners,
        "truth_check": check["truth_vs_estimate"],
    }
    if (OUT / "camimu.json").exists():
        data["camimu"] = json.loads((OUT / "camimu.json").read_text())
    lot = json.loads((ROOT / "docs" / "vitrine" / "lot.json").read_text(encoding="utf-8"))
    lot_units = []
    for s in lot["units"]:
        u = json.loads((ROOT / "docs" / "vitrine" / "units" / s / "unit.json").read_text(encoding="utf-8"))
        lot_units.append({"serial": s, "verdict": u["verdict"], "failures": u["failures"], "cycle_s": r(u["cycle_time_s"], 1)})
    data["lot"] = {"units": lot_units, "summary": {k: lot["summary"][k] for k in ("n", "pass", "fail", "first_pass_yield", "cycle_mean_s", "failure_codes")},
                   "truth_sha256": lot.get("truth_sha256")}
    tmp = MEDIA / "station.json.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(MEDIA / "station.json")
    # same data as a script, so the pages also work when opened straight from the disk (file://)
    tmp = MEDIA / "station.js.tmp"
    tmp.write_text("window.STATION=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";", encoding="utf-8")
    tmp.replace(MEDIA / "station.js")
    # static image for the story page: what the module sees, with the corners the station read
    hero = [v for v in views if v["label"] == "region-11"][0]
    im = cv2.imread(str(OUT / "station" / "frames" / Path(hero["attempts"][-1]["frame"]).stem) + ".png", cv2.IMREAD_GRAYSCALE)
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    for x, y in corners.get(hero["index"], []):
        cv2.circle(im, (int(round(x * 4)), int(round(y * 4))), 18, (82, 255, 244), 3, cv2.LINE_AA, shift=2)
    cv2.imwrite(str(MEDIA / "module-view.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 86])
    print("media:", sum(f.stat().st_size for f in MEDIA.rglob("*") if f.is_file()) // 1024, "KiB;",
          len(frames), "frames;", "camimu" in data, "camimu")


if __name__ == "__main__":
    sys.exit(main())
