"""Export the robot-cell results for docs/cellule.html: docs/media/cell.js (window.CELL) and the overlay image.

    python tools/export_cell.py            # runs the dry run first if runs/dryrun/dryrun.json is missing

Every number on the page comes from here: the dry run (cameraeol.dryrun), the plan check and the
camera-IMU excitation check on the measured cell. The overlay shows one commissioning view of the
reference module: where the target really is (detected corners), where the CAD predicts it, where the
measured cell predicts it, for the same robot joint angles.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cameraeol import ur5e  # noqa: E402
from cameraeol.board import Board  # noqa: E402
from cameraeol.camera import Intrinsics  # noqa: E402
from cameraeol.cell import CellGeometry, check_plan, choose_excitation, excitation_trajectory  # noqa: E402
from cameraeol.config import load_product  # noqa: E402
from cameraeol.handeye import commissioning_views  # noqa: E402
from cameraeol.poses import calibration_plan  # noqa: E402
from cameraeol.render import Exposure, Optics, RayCache, TexturePyramid, expose, render_target, shading_map, Disturbance  # noqa: E402

RUN = ROOT / "runs" / "dryrun"
MEDIA = ROOT / "docs" / "media"


def main() -> None:
    if not (RUN / "dryrun.json").exists():
        from cameraeol.dryrun import run
        run(RUN)
    d = json.loads((RUN / "dryrun.json").read_text(encoding="utf-8"))
    prod = load_product("cam-nav-a")
    board = Board(prod.board)
    g = d["geometry"]
    X_cad, Z_cad, X_true, Z_true = (np.array(g[k]) for k in ("X_cad", "Z_cad", "X_true", "Z_true"))
    meas = CellGeometry.from_handeye(RUN / "handeye.json")
    cad = CellGeometry.demo(prod.board.width_m, prod.board.height_m)
    plan = calibration_plan(prod.nominal, prod.board, prod.plan_kind)

    # ---------------------------------------------------------------- overlay: one commissioning view
    views = commissioning_views(plan)
    he_checks = check_plan(cad, views)
    intr = Intrinsics.from_dict(g["reference_intrinsics"])
    # CAD prediction error over every commissioning view (projection only, no rendering)
    spread = []
    for v, c in zip(views, he_checks):
        Fv = ur5e.fk(np.array(c.q))
        pts = []
        for X, Z in ((X_true, Z_true), (X_cad, Z_cad)):
            T = np.linalg.inv(X) @ np.linalg.inv(Fv) @ Z
            pts.append(intr.project((T[:3, :3] @ board.corners_3d.T).T + T[:3, 3]))
        spread.append(float(np.sqrt(((pts[0] - pts[1]) ** 2).sum(1).mean())))

    # among the views where the target fills the middle of the image, the one the CAD gets most wrong
    central = [i for i, v in enumerate(views) if "tilt" in v.label]
    pick = max(central, key=lambda i: spread[i])
    q = np.array(he_checks[pick].q)
    F = ur5e.fk(q)
    rng = np.random.default_rng(3)
    T_true = np.linalg.inv(X_true) @ np.linalg.inv(F) @ Z_true
    tex, ppm = board.texture()
    img = expose(render_target(RayCache(intr), T_true[:3, :3], T_true[:3, 3], TexturePyramid(tex, ppm, prod.board.margin_m)),
                 intr, Optics(0.55, 0.33, [], None), Exposure(), Disturbance(), rng, shading_map(intr, 0.33))
    ids, det = board.detect(img)
    det = det.reshape(-1, 2)

    def predict(X, Z):
        T = np.linalg.inv(X) @ np.linalg.inv(F) @ Z
        P = (T[:3, :3] @ board.corners_3d[ids].T).T + T[:3, 3]
        return intr.project(P)

    p_cad, p_meas = predict(X_cad, Z_cad), predict(meas.T_flange_cam, meas.T_base_board)
    MEDIA.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(MEDIA / "cell-overlay.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    err = lambda p: float(np.sqrt(((p - det) ** 2).sum(1).mean()))
    overlay = {"label": views[pick].label, "w": intr.width, "h": intr.height,
               "detected": det.round(2).tolist(), "cad": p_cad.round(2).tolist(), "measured": p_meas.round(3).tolist(),
               "err_cad_px": round(err(p_cad), 2), "err_measured_px": round(err(p_meas), 3), "corners": int(len(ids)),
               "cad_err_all_px": [round(min(spread), 1), round(float(np.median(spread)), 1), round(max(spread), 1)]}

    # ---------------------------------------------------------------- robot plan and camera-IMU excitation
    checks = check_plan(meas, plan)
    i01 = next(i for i, p in enumerate(plan) if p.label == "region-01")
    refused = excitation_trajectory(meas, plan[i01], checks[i01].q)
    centre, tr = choose_excitation(meas, plan, checks)
    qs = tr["q"][::20]                                    # 25 Hz for the chart
    exc = {"refused": {"label": "region-01", "peak": refused["peak_joint_speed"], "problems": refused["problems"]},
           "centre": centre.label, "peak": tr["peak_joint_speed"], "limit": round(0.8 * ur5e.JOINT_SPEED_MAX, 3),
           "wrist_min": tr["wrist_min"], "duration_s": tr["duration_s"],
           "q_deg": np.degrees(qs).round(2).tolist(), "hz": 25}
    # the production plan as the dry run executed it: optimised visiting order, 180° equivalents marked
    rows = [{"label": c["label"], "q_deg": np.degrees(c["q"]).round(1).tolist(), "bench_cm": round(c["lowest_m"] * 100, 1),
             "path_cm": round(c["path_lowest_m"] * 100, 1), "wrist": c["wrist"], "jump_deg": round(float(np.degrees(c["jump_rad"]))),
             "flipped": c["flipped"], "move_s": c["move_s"], "ok": c["ok"]} for c in d["plan_check"]]

    from cameraeol.codemap import GROUPS, module_info
    code = [{"group": title, "files": [{"file": module_info(m)["file"], "lines": module_info(m)["lines"], "role": role}
                                       for m, role in mods]} for title, mods in GROUPS]
    bpath = ROOT / "runs" / "budget.json"
    if not bpath.exists():
        from cameraeol.budget import run as run_budget
        run_budget(prod, 16, bpath)
    budget = json.loads(bpath.read_text(encoding="utf-8"))
    cell = {"budget": budget, "code": code, "commissioning": d["commissioning"], "production": d["production"], "plan": rows, "cycle": d["cycle"], "excitation": exc,
            "overlay": overlay, "he_views": len(views)}
    js = "window.CELL = " + json.dumps(cell, ensure_ascii=False, separators=(",", ":"), default=float) + ";\n"
    tmp = MEDIA / "cell.js.tmp"
    tmp.write_text(js, encoding="utf-8")
    tmp.replace(MEDIA / "cell.js")
    print(f"overlay {overlay['label']}: CAO {overlay['err_cad_px']} px, mesurée {overlay['err_measured_px']} px; "
          f"excitation {exc['centre']} {exc['peak']} rad/s (refusée region-01 {exc['refused']['peak']}); "
          f"cell.js {len(js) // 1024} Ko")


if __name__ == "__main__":
    main()
