"""Sabotage: are the tests worth anything?

Each sabotage is a real mistake someone could make in the station code. The tool copies the project to
a temporary folder, plants one mistake, runs the tests there, and expects at least one test to fail.
A sabotage that leaves every test green is a hole in the test suite, and it is reported as such.
The working copy is never modified.

    python tools/sabotage.py                       # all built-in sabotages, about 10 minutes
    python tools/sabotage.py --list                # what each sabotage does
    python tools/sabotage.py --patch mine.toml     # YOUR sabotages only (format below)

The built-in list is written by the same author as the tests, so it proves less than it seems. The real
test is yours: write a mistake you think the tests would miss, in a TOML file, and run it.

    [[sabotage]]
    file = "qc.py"                          # file in cameraeol/
    old  = "pp = float(np.hypot(dx, dy))"   # exact text, must appear once
    new  = "pp = float(np.hypot(dx, 0))"
    what = "the vertical decentre is ignored"
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SABOTAGES = [
    ("qc.py", "pp = float(np.hypot(dx, dy))", "pp = float(np.hypot(dx, dy)) * 0.5",
     "le décentrage de l'objectif est sous-estimé de moitié"),
    ("qc.py", 'f_rel, -L["focal_rel_tol"], L["focal_rel_tol"],',
     'f_rel, -3 * L["focal_rel_tol"], 3 * L["focal_rel_tol"],',
     "la tolérance de focale est trois fois trop large"),
    ("qc.py", "pt = float(np.hypot(m.p1, m.p2))", "pt = float(max(abs(m.p1), abs(m.p2)))",
     "la distorsion tangentielle est jugée axe par axe (tolérance qui dépend du sens de la bascule)"),
    ("qc.py", "    if image_fail or (geometric_valid and geometric_fail):", "    if geometric_valid and geometric_fail:",
     "un capteur taché passe en reprise quand la calibration échoue, au lieu d'être rejeté"),
    ("qc.py", "    if not all(c.ok for c in validity):\n        return RETEST", "    if False:\n        return RETEST",
     "une mesure non fiable est acceptée comme bonne"),
    ("qc.py", "bool(lo <= flat.mean_dn <= hi), \"DN\"),", "True, \"DN\"),",
     "un panneau lumineux éteint n'est plus détecté (le module est jugé sur une image noire)"),
    ("calibrate.py", "cal = [v for v in views if not v.holdout and len(v.ids) >= 6]",
     "cal = [v for v in views if len(v.ids) >= 6]",
     "les vues de validation sont données au solveur (la validation ne valide plus rien)"),
    ("station.py", "views[pose.index] = View(pose.index, pose.label, pose.holdout, ids, corners)",
     "views[pose.index] = View(pose.index, pose.label, False, ids, corners)",
     "la station oublie quelles vues sont réservées à la validation"),
    ("station.py", "                if gate.ok:\n", "                if True:\n",
     "toute image est acceptée, reflet ou bougé compris (les contrôles d'image ne servent plus)"),
    ("station.py", "same = back == blob", "same = True",
     "la relecture de la calibration écrite dans le module n'est plus comparée"),
    ("station.py", "            self._erase(log)     # a module that does not pass", "            pass  #",
     "un module rejeté repart avec l'ancienne calibration encore dans sa mémoire"),
    ("camera.py", "*map(float, d))", "*map(float, d[[0, 1, 3, 2, 4]]))",
     "p1 et p2 inversés en lisant le résultat d'OpenCV"),
    ("board.py", "ids, corners = ids[keep], refined[keep]", "ids, corners = ids, corners",
     "affinage sous-pixel des coins débranché"),
    ("imageqc.py", 'if edge is not None and edge.anisotropy > limits["frame_max_blur_anisotropy"]:', "if False:",
     "le contrôle du flou de bougé est débranché"),
    ("imageqc.py", 'if sat > limits["frame_max_saturated"]:', "if sat > 0.5:",
     "le contrôle des reflets ne réagit plus qu'à un reflet énorme"),
    ("imageqc.py", "            w0 = clear * Ln", "            w0 = clear * L",
     "netteté : taille des cases prise le long du bord au lieu d'en travers (faux sous perspective)"),
    ("startup.py", '    if not doc.get("ok") or doc.get("quick"):', '    if not doc.get("ok"):',
     "un contrôle rapide sans étalon suffit à ouvrir le poste"),
    ("verify.py", 'sealed_ok = hashlib.sha256(truth_bytes).hexdigest() == lot["truth_sha256"]', "sealed_ok = True",
     "le sceau de la vérité n'est plus contrôlé"),
]

def run_tests(where: Path, timeout: int = 600) -> tuple[bool, str]:
    env = dict(os.environ, OPENCV_OPENCL_RUNTIME="disabled", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "tests/run_tests.py", "-x"], cwd=where, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout, env=env)
    failed = [ln for ln in r.stdout.splitlines() if ln.startswith("ÉCHEC")]
    return r.returncode == 0, (failed[0][6:] if failed else r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:])


def copy_project(dst: Path) -> None:
    for d in ("cameraeol", "config", "tests"):
        shutil.copytree(ROOT / d, dst / d, ignore=shutil.ignore_patterns("__pycache__"))


def main(argv: list[str]) -> int:
    sabotages = SABOTAGES
    if "--patch" in argv:
        import tomllib
        doc = tomllib.loads(Path(argv[argv.index("--patch") + 1]).read_text(encoding="utf-8"))
        sabotages = [(d["file"], d["old"], d["new"], d.get("what", d["new"])) for d in doc.get("sabotage", [])]
    if "--list" in argv:
        for i, (f, _, _, why) in enumerate(sabotages, 1):
            print(f"{i:2d}. cameraeol/{f:<13s} {why}")
        return 0
    print("Référence : le code intact doit passer tous les tests...", flush=True)
    with tempfile.TemporaryDirectory(prefix="sabotage-") as tmp:
        base = Path(tmp) / "intact"
        copy_project(base)
        ok, msg = run_tests(base)
        if not ok:
            print(f"Le code intact échoue déjà ({msg}) : sabotage impossible à interpréter.")
            return 2
        print("   tous verts.\n")
        results = []
        for i, (f, old, new, why) in enumerate(sabotages, 1):
            work = Path(tmp) / f"s{i:02d}"
            copy_project(work)
            path = work / "cameraeol" / f
            src = path.read_text(encoding="utf-8")
            if src.count(old) != 1:
                results.append({"n": i, "file": f, "what": why, "status": "INAPPLICABLE", "caught_by": ""})
                print(f"{i:2d}. INAPPLICABLE  {why} (le code a changé, mettre à jour le sabotage)")
                continue
            path.write_text(src.replace(old, new), encoding="utf-8")
            t0 = time.perf_counter()
            passed, msg = run_tests(work)
            status = "TROU" if passed else "ATTRAPÉ"
            results.append({"n": i, "file": f, "what": why, "status": status, "caught_by": "" if passed else msg,
                            "seconds": round(time.perf_counter() - t0, 1)})
            print(f"{i:2d}. {status:<8s} {why}\n    {'aucun test ne voit rien' if passed else 'par ' + msg}", flush=True)
            shutil.rmtree(work, ignore_errors=True)
    caught = sum(r["status"] == "ATTRAPÉ" for r in results)
    print(f"\n{caught}/{len(results)} sabotages attrapés par les tests.")
    out = ROOT / "runs" / "_station"
    out.mkdir(parents=True, exist_ok=True)
    name = "sabotage_patch.json" if "--patch" in argv else "sabotage.json"
    (out / name).write_text(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(),
                                        "source": "patch" if "--patch" in argv else "built-in",
                                                   "caught": caught, "total": len(results), "results": results},
                                                  indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if caught == len(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
