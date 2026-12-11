"""Command line. Run it with no argument for the guided path.

  python -m cameraeol                       # the path, step by step, with what is already done
  python -m cameraeol demarrer              # shift start: environment, code, limits, self-test, golden sample
  python -m cameraeol code [--detail]       # map of the code, reading order, station/simulator boundary
  python -m cameraeol pieges                # blind-test template to fill in (or --hasard 10)
  python -m cameraeol lot --blind mes_pieges.toml --out runs/AVEUGLE
  python -m cameraeol verify runs/AVEUGLE   # verdicts against the sealed truth
  python -m cameraeol golden --stretch 1.008 1.0   # bench fault: the line must stop
  python -m cameraeol repeat --runs 10      # type-1 gauge study (Cg, Cgk)
  python -m cameraeol board --dpi 300       # printable target
  python -m cameraeol live --serial CAM-0001     # a real USB camera, target moved by hand
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT, load_product


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


# --------------------------------------------------------------------------------------------- guided path
def cmd_path(a) -> int:
    from .startup import shift_status
    product = load_product(a.product)
    ok, msg, _ = shift_status(product)
    runs = ROOT / "runs"
    lots = sorted([p.parent for p in runs.glob("*/lot.json")], key=lambda p: p.stat().st_mtime) if runs.exists() else []
    blind = [p for p in lots if "blind:" in json.loads((p / "lot.json").read_text(encoding="utf-8")).get("truth_source", "")]
    traps = Path(a.traps)
    sab = ROOT / "runs" / "_station" / "sabotage.json"
    steps = [
        (ok, "Ouvrir le poste", "python -m cameraeol demarrer",
         msg + ". Environnement, intégrité du code, autotest de la détection, module étalon."),
        (None, "Lire le code", "python -m cameraeol code",
         "Ordre de lecture, rôle de chaque fichier, frontière station / simulateur vérifiée."),
        (traps.exists(), "Cacher tes défauts", "python -m cameraeol pieges",
         f"Écrit {traps.name} : tu choisis quels modules piéger, avec quel défaut et quelle gravité."),
        (bool(blind), "Passer le lot à l'aveugle", f"python -m cameraeol lot --blind {traps.name} --out runs/AVEUGLE",
         "La vérité est scellée (sha256) avant le premier verdict ; la station ne reçoit que des images."),
        (bool(blind) and (blind[-1] / "index.html").exists(), "Lire les résultats",
         "ouvrir runs/AVEUGLE/index.html", "Chaque module, chaque image, puis le bouton « Révéler la vérité »."),
        (sab.exists(), "Saboter le code", "python tools/sabotage.py",
         "Introduit de vraies erreurs dans la station ; chacune doit être attrapée par un test."),
        (None, "Fausser le banc", "python -m cameraeol golden --stretch 1.008 1.0",
         "Mire mal imprimée : l'étalon sort de ses limites, la ligne s'arrête avant de juger un module."),
        (None, "Brancher une vraie caméra", "python -m cameraeol.realcam target   puis   webcam",
         "Le même code de calibration sur une webcam, mire affichée à l'écran."),
    ]
    print("STATION DE FIN DE LIGNE · MODULES CAMÉRA · parcours\n")
    for i, (done, title, cmd, why) in enumerate(steps, 1):
        mark = "[fait]" if done else "[ -- ]" if done is None else "[à faire]"
        print(f"{i}. {mark:<9s} {title}")
        print(f"   {cmd}")
        print(f"   {why}\n")
    if not ok:
        print("Commence par l'étape 1 : tant que le poste n'est pas ouvert, la station refuse de tester un module.")
    return 0


# --------------------------------------------------------------------------------------------- commands
def cmd_start(a) -> int:
    from .startup import run_shift
    doc = run_shift(load_product(a.product), a.operator, a.dev, a.quick)
    return 0 if doc["ok"] else 2


def cmd_code(a) -> int:
    from .codemap import print_map
    return print_map(a.detail)


def cmd_traps(a) -> int:
    from .traps import write
    p = Path(a.out)
    if p.exists() and not a.force:
        print(f"{p} existe déjà ; --force pour l'écraser.")
        return 1
    write(p, a.n, a.hasard, a.seed)
    if a.hasard:
        print(f"{p} : {a.hasard} pièges tirés au hasard, non affichés. Ne l'ouvre qu'après les verdicts.")
    else:
        print(f"{p} écrit. Ouvre-le, place tes défauts, puis :\n  python -m cameraeol lot --blind {p.name} --n {a.n} --out runs/AVEUGLE")
    return 0


def cmd_lot(a) -> int:
    from .fleet import make_lot, read_blind
    from .report import build_report
    from .runner import run_lot
    from .sim import BenchFaults
    from .startup import shift_status
    from .verify import verify
    product = load_product(a.product)
    ok, msg, shift = shift_status(product)
    if not ok and not a.sans_prise_de_poste:
        print(f"Station fermée : {msg}.\nOuvre le poste d'abord :  python -m cameraeol demarrer")
        return 3
    out = Path(a.out)
    if (out / "lot.json").exists() and not a.overwrite:
        print(f"{out} contient déjà un lot ; choisis un autre --out ou ajoute --overwrite.")
        return 1
    injected = read_blind(Path(a.blind)) if a.blind else None
    lot = a.lot or out.name
    modules = make_lot(lot, a.n, product.nominal, a.seed, injected, 0 if injected else a.defects)
    faults = BenchFaults(motion_blur_prob=a.motion_blur, glare_prob=a.glare, target_stretch=tuple(a.stretch))
    src = f"blind:{Path(a.blind).name}" if a.blind else f"random:seed={a.seed},defects={a.defects}"
    shift_brief = {k: shift[k] for k in ("timestamp", "operator", "software", "code_sha256", "code_verified", "dev", "ok")} if ok and shift else None
    if out.exists() and a.overwrite:
        import shutil
        shutil.rmtree(out)
    doc = run_lot(product, lot, modules, out, faults, _now(), src, a.workers, a.ignore_golden, shift=shift_brief)
    if doc.get("bench_locked"):
        print("BANC VERROUILLÉ : l'étalon est hors limites. Aucun module testé.")
        build_report(out)
        return 2
    s = doc["summary"]
    print(f"\n{s['pass']} conformes, {s['fail']} rejetés, {s['retest']} à reprendre sur {s['n']}"
          f" | cycle moyen {s['cycle_mean_s']:.1f} s | images reprises {s['frames_retaken']}")
    if not a.no_verify:
        v = verify(out)
        c = v["confusion"]
        print(f"vérité : {c['defective_rejected']} défectueux rejetés, {c['defective_missed']} laissés passer, "
              f"{c['good_rejected']} bons rejetés, {c['rejected_wrong_cause']} rejetés avec une cause manquante, "
              f"{c['retest_defective']} défectueux à reprendre, {c['injected_but_in_spec']} défauts injectés restés dans la tolérance")
    print(f"rapport : {_rel(build_report(out))}")
    return 0


def cmd_verify(a) -> int:
    from .verify import verify
    v = verify(Path(a.run))
    print(json.dumps({k: v[k] for k in ("truth_sealed_ok", "confusion", "bench_events")}, indent=1, ensure_ascii=False))
    for p, s in v["accuracy"].items():
        w2 = s["within_2sigma"]
        print(f"{p:3s} erreur rms {s['rms']:.5f}  |erreur| <= 2 sigma annoncé : " + ("-" if w2 is None else f"{w2 * 100:.0f} %"))
    return 0


def cmd_report(a) -> int:
    from .report import build_report
    print(_rel(build_report(Path(a.run), Path(a.single) if a.single else None)))
    return 0


def cmd_golden(a) -> int:
    from .runner import golden_check, software_id
    from .sim import BenchFaults
    product = load_product(a.product)
    g = golden_check(product, Path(a.out), BenchFaults(target_stretch=tuple(a.stretch)), _now(), software_id())
    for d in g.get("deltas", []):
        print(f"{d['param']:3s} écart {d['delta']:+.4f} (limite ±{d['limit']}) {'OK' if d['ok'] else 'HORS LIMITE'}")
    print("ÉTALON OK" if g["ok"] else f"ÉTALON HORS LIMITES : {g['reason']}")
    return 0 if g["ok"] else 2


def cmd_repeat(a) -> int:
    from .repeatability import study
    product = load_product(a.product)
    out = Path(a.out)
    r = study(product, out, a.runs, workers=a.workers, timestamp=_now())
    out.mkdir(parents=True, exist_ok=True)
    (out / "repeatability.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    for p, s in r["params"].items():
        cg = "-" if s["cg"] is None else f"{s['cg']:.2f}"
        cgk = "-" if s["cgk"] is None else f"{s['cgk']:.2f}"
        print(f"{p:3s} s={s['std']:.5f} biais={s['bias']:+.5f} Cg={cg} Cgk={cgk}")
    return 0


def cmd_board(a) -> int:
    import cv2
    from .board import Board
    product = load_product(a.product)
    img = Board(product.board).printable(a.dpi)
    cv2.imwrite(a.out, img)
    b = product.board
    print(f"{a.out} : {img.shape[1]}x{img.shape[0]} px. Imprimer à {a.dpi} dpi, échelle 100 %, sans ajustement. "
          f"Vérifier au pied à coulisse : 10 cases = {10 * b.square_m * 1000:.1f} mm.")
    return 0


def cmd_live(a) -> int:
    from .hal import ManualLighting, ManualPositioner, UvcCamera, WallClock
    from .poses import calibration_plan
    from .station import Station
    product = load_product(a.product)
    cam = UvcCamera(a.device, a.serial, product.nominal.width, product.nominal.height, Path(a.out) / "device_store",
                    a.exposure, a.average)
    plan = calibration_plan(product.nominal, product.board, product.plan_kind)
    st = Station(product, cam, ManualPositioner(len(plan)), ManualLighting(), WallClock(), Path(a.out),
                 timestamp=_now())
    rec = st.run_unit()
    print(f"\n{rec['serial']} : {rec['verdict']} {rec['failures']}")
    for c in rec["checks"]:
        print(f"  {'OK ' if c['ok'] else 'NOK'} {c['label']:<38s} {c['value']:.4f} {c['limit']}")
    cam.close()
    return 0


def cmd_cell(a) -> int:
    if a.out is None:
        a.out = "runs/dryrun" if a.action == "dry-run" else "runs/cell"
    if a.action == "dry-run":
        return _dry_run(a)
    from .cellrun import main as cell_main
    return cell_main(a)


def _dry_run(args) -> int:
    from .dryrun import run
    r = run(Path(args.out))
    c = r["commissioning"]
    print(f"mise en service : CAO fausse de {c['cad_error']['camera'][0]} mm / {c['cad_error']['camera'][1]}° (caméra), "
          f"{c['cad_error']['board'][0]} mm / {c['cad_error']['board'][1]}° (mire)")
    print(f"  après main-œil : {c['measured_error']['camera'][0]} mm / {c['measured_error']['camera'][1]}°, "
          f"{c['measured_error']['board'][0]} mm / {c['measured_error']['board'][1]}°")
    for k, v in r["production"].items():
        b = v["boresight"]
        print(f"production, cellule {k:<8s}: {v['verdict']}, axe optique mesuré {b['deviation_deg']}° "
              f"(vrai {b['truth_deg']}°, erreur {b['error_deg']}°, résidu {b['rms_px']} px), EEPROM relue : {v['eeprom']['verified']}")
    return 0


def cmd_budget(a) -> int:
    from .budget import run
    r = run(load_product(a.product), a.trials, Path(a.out))
    b = r["baseline"]
    print(f"référence : direction des rayons à {b['ray_arcmin']}′ près (95e centile sur l'image, médiane de {r['trials']} essais), "
          f"{b['lateral_cm_100m']} cm à 100 m, focale à {b['fx_err_rms_px']} px rms")
    for s in r["sources"]:
        print(f"\n{s['name']} ({s['note']})")
        for row in s["rows"]:
            print(f"  {str(row['value']):>8s} {s['unit']:<5s} {row['ray_arcmin']:8.2f}′   x{row['ray_arcmin'] / b['ray_arcmin']:5.1f}")
    return 0


def cmd_focus(a) -> int:
    from .focusdemo import main as focus_main
    return focus_main(["--out", a.out] + (["--web", a.web] if a.web else []))


def cmd_mag(a) -> int:
    from .magcal import main as mag_main
    return mag_main(["--out", a.out] + (["--web", a.web] if a.web else []))


def cmd_camimu(a) -> int:
    from .camimu_io import main as camimu_main
    return camimu_main(a)


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="cameraeol", description="Station de fin de ligne pour modules caméra")
    ap.add_argument("--product", default="cam-nav-a")
    ap.add_argument("--traps", default="mes_pieges.toml")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("demarrer", aliases=["start"], help="prise de poste (obligatoire avant tout lot)")
    p.add_argument("--product", default="cam-nav-a")
    p.add_argument("--operator", default="")
    p.add_argument("--dev", action="store_true", help="accepter un code modifié localement, en le traçant")
    p.add_argument("--quick", action="store_true", help="sans l'étalon : contrôle rapide, n'ouvre pas le poste")
    p.set_defaults(fn=cmd_start)

    p = sub.add_parser("code", help="carte du code et ordre de lecture")
    p.add_argument("--detail", action="store_true")
    p.set_defaults(fn=cmd_code)

    p = sub.add_parser("pieges", aliases=["traps"], help="modèle de fichier de défauts cachés")
    p.add_argument("--out", default="mes_pieges.toml")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--hasard", type=int, default=0, help="tirer N pièges au hasard sans les montrer")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_traps)

    p = sub.add_parser("lot", help="simuler et tester un lot")
    p.add_argument("--product", default="cam-nav-a")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=2612)
    p.add_argument("--defects", type=int, default=12, help="défauts tirés au hasard (sans --blind)")
    p.add_argument("--blind", help="fichier de pièges écrit par le testeur")
    p.add_argument("--out", required=True)
    p.add_argument("--lot")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--motion-blur", type=float, default=0.07)
    p.add_argument("--glare", type=float, default=0.05)
    p.add_argument("--stretch", type=float, nargs=2, default=[1.0, 1.0], help="erreur d'échelle de la mire imprimée")
    p.add_argument("--overwrite", action="store_true", help="remplacer un lot existant dans --out")
    p.add_argument("--ignore-golden", action="store_true", help="tester même si l'étalon est hors limites (tracé dans lot.json)")
    p.add_argument("--sans-prise-de-poste", action="store_true", help="développement uniquement")
    p.add_argument("--no-verify", action="store_true")
    p.set_defaults(fn=cmd_lot)

    p = sub.add_parser("verify", help="comparer un lot à sa vérité scellée")
    p.add_argument("run")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("report", help="générer le tableau de bord HTML")
    p.add_argument("run")
    p.add_argument("--single", metavar="FICHIER.html",
                   help="une seule page autonome, images comprises, lisible partout")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("golden", help="contrôle de l'étalon (dérive du banc)")
    p.add_argument("--product", default="cam-nav-a")
    p.add_argument("--out", default="runs/golden")
    p.add_argument("--stretch", type=float, nargs=2, default=[1.0, 1.0])
    p.set_defaults(fn=cmd_golden)

    p = sub.add_parser("repeat", help="étude de répétabilité type 1 (Cg, Cgk)")
    p.add_argument("--product", default="cam-nav-a")
    p.add_argument("--runs", type=int, default=25, help="25 au minimum pour une étude type 1, 50 usuel")
    p.add_argument("--out", default="runs/repeatability")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(fn=cmd_repeat)

    p = sub.add_parser("board", help="mire imprimable")
    p.add_argument("--product", default="cam-nav-a")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--out", default="board.png")
    p.set_defaults(fn=cmd_board)

    p = sub.add_parser("live", help="tester une vraie caméra USB, mire présentée à la main")
    p.add_argument("--product", default="cam-nav-a")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--serial", required=True)
    p.add_argument("--out", default="runs/live")
    p.add_argument("--exposure", type=float, default=None)
    p.add_argument("--average", type=int, default=2)
    p.set_defaults(fn=cmd_live)

    p = sub.add_parser("cell", help="cellule robot UR5e : vérifier le plan, mise en service, production, répétition à blanc")
    p.add_argument("action", choices=["check-plan", "commission", "run", "excite", "dry-run"])
    p.add_argument("--cell", default="config/cells/ur5e-eol.toml")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_cell)

    p = sub.add_parser("budget", help="budget d'erreur : ce qui limite la précision d'un vrai banc")
    p.add_argument("--trials", type=int, default=16)
    p.add_argument("--out", default="runs/budget.json")
    p.set_defaults(fn=cmd_budget)

    p = sub.add_parser("camimu", help="calibration caméra-IMU d'un enregistrement (format EuRoC / ASL)")
    p.add_argument("recording", help="dossier contenant mav0/cam0 et mav0/imu0")
    p.add_argument("--calibration", required=True, help="calibration.json du module (sortie de la station)")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_camimu)

    p = sub.add_parser("mag", help="calibration magnétomètre sur la cellule : fer dur, fer doux, montage, bride du robot")
    p.add_argument("--out", default="runs/mag.json")
    p.add_argument("--web", default=None, help="écrit aussi les données de la page cellule (docs/media/mag.js)")
    p.set_defaults(fn=cmd_mag)
    p = sub.add_parser("focus", help="netteté ISO 12233 et réglage de la mise au point : de combien tourner l'objectif")
    p.add_argument("--out", default="runs/focus.json")
    p.add_argument("--web", default=None, help="écrit aussi les données de la page cellule (docs/media/focus.js)")
    p.set_defaults(fn=cmd_focus)

    a = ap.parse_args(argv)
    if not a.cmd:
        return cmd_path(a)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
