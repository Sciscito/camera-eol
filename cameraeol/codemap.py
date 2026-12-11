"""Map of the code. Roles and reading order are written by hand below; line counts, imports and the
station/simulator boundary are computed from the code itself.

    python -m cameraeol code            # reading order, role of each file, what it may and may not import

The station side is the code that would run unchanged on a real line. It must never import the
simulator side: that boundary is what makes the blind test meaningful, and it is checked here and in
tests/test_architecture.py.
"""
from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).parent

# Reading order: each group top to bottom. Within the station group, a file only uses files above it.
GROUPS = [
    ("Station : le code qui tournerait tel quel sur la vraie ligne", [
        ("camera", "le modèle de la caméra : comment un point 3D devient un pixel"),
        ("board", "la mire : géométrie, détection des coins au dixième de pixel"),
        ("poses", "le plan de prises : où placer la mire pour bien contraindre le modèle"),
        ("hal", "les interfaces matériel (caméra, robot, éclairage) et les vrais pilotes"),
        ("imageqc", "le contrôle de chaque image : netteté, reflet, bougé, champ plat"),
        ("focus", "la netteté à la norme ISO 12233 (bord incliné) et le réglage : de combien tourner l'objectif"),
        ("calibrate", "le calcul du modèle, ses incertitudes, la validation sur vues réservées"),
        ("qc", "le jugement : validité de la mesure, puis conformité du produit"),
        ("artifacts", "les fichiers livrés : OpenCV, Kalibr, blob écrit dans le module"),
        ("config", "le produit : modèle nominal, mire, limites, étalon"),
        ("station", "la séquence complète d'un module, du numéro de série au certificat"),
    ]),
    ("Cellule robot : le même code sur un vrai UR5e, une vraie caméra, un vrai module", [
        ("ur5e", "la cinématique du UR5e (modèle Menagerie), directe et inverse"),
        ("cell", "les vues de la station en cibles robot, refusées avant tout mouvement si dangereuses"),
        ("handeye", "la mise en service : caméra sur la bride, mire dans le repère robot ; l'axe optique de chaque module"),
        ("eeprom", "la calibration écrite dans l'EEPROM du module, CRC et empreinte, relue octet par octet"),
        ("drivers/ur_rtde", "le pilote UR e-Series (RTDE) et son faux contrôleur"),
        ("drivers/genicam", "la caméra industrielle GigE / USB3 Vision (GenTL)"),
        ("drivers/lighting", "le contrôleur d'éclairage (série ou TCP)"),
        ("camimu_io", "caméra-IMU sur un vrai enregistrement EuRoC / ASL, sortie Kalibr"),
        ("cellrun", "les commandes de la cellule : vérifier, mettre en service, produire, exciter"),
    ]),
    ("Simulateur : remplace le matériel, et lui seul connaît la vérité", [
        ("render", "le rendu physique des images (optique, bruit, capteur)"),
        ("sim", "les modules simulés, leurs défauts, le robot et ses incidents"),
        ("fleet", "la fabrication d'un lot et la lecture du fichier de pièges"),
        ("traps", "le modèle de fichier de pièges que le testeur remplit"),
    ]),
    ("Exploitation et preuve", [
        ("startup", "la prise de poste : rien n'est mesuré avant qu'elle soit passée"),
        ("runner", "le passage d'un lot : vérité scellée, étalon, modules en parallèle"),
        ("verify", "la comparaison des verdicts à la vérité scellée"),
        ("repeatability", "l'étude de capabilité du moyen de mesure (Cg, Cgk)"),
        ("report", "le tableau de bord HTML"),
        ("realcam", "une vraie webcam, la mire affichée à l'écran, le même code de calibration"),
        ("camimu", "caméra-IMU : rotation, horloge et biais gyro, avec incertitudes et limites (et sa démo simulée)"),
        ("magcal", "magnétomètre sur la cellule : fer dur, fer doux, montage, champ de la bride, couverture"),
        ("focusdemo", "la preuve du réglage : e-SFR contre un flou connu, quatre modules au balayage de mise au point"),
        ("budget", "le budget d'erreur : bruit des coins, planéité et impression de la mire, nombre de vues, plan"),
        ("dryrun", "la répétition à blanc : vrais pilotes, cellule simulée différente de la CAO"),
        ("codemap", "cette carte"),
        ("cli", "la ligne de commande"),
    ]),
]
STATION = {m for m, _ in GROUPS[0][1]} | {m for m, _ in GROUPS[1][1]}
SIMULATOR = {m for m, _ in GROUPS[2][1]}


def module_info(name: str) -> dict:
    path = PKG / f"{name}.py"
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    doc = (ast.get_docstring(tree) or "").strip().splitlines()
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level >= 1:
            if node.module:                                  # from .sim import X
                imports.add(node.module.split(".")[0])
            else:                                            # from . import sim
                imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("cameraeol."):
            imports.add(node.module.split(".")[1])           # from cameraeol.sim import X
        elif isinstance(node, ast.Import):
            imports.update(a.name.split(".")[1] for a in node.names if a.name.startswith("cameraeol."))
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in (
                "import_module", "__import__"):
            imports.add("<import dynamique>")                # importlib.import_module(...) is never allowed
    public = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
            d = (ast.get_docstring(node) or "").strip().splitlines()
            public.append({"name": node.name, "line": node.lineno, "kind": "class" if isinstance(node, ast.ClassDef) else "def",
                           "doc": d[0] if d else ""})
    code_lines = sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    return {"name": name, "file": f"cameraeol/{name}.py", "summary": doc[0] if doc else "", "lines": code_lines,
            "imports": sorted(imports), "public": public}


def boundary_violations() -> list[str]:
    """Station files importing simulator files (must be empty)."""
    bad = []
    for m in sorted(STATION):
        for imp in module_info(m)["imports"]:
            if imp in SIMULATOR or imp in {"verify", "runner", "fleet", "traps", "<import dynamique>"}:
                bad.append(f"cameraeol/{m}.py importe {imp}")
    return bad


def unlisted() -> list[str]:
    listed = {m for _, ms in GROUPS for m, _ in ms} | {"__init__", "__main__"}
    return sorted(p.stem for p in PKG.glob("*.py") if p.stem not in listed)


def print_map(detail: bool = False, echo=print) -> int:
    total = 0
    for gi, (title, mods) in enumerate(GROUPS, 1):
        echo(f"\n{gi}. {title}")
        for m, role in mods:
            if not (PKG / f"{m}.py").exists():
                continue
            info = module_info(m)
            total += info["lines"]
            deps = ", ".join(info["imports"]) or "aucune"
            echo(f"   {info['file']:<28s} {info['lines']:>4d} l.  {role}")
            echo(f"   {'':<28s}        dépend de : {deps}")
            if detail:
                for p in info["public"]:
                    echo(f"   {'':<28s}        :{p['line']:<4d} {p['kind']} {p['name']}  {p['doc'][:70]}")
    bad = boundary_violations()
    echo(f"\n{total} lignes de code au total.")
    echo("Frontière station / simulateur : " + ("respectée, aucun fichier de la station n'importe le simulateur."
                                                if not bad else "VIOLÉE : " + "; ".join(bad)))
    extra = unlisted()
    if extra:
        echo("Fichiers absents de la carte : " + ", ".join(extra))
    echo("\nPar où commencer : cameraeol/station.py, méthode run_unit. Elle se lit comme la gamme de test.")
    echo("Détail des fonctions : python -m cameraeol code --detail")
    return 1 if bad else 0
