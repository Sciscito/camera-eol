"""The blind-test file: the tester hides defects in a lot, the station has to find them.

    python -m cameraeol pieges                      # writes mes_pieges.toml, a commented template to edit
    python -m cameraeol pieges --hasard 10          # 10 defects drawn at random, written without being shown

Only the simulator reads this file (fleet.read_blind). The station receives images and nothing else.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .sim import DEFECTS

HEADER = """# Fichier de pièges pour la station de fin de ligne.
#
# Tu caches des défauts dans un lot de modules simulés ; la station ne voit que des images.
# Ensuite :  python -m cameraeol lot --blind {name} --n {n} --out runs/AVEUGLE
#
# Une entrée par module piégé :
#   index    = position du module dans le lot, de 1 à {n}
#   defect   = un des types ci-dessous
#   severity = 1.0 nettement hors tolérance, 0.5 près de la limite (là où une station se trompe), 0 à 2
# Plusieurs défauts sur le même module : répéter l'index.
# Les autres modules sont sains, avec la dispersion normale de fabrication.
#
# Types de défauts disponibles et critère que la station devrait déclencher :
{catalogue}
#
# Pièges conseillés pour la mettre en difficulté :
#   - severity 0.5 : le défaut est près de la limite, la station peut le rater ou le signaler marginal
#   - deux défauts sur un même module : elle doit nommer les deux causes
#   - aucun défaut du tout : elle ne doit rejeter personne
"""


def catalogue() -> str:
    return "\n".join(f"#   {k:<14s} {v['label']}  ->  {', '.join(v['expect'])}" for k, v in DEFECTS.items())


def template(n: int = 50, name: str = "mes_pieges.toml") -> str:
    ex = [(4, "lens_decenter", 1.0), (11, "defocus", 0.5), (23, "sensor_dust", 1.0), (23, "tilted_lens", 1.0),
          (37, "focal_spacer", 0.6)]
    body = "\n".join(f'[[module]]\nindex = {i}\ndefect = "{d}"\nseverity = {s}\n' for i, d, s in ex)
    return HEADER.format(name=name, n=n, catalogue=catalogue()) + "\n# Exemple, à remplacer par tes propres pièges :\n\n" + body


def random_traps(n: int, k: int, seed: int | None = None) -> str:
    rng = np.random.default_rng(seed)
    kinds = list(DEFECTS)
    idx = sorted(rng.choice(np.arange(1, n + 1), size=min(k, n), replace=False))
    lines = ["# Pièges tirés au hasard. Ne pas ouvrir avant d'avoir regardé les verdicts de la station.\n"]
    for i in idx:
        sev = float(rng.choice([1.0, 1.0, 0.8, 0.6]))
        lines.append(f'[[module]]\nindex = {int(i)}\ndefect = "{rng.choice(kinds)}"\nseverity = {sev}\n')
    return "\n".join(lines)


def write(path: Path, n: int, k: int | None, seed: int | None) -> Path:
    text = random_traps(n, k, seed) if k else template(n, path.name)
    path.write_text(text, encoding="utf-8")
    return path
