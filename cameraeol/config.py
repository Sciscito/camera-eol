"""Product configuration: nominal model, target, plan and acceptance limits, from one TOML file.

The sha256 of the file goes into every certificate, so a result can always be traced to the exact
limits it was judged against.
"""
from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .board import BoardSpec
from .camera import Intrinsics

ROOT = Path(__file__).resolve().parent.parent
PRODUCTS = ROOT / "config" / "products"


@dataclass(frozen=True)
class Product:
    id: str
    description: str
    nominal: Intrinsics
    board: BoardSpec
    plan_kind: str
    max_retries: int
    fix_k3: bool
    limits: dict
    golden: dict
    sha256: str
    path: str


def load_product(name_or_path: str) -> Product:
    p = Path(name_or_path)
    if not p.suffix:
        p = PRODUCTS / f"{name_or_path}.toml"
    raw = p.read_bytes()
    d = tomllib.loads(raw.decode("utf-8-sig"))  # tolerate a BOM written by Windows editors
    n = d["nominal"]
    return Product(
        id=d["product"]["id"],
        description=d["product"].get("description", ""),
        nominal=Intrinsics(int(n["width"]), int(n["height"]), n["fx"], n["fy"], n["cx"], n["cy"],
                           n.get("k1", 0.0), n.get("k2", 0.0), n.get("p1", 0.0), n.get("p2", 0.0), n.get("k3", 0.0)),
        board=BoardSpec(**d["target"]),
        plan_kind=d["plan"].get("kind", "engineered"),
        max_retries=int(d["plan"].get("max_retries_per_pose", 2)),
        fix_k3=bool(d["product"].get("fix_k3", True)),
        limits=dict(d["limits"]),
        golden=dict(d.get("golden", {})),
        sha256=hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),  # same fingerprint on Windows and Linux
        path=p.name,
    )
