"""The blind test only means something if the station cannot see the truth. Checked on the code itself."""
import ast
import hashlib
import json

from helpers import ROOT, TMP

from cameraeol.codemap import STATION, boundary_violations


def test_station_never_imports_the_simulator():
    assert boundary_violations() == []


def test_station_code_never_mentions_the_truth_files():
    for m in STATION:
        src = (ROOT / "cameraeol" / f"{m}.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        assert not any("_sealed" in s or "truth.json" in s or "blind" in s for s in strings), m


def test_broken_seal_is_detected():
    from cameraeol.verify import verify
    d = TMP / "sealtest"
    (d / "_sealed").mkdir(parents=True, exist_ok=True)
    truth = json.dumps([{"serial": "X", "defects": []}]).encode()
    (d / "_sealed" / "truth.json").write_bytes(truth)
    (d / "lot.json").write_text(json.dumps({"truth_sha256": hashlib.sha256(truth).hexdigest(), "units": []}))
    assert verify(d)["truth_sealed_ok"] is True
    (d / "_sealed" / "truth.json").write_bytes(truth.replace(b"[]", b'[{"type": "defocus"}]'))
    assert verify(d)["truth_sealed_ok"] is False


def test_station_only_uses_the_hardware_interface():
    """No reaching through the camera object into the simulator (camera.w.module.defects and the like)."""
    forbidden = {"w", "world", "module", "truth", "defects", "storage", "faults"}
    for m in STATION:
        tree = ast.parse((ROOT / "cameraeol" / f"{m}.py").read_text(encoding="utf-8"))
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not used & forbidden, (m, used & forbidden)


def test_boundary_check_sees_every_import_form():
    import tempfile
    from pathlib import Path
    from cameraeol import codemap
    src = "from . import sim\nimport cameraeol.fleet\nimport importlib\nimportlib.import_module('cameraeol.sim')\n"
    d = Path(tempfile.mkdtemp())
    (d / "probe.py").write_text(src, encoding="utf-8")
    old = codemap.PKG
    try:
        codemap.PKG = d
        imports = set(codemap.module_info("probe")["imports"])
    finally:
        codemap.PKG = old
    assert {"sim", "fleet", "<import dynamique>"} <= imports