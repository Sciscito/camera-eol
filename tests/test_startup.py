"""Shift start and bench lock: the station refuses to judge parts when it cannot vouch for itself."""
import json
from datetime import datetime, timedelta, timezone

from helpers import PRODUCT, TMP

from cameraeol import startup


def _shift(**kw) -> dict:
    doc = {"ok": True, "quick": False, "timestamp": datetime.now(timezone.utc).isoformat(), "product": PRODUCT.id,
           "limits_sha256": PRODUCT.sha256, "code_sha256": startup.code_fingerprint()[0], "dev": False}
    doc.update(kw)
    return doc


def _status(doc: dict):
    path = TMP / "shift.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    old = startup.SHIFT_FILE
    try:
        startup.SHIFT_FILE = path
        return startup.shift_status(PRODUCT)
    finally:
        startup.SHIFT_FILE = old


def test_valid_shift_opens_the_station():
    assert _status(_shift())[0] is True


def test_quick_check_does_not_open_the_station():
    assert _status(_shift(quick=True))[0] is False


def test_failed_old_or_mismatched_shift_keeps_the_station_closed():
    assert _status(_shift(ok=False))[0] is False
    old = (datetime.now(timezone.utc) - timedelta(hours=startup.SHIFT_HOURS + 1)).isoformat()
    assert _status(_shift(timestamp=old))[0] is False
    assert _status(_shift(code_sha256="0" * 64))[0] is False          # one line of code changed
    assert _status(_shift(limits_sha256="0" * 64))[0] is False        # one limit changed


def test_stretched_target_locks_the_bench():
    """A target printed 0.8 % too wide in one direction: the golden sample drifts, the line stops."""
    from cameraeol.runner import golden_check
    from cameraeol.sim import BenchFaults
    g = golden_check(PRODUCT, TMP / "golden", BenchFaults(0.0, 0.0, (1.008, 1.0)), "2026-01-01T00:00:00", "test")
    assert g["ok"] is False and any(not d["ok"] for d in g["deltas"])
