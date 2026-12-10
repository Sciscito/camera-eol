"""Run the tests without pytest (same files, same functions; pytest works too).

    python tests/run_tests.py            # all
    python tests/run_tests.py -x         # stop at the first failure
    python tests/run_tests.py qc station # only these files
"""
from __future__ import annotations

import importlib
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main(argv: list[str]) -> int:
    stop = "-x" in argv
    only = [a for a in argv if not a.startswith("-")]
    files = sorted(HERE.glob("test_*.py"))
    if only:
        files = [f for f in files if any(o in f.stem for o in only)]
    failed, passed = [], 0
    t0 = time.perf_counter()
    for f in files:
        mod = importlib.import_module(f.stem)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            t = time.perf_counter()
            try:
                getattr(mod, name)()
                passed += 1
                print(f"ok    {f.stem}.{name}  ({time.perf_counter() - t:.1f} s)", flush=True)
            except Exception as e:
                failed.append(f"{f.stem}.{name}")
                tb = traceback.extract_tb(e.__traceback__)[-1]
                print(f"ÉCHEC {f.stem}.{name}  ligne {tb.lineno} : {type(e).__name__} {e}", flush=True)
                if stop:
                    print(f"\n{passed} réussis, 1 échec (arrêt au premier)")
                    return 1
    print(f"\n{passed} réussis, {len(failed)} échecs, {time.perf_counter() - t0:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
