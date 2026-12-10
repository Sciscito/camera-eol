"""Judge the station against the ground truth, after the fact.

Three questions:
  1. Verdicts     every injected defect rejected for the right reason? any good module rejected?
  2. Accuracy     how far is each calibrated parameter from the true one?
  3. Honesty      are the announced uncertainties right? (|error| / sigma should look like a unit normal:
                  about 68 % below 1, 95 % below 2. Overconfident software is worse than imprecise software.)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .sim import DEFECTS

PARAMS = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"]
GEOMETRIC = {"lens_decenter", "tilted_lens", "focal_spacer", "wrong_lens"}


def truth_out_of_spec(intr: dict, nominal: dict, L: dict) -> set[str]:
    """Which geometric criteria the TRUE module violates. An injected defect that leaves the module inside
    its tolerances (low severity) is not a defect the station must reject."""
    out = set()
    if abs(intr["fx"] / nominal["fx"] - 1) > L["focal_rel_tol"]:
        out.add("FOCAL")
    if np.hypot(intr["cx"] - nominal["cx"], intr["cy"] - nominal["cy"]) > L["principal_point_tol_px"]:
        out.add("PP_OFFSET")
    if not L["k1_min"] <= intr["k1"] <= L["k1_max"]:
        out.add("K1")
    if not L["k2_min"] <= intr["k2"] <= L["k2_max"]:
        out.add("K2")
    if np.hypot(intr["p1"], intr["p2"]) > L["tangential_max"]:
        out.add("TANGENTIAL")
    return out


def verify(out: Path) -> dict:
    lot = json.loads((out / "lot.json").read_text(encoding="utf-8"))
    truth_bytes = (out / "_sealed" / "truth.json").read_bytes()
    sealed_ok = hashlib.sha256(truth_bytes).hexdigest() == lot["truth_sha256"]
    truth = {m["serial"]: m for m in json.loads(truth_bytes)}
    events_path = out / "_sealed" / "bench_events.json"
    bench = json.loads(events_path.read_text(encoding="utf-8")) if events_path.exists() else {}
    rows = []
    errors = {p: [] for p in PARAMS}
    z = {p: [] for p in PARAMS}
    tp = fn = fp = tn = wrong_cause = retest = retest_defective = in_spec = 0
    caught_events = missed_events = refused_without_event = 0
    L, nominal = lot.get("limits", {}), lot.get("nominal", {})
    for serial in lot.get("units", []):
        rec = json.loads((out / "units" / serial / "unit.json").read_text(encoding="utf-8"))
        t = truth[serial]
        geo_out = truth_out_of_spec(t["intrinsics"], nominal, L)
        # a defect counts if it is an image defect, or a geometric one that really pushed the module out of spec
        real = [d["type"] for d in t["defects"] if d["type"] not in GEOMETRIC or geo_out & set(DEFECTS[d["type"]]["expect"])]
        expected = sorted({c for d in real for c in DEFECTS[d]["expect"]})
        verdict = rec["verdict"]
        cause_ok = None
        failures = set(rec["failures"])
        if t["defects"] and not real:
            in_spec += 1
        if verdict == "RETEST":
            retest += 1
            retest_defective += bool(real)
            outcome = "RETEST"
        elif real:
            if verdict == "FAIL":
                # every real defect must be named by at least one of its own criteria
                cause_ok = all(failures & set(DEFECTS[d]["expect"]) for d in real)
                tp += 1
                wrong_cause += 0 if cause_ok else 1
                outcome = "REJET JUSTE" if cause_ok else "REJET, CAUSE INCOMPLÈTE"
            else:
                fn += 1
                outcome = "DÉFAUT MANQUÉ"
        else:
            if verdict == "FAIL":
                fp += 1
                outcome = "FAUX REJET"
            else:
                tn += 1
                outcome = "BON ACCEPTÉ" if not t["defects"] else "DANS LA TOLÉRANCE, ACCEPTÉ"
        cal = rec.get("calibration")
        perr = {}
        if cal:
            for p in PARAMS:
                e = cal["intrinsics"][p] - t["intrinsics"][p]
                perr[p] = e
                s = cal["sigma"].get(p)
                # error statistics on modules whose measurement is valid (PASS / FAIL)
                if verdict != "RETEST":
                    errors[p].append(e)
                    if s and s > 0:
                        z[p].append(e / s)
        # bench events: what really happened vs what the station refused
        log = bench.get(serial, [])
        by_seq = {a["seq"]: a for v in rec["views"] for a in v["attempts"] if "seq" in a}
        ev = []
        for seq, e in enumerate(log):
            if not e["events"]:
                continue
            a = by_seq.get(seq)
            refused_here = a is not None and not a["ok"]
            ev.append({**e, "seq": seq, "refused": refused_here, "reasons": a["reasons"] if a else []})
            caught_events += refused_here
            missed_events += not refused_here
        refused = sum(1 for a in by_seq.values() if not a["ok"])
        event_seqs = {e["seq"] for e in ev}
        refused_without_event += sum(1 for sq, a in by_seq.items() if not a["ok"] and sq not in event_seqs)
        rows.append({"serial": serial, "truth_defects": t["defects"], "real_defects": real, "expected": expected,
                     "truth_out_of_spec": sorted(geo_out), "verdict": verdict,
                     "failures": rec["failures"], "outcome": outcome, "cause_ok": cause_ok,
                     "param_error": perr, "bench_events": ev, "frames_refused": refused})
    acc = {}
    for p in PARAMS:
        e = np.array(errors[p])
        zz = np.abs(np.array(z[p]))
        if len(e):
            acc[p] = {"mean": float(e.mean()), "rms": float(np.sqrt((e ** 2).mean())), "max_abs": float(np.abs(e).max()),
                      "within_1sigma": float((zz <= 1).mean()) if len(zz) else None,
                      "within_2sigma": float((zz <= 2).mean()) if len(zz) else None, "n": int(len(e))}
    doc = {"truth_sealed_ok": sealed_ok, "truth_sha256": lot["truth_sha256"],
           "confusion": {"defective_rejected": tp, "defective_missed": fn, "good_rejected": fp, "good_accepted": tn,
                         "rejected_wrong_cause": wrong_cause, "retest": retest, "retest_defective": retest_defective,
                         "injected_but_in_spec": in_spec},
           "accuracy": acc, "bench_events": {"occurred": caught_events + missed_events, "frames_refused": caught_events,
                                             "tolerated": missed_events,
                                             "refused_without_event": refused_without_event},
           "rows": rows}
    tmp = out / "verification.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out / "verification.json")
    return doc
