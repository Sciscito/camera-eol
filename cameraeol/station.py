"""End-of-line station: one unit in, one verdict, one certificate and loadable calibration files out.

Sequence for one unit
  1. identify          read the serial number from the module
  2. flat field        uniform light panel: blemishes, hot pixels, relative illumination
  3. target views      planned poses; every frame passes the gates or is re-captured
  4. blur outliers     a frame much softer than the unit's own median is re-captured (vibration)
  5. calibrate         intrinsics + uncertainty, hold-out validation
  6. judge             validity criteria, then product criteria
  7. write + verify    PASS only: calibration written to the module and read back (sha256)
  8. archive           OpenCV YAML, Kalibr camchain, certificate, images

This module must not import the simulator: it only knows the interfaces of hal.py.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .artifacts import calibration_blob, write_kalibr, write_opencv_yaml
from .board import Board
from .calibrate import View, calibrate
from .config import Product
from .hal import CameraDevice, Clock, Lighting, Positioner
from .imageqc import ERF_10_90, MTF50_K, analyse_flat_field, gate_frame
from .poses import calibration_plan
from .qc import FAIL, PASS, RETEST, Check, evaluate, failure_codes, image_checks, verdict_of

HERO_LABEL = "region-00"


@dataclass
class StepLog:
    events: list = field(default_factory=list)
    clock: Clock | None = None
    compute_s: float = 0.0

    def add(self, step: str, msg: str, level: str = "info") -> None:
        self.events.append({"t": round(self.clock.now() + self.compute_s, 3), "step": step, "msg": msg,
                            "level": level})


class Station:
    def __init__(self, product: Product, camera: CameraDevice, positioner: Positioner, lighting: Lighting,
                 clock: Clock, out_dir: Path, station_id: str = "EOL-CAM-01", timestamp: str = "",
                 software: str | None = None, plan_kind: str | None = None, order: list[int] | None = None):
        self.p = product
        self.camera, self.positioner, self.lighting, self.clock = camera, positioner, lighting, clock
        self.out_dir = Path(out_dir)
        self.station_id = station_id
        self.timestamp = timestamp
        self.software = software or __version__
        self.board = Board(product.board)
        self.plan = calibration_plan(product.nominal, product.board, plan_kind or product.plan_kind)
        if order is not None:
            # visiting order chosen by the robot cell (shortest moves); the views themselves are unchanged
            by_index = {p.index: p for p in self.plan}
            if sorted(order) != sorted(by_index):
                raise ValueError("order must be a permutation of the plan's view indices")
            self.plan = [by_index[i] for i in order]

    # ------------------------------------------------------------------------------------------------
    def run_unit(self) -> dict:
        log = StepLog(clock=self.clock)
        t_start = self.clock.now()
        self._capture_seq = -1
        L = self.p.limits
        serial = self.camera.serial_number()
        unit_dir = self.out_dir / "units" / serial
        if unit_dir.exists():
            shutil.rmtree(unit_dir)          # a re-test must never show or hash files of an earlier pass
        (unit_dir / "views").mkdir(parents=True)
        log.add("identify", f"module {serial}, {self.camera.resolution()[0]}x{self.camera.resolution()[1]}")
        if tuple(self.camera.resolution()) != self.p.nominal.size:
            raise RuntimeError(f"resolution {self.camera.resolution()} does not match product {self.p.nominal.size}")

        # 2. flat field ------------------------------------------------------------------------------
        self.lighting.flat_field_mode()
        flat_img = self.camera.capture()
        flat = self._timed(log, lambda: analyse_flat_field(flat_img, L))
        cv2.imwrite(str(unit_dir / "flat.png"), flat_img)
        log.add("flat", f"éclairement des coins {flat.relative_illumination:.2f}, {len(flat.blemishes)} tache(s), "
                        f"{flat.hot_pixels} pixel(s) chaud(s)")

        # 3. target views -----------------------------------------------------------------------------
        self.lighting.target_mode()
        views: dict[int, View] = {}
        records: dict[int, dict] = {}
        sigmas: dict[int, float] = {}
        for pose in self.plan:
            rec = {"index": pose.index, "label": pose.label, "holdout": pose.holdout, "attempts": [],
                   "accepted": False}
            for attempt in range(self.p.max_retries + 1):
                # Only transient causes are worth a second look. Missing corners on two attempts in a row
                # at the same pose is the module (blur, dirt), not the bench: stop spending cycle time on it.
                if attempt >= 2 and all(set(a["reasons"]) == {"TOO_FEW_CORNERS"} for a in rec["attempts"][-2:]):
                    break
                self.positioner.move_to(pose)
                self.positioner.settle()
                img = self.camera.capture()
                ids, corners, gate = self._timed(log, lambda: self._detect_and_gate(img))
                name = f"{pose.index:02d}-{pose.label}-{attempt}.jpg"
                cv2.imwrite(str(unit_dir / "views" / name), cv2.resize(img, (320, 200), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 82])
                rec["attempts"].append({"seq": self._seq(), "file": f"views/{name}", "ok": gate.ok, "reasons": gate.reasons,
                                        "corners": gate.n_corners, "saturated": round(gate.saturated_frac, 5),
                                        "anisotropy": round(gate.edge.anisotropy, 3) if gate.edge else None,
                                        "edge_sigma": round(gate.edge.sigma_px, 3) if gate.edge else None})
                if gate.ok:
                    views[pose.index] = View(pose.index, pose.label, pose.holdout, ids, corners)
                    if gate.edge:
                        sigmas[pose.index] = gate.edge.sigma_px
                    rec["accepted"] = True
                    if pose.label == HERO_LABEL:
                        cv2.imwrite(str(unit_dir / "hero.png"), img)
                    break
                log.add("capture", f"vue {pose.label} refusée ({', '.join(gate.reasons)})"
                        + (", nouvelle prise" if attempt < self.p.max_retries else ", abandonnée"), "warn")
            records[pose.index] = rec

        # 4. blur outliers (transient vibration not caught by the anisotropy gate) ---------------------
        if len(sigmas) >= 6:
            med = float(np.median(list(sigmas.values())))
            for idx, s in list(sigmas.items()):
                if s > L["frame_blur_outlier_ratio"] * med:
                    pose = next(p for p in self.plan if p.index == idx)
                    log.add("capture", f"vue {pose.label} plus floue que les autres ({s:.2f} contre {med:.2f} px), "
                                       "nouvelle prise", "warn")
                    self.positioner.move_to(pose)
                    self.positioner.settle()
                    img = self.camera.capture()
                    ids, corners, gate = self._timed(log, lambda: self._detect_and_gate(img))
                    ok = gate.ok and gate.edge is not None and gate.edge.sigma_px <= L["frame_blur_outlier_ratio"] * med
                    name = f"{pose.index:02d}-{pose.label}-r.jpg"
                    cv2.imwrite(str(unit_dir / "views" / name),
                                cv2.resize(img, (320, 200), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])
                    records[idx]["attempts"].append({"seq": self._seq(), "file": f"views/{name}", "ok": ok,
                                                     "reasons": gate.reasons or ([] if ok else ["BLUR_OUTLIER"]),
                                                     "corners": gate.n_corners,
                                                     "saturated": round(gate.saturated_frac, 5),
                                                     "anisotropy": round(gate.edge.anisotropy, 3) if gate.edge else None,
                                                     "edge_sigma": round(gate.edge.sigma_px, 3) if gate.edge else None})
                    first = records[idx]["attempts"][-2]
                    first["reasons"] = first["reasons"] + ["BLUR_OUTLIER"]
                    first["ok"] = False          # refused after the fact: counted as a retake
                    if ok:
                        views[idx] = View(pose.index, pose.label, pose.holdout, ids, corners)
                        sigmas[idx] = gate.edge.sigma_px
                    else:
                        views.pop(idx, None)
                        sigmas.pop(idx, None)
                        records[idx]["accepted"] = False

        accepted = [views[k] for k in sorted(views)]
        n_cal = sum(1 for v in accepted if not v.holdout)
        sharp_sigma = float(np.median([sigmas[v.index] for v in accepted if v.index in sigmas])) if sigmas else float("nan")
        log.add("capture", f"{len(accepted)} vues retenues sur {len(self.plan)} prévues")

        # 5. calibrate ----------------------------------------------------------------------------------
        np.savez_compressed(unit_dir / "corners.npz",
                            **{f"v{v.index:02d}_ids": v.ids for v in accepted},
                            **{f"v{v.index:02d}_xy": v.corners for v in accepted})   # full precision, re-runnable offline
        try:
            cal = self._timed(log, lambda: calibrate(accepted, self.board, self.p.nominal.size, self.p.nominal,
                                                     self.p.fix_k3))
        except (ValueError, cv2.error) as e:
            # No geometry, but what was measured without it still counts: a dusty sensor is rejected.
            log.add("calibrate", f"calibration impossible : {e}", "error")
            checks = [Check("VIEWS", "Vues utilisées par le solveur", "validity", n_cal, f">= {L['min_views']}", False)]
            checks += image_checks(sharp_sigma * ERF_10_90, flat, L)
            self._erase(log)
            return self._finish(serial, verdict_of(checks), checks, None, flat, sharp_sigma, records, log, t_start,
                                unit_dir, {})
        log.add("calibrate", f"erreur de reprojection {cal.rms_px:.3f} px, validation {cal.holdout_rms_px:.3f} px, "
                             f"couverture {cal.coverage * 100:.0f} %")

        # 6. judge --------------------------------------------------------------------------------------
        verdict, checks = evaluate(cal, self.p.nominal, sharp_sigma * ERF_10_90, flat, L, cal.n_views)
        codes = failure_codes(checks)
        log.add("judge", f"{verdict}" + (f" : {', '.join(codes)}" if codes else ""),
                "info" if verdict == PASS else "error" if verdict == FAIL else "warn")

        # 7-8. files, write and read back -------------------------------------------------------------
        files = {}
        files["opencv"] = write_opencv_yaml(unit_dir / "camera_opencv.yaml", serial, cal)
        files["kalibr"] = write_kalibr(unit_dir / "camchain_kalibr.yaml", serial, cal)
        if verdict == PASS:
            blob = calibration_blob(serial, cal, self.p, self.software, self.timestamp)
            self.camera.write_calibration(blob)
            back = self.camera.read_calibration()
            same = back == blob
            log.add("write", f"calibration écrite dans le module et relue : sha256 {hashlib.sha256(blob).hexdigest()[:12]}"
                             + (" identique" if same else " DIFFÉRENT"), "info" if same else "error")
            if same:
                (unit_dir / "calibration.json").write_bytes(blob)
                files["calibration"] = "calibration.json"
            else:
                verdict = RETEST
                log.add("write", "relecture différente : module renvoyé en reprise", "error")
                self._erase(log)
        else:
            self._erase(log)     # a module that does not pass must not leave with an older, valid-looking file
        return self._finish(serial, verdict, checks, cal, flat, sharp_sigma, records, log, t_start, unit_dir, files)

    # ------------------------------------------------------------------------------------------------
    def _seq(self) -> int:
        """Capture counter, reset for each unit: lets an auditor line up each frame with the bench log."""
        self._capture_seq += 1
        return self._capture_seq

    def _erase(self, log: StepLog) -> None:
        self.camera.write_calibration(b"")
        log.add("write", "calibration du module effacée (module non conforme ou non mesuré)")

    def _detect_and_gate(self, img):
        ids, corners = self.board.detect(img)
        gate = gate_frame(img, self.board, ids, corners, self.p.limits)
        return ids, corners, gate

    def _timed(self, log: StepLog, fn):
        t0 = time.perf_counter()
        out = fn()
        log.compute_s += time.perf_counter() - t0
        return out

    def _finish(self, serial, verdict, checks, cal, flat, sharp_sigma, records, log, t_start, unit_dir, files) -> dict:
        cycle = self.clock.now() - t_start + log.compute_s
        rec = {
            "serial": serial,
            "verdict": verdict,
            "failures": failure_codes(checks) if checks else [],
            "checks": [c.to_dict() for c in checks],
            "calibration": None if cal is None else {
                "intrinsics": cal.intrinsics.to_dict(), "sigma": cal.sigma, "rms_px": cal.rms_px,
                "holdout_rms_px": cal.holdout_rms_px, "coverage": cal.coverage, "coverage_grid": cal.coverage_grid,
                "n_views": cal.n_views, "n_corners": cal.n_corners, "dropped_views": cal.dropped_views,
                "per_view": cal.per_view},
            "sharpness": {"edge_sigma_px": sharp_sigma, "edge_width_px": sharp_sigma * ERF_10_90,
                          "mtf50_cpp": MTF50_K / sharp_sigma if sharp_sigma == sharp_sigma else None},
            "flat": {"relative_illumination": flat.relative_illumination, "blemishes": flat.blemishes,
                     "hot_pixels": flat.hot_pixels, "hot_pixel_list": flat.hot_pixel_list[:60], "mean_dn": flat.mean_dn},
            "views": [records[k] for k in sorted(records)],
            "events": log.events,
            "cycle_time_s": round(cycle, 2),
            "compute_s": round(log.compute_s, 2),
            "station": self.station_id,
            "software": self.software,
            "product": self.p.id,
            "limits_sha256": self.p.sha256,
            "target": {"id": self.p.board.target_id, "fingerprint": self.p.board.fingerprint()},
            "timestamp": self.timestamp,
            "files": files,
        }
        cert = {k: rec[k] for k in ("serial", "verdict", "failures", "checks", "station", "software", "product",
                                    "limits_sha256", "target", "timestamp", "cycle_time_s")}
        if cal is not None:
            cert["intrinsics"] = cal.intrinsics.to_dict()
            cert["sigma"] = cal.sigma
        cert["files_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted([*unit_dir.glob("*.png"), *unit_dir.glob("*.npz")])}
        cert_bytes = json.dumps(cert, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8")
        (unit_dir / "certificate.json").write_bytes(cert_bytes)
        rec["files"]["certificate"] = "certificate.json"
        rec["certificate_sha256"] = hashlib.sha256(cert_bytes).hexdigest()
        tmp = unit_dir / "unit.json.tmp"
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        tmp.replace(unit_dir / "unit.json")
        return rec
