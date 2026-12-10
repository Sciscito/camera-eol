"""Simulated bench: modules with known truth, a robot that sometimes shakes, a target that can glare.

Everything that is 'truth' lives here. The station only ever receives a CameraDevice, a Positioner
and a Lighting: it cannot read the truth, it has to measure it.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from .board import Board, BoardSpec
from .camera import Intrinsics
from .hal import CameraDevice, Clock, Lighting, Positioner
from .poses import BenchPose
from .render import (Disturbance, Exposure, Optics, RayCache, TexturePyramid, expose, flat_field, render_target,
                     shading_map)

# defect type -> product criteria expected to catch it
DEFECTS = {
    "lens_decenter": {"label": "Objectif décentré dans son support", "expect": ["PP_OFFSET"]},
    "tilted_lens": {"label": "Lentille basculée (distorsion tangentielle)", "expect": ["TANGENTIAL"]},
    "focal_spacer": {"label": "Mauvaise cale / tirage optique", "expect": ["FOCAL"]},
    "wrong_lens": {"label": "Mauvaise référence d'objectif", "expect": ["K1", "K2", "FOCAL"]},
    "defocus": {"label": "Mise au point ratée (bague mal collée)", "expect": ["SHARPNESS"]},
    "sensor_dust": {"label": "Poussière sur le capteur", "expect": ["BLEMISH"]},
    "hot_pixels": {"label": "Capteur avec pixels chauds", "expect": ["HOT_PIXELS"]},
    "vignetting": {"label": "Filtre IR ou pare-soleil mal placé (vignettage)", "expect": ["SHADING"]},
}


@dataclass
class ModuleTruth:
    serial: str
    intrinsics: dict
    blur_sigma_px: float
    shading_a: float
    dust: list = field(default_factory=list)
    hot_pixels: list = field(default_factory=list)
    defects: list = field(default_factory=list)      # [{"type", "severity", "detail"}]
    seed: int = 0

    def intr(self) -> Intrinsics:
        return Intrinsics.from_dict(self.intrinsics)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModuleTruth":
        return cls(**d)


def nominal_module(serial: str, nominal: Intrinsics, rng: np.random.Generator) -> ModuleTruth:
    """A good part: the normal manufacturing spread of a well-controlled line."""
    fx = nominal.fx * (1 + rng.normal(0, 0.004))
    intr = Intrinsics(nominal.width, nominal.height, fx, fx * (1 + rng.normal(0, 0.0006)),
                      nominal.cx + rng.normal(0, 3.2), nominal.cy + rng.normal(0, 3.2),
                      nominal.k1 + rng.normal(0, 0.007), nominal.k2 + rng.normal(0, 0.005),
                      rng.normal(0, 0.0003), rng.normal(0, 0.0003), 0.0)
    hot = rng.integers([8, 8], [nominal.width - 8, nominal.height - 8], size=(int(rng.poisson(2)), 2))
    return ModuleTruth(serial, intr.to_dict(), float(rng.uniform(0.45, 0.65)), float(rng.normal(0.33, 0.025)),
                       [], hot.tolist(), [], int(rng.integers(1 << 31)))


def apply_defect(m: ModuleTruth, kind: str, severity: float, rng: np.random.Generator) -> ModuleTruth:
    """Inject one defect. severity 1.0 = clearly out of specification; 0.5 = near the limit."""
    if kind not in DEFECTS:
        raise ValueError(f"unknown defect '{kind}', expected one of {sorted(DEFECTS)}")
    d = dict(m.intrinsics)
    detail = ""
    if kind == "lens_decenter":
        r = (12.0 + rng.uniform(4, 12)) * severity
        a = rng.uniform(0, 2 * np.pi)
        d["cx"] += r * np.cos(a)
        d["cy"] += r * np.sin(a)
        detail = f"centre optique décalé de {r:.1f} px"
    elif kind == "tilted_lens":
        mag = (0.0020 + rng.uniform(0.0012, 0.0030)) * severity
        a = rng.uniform(0, 2 * np.pi)
        d["p1"], d["p2"] = mag * np.cos(a), mag * np.sin(a)
        detail = f"tangentielle {mag:.4f}"
    elif kind == "focal_spacer":
        rel = (0.015 + rng.uniform(0.008, 0.02)) * severity * rng.choice([-1, 1])
        d["fx"] *= 1 + rel
        d["fy"] *= 1 + rel
        detail = f"focale {rel * 100:+.1f} %"
    elif kind == "wrong_lens":
        d["k1"] = -0.28 - (0.04 + rng.uniform(0.02, 0.05)) * severity
        d["k2"] = 0.07 + 0.03 * severity
        d["fx"] *= 0.985
        d["fy"] *= 0.985
        detail = f"k1 = {d['k1']:.3f}"
    elif kind == "defocus":
        m.blur_sigma_px = float(0.6 + (0.6 + rng.uniform(0.1, 0.6)) * severity)
        detail = f"flou sigma {m.blur_sigma_px:.2f} px"
    elif kind == "sensor_dust":
        k = int(rng.integers(1, 4))
        W, H = d["width"], d["height"]
        m.dust = [[float(rng.uniform(60, W - 60)), float(rng.uniform(60, H - 60)), float(rng.uniform(3.5, 8.0)),
                   float(rng.uniform(0.16, 0.35) * min(1.0, severity))] for _ in range(k)]
        detail = f"{k} particule(s)"
    elif kind == "hot_pixels":
        n = int((60 + rng.integers(0, 140)) * severity)
        W, H = d["width"], d["height"]
        m.hot_pixels = rng.integers([8, 8], [W - 8, H - 8], size=(n, 2)).tolist()
        detail = f"{n} pixels chauds"
    elif kind == "vignetting":
        m.shading_a = float(0.33 + (0.35 + rng.uniform(0.1, 0.4)) * severity)
        detail = f"éclairement des coins {1 / (1 + m.shading_a) ** 2:.2f}"
    m.intrinsics = d
    m.defects.append({"type": kind, "severity": float(severity), "detail": detail})
    return m


# ------------------------------------------------------------------------------------------------- devices

@dataclass
class BenchFaults:
    """Bench-side problems: they must be caught and handled without blaming the module."""
    motion_blur_prob: float = 0.07       # robot not settled when the frame is taken
    glare_prob: float = 0.05             # specular reflection on the target at some angles
    target_stretch: tuple[float, float] = (1.0, 1.0)   # printed target scale error in x, y


class SimClock(Clock):
    def __init__(self):
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def wait(self, seconds: float) -> None:
        self.t += seconds


class SimWorld:
    def __init__(self, module: ModuleTruth, board_spec: BoardSpec, faults: BenchFaults, clock: SimClock):
        self.module = module
        self.board_spec = board_spec
        self.rng = np.random.default_rng(module.seed)
        self.intr = module.intr()
        self.rays = RayCache(self.intr)
        board = Board(board_spec)
        tex, ppm = board.texture()
        self.tex = TexturePyramid(tex, ppm, board_spec.margin_m, faults.target_stretch)
        self.optics = Optics(module.blur_sigma_px, module.shading_a, [tuple(x) for x in module.dust],
                             np.array(module.hot_pixels, dtype=int).reshape(-1, 2))
        self.shading = shading_map(self.intr, module.shading_a)
        self.exposure = Exposure()
        self.faults = faults
        self.clock = clock
        self.pose: BenchPose | None = None
        self.R = None
        self.t = None
        self.mode = "target"
        self.settled = True
        self.storage = b""
        self.log: list = []   # what actually happened on the bench (for the report, never for the station)


class SimCamera(CameraDevice):
    def __init__(self, world: SimWorld):
        self.w = world

    def serial_number(self) -> str:
        return self.w.module.serial

    def resolution(self) -> tuple[int, int]:
        return self.w.intr.size

    def capture(self) -> np.ndarray:
        w = self.w
        w.clock.wait(0.05)  # exposure + USB transfer
        if w.mode == "flat":
            return flat_field(w.intr, w.optics, w.exposure, w.rng)
        dist = Disturbance()
        events = []
        if not w.settled:
            a = w.rng.uniform(0, 2 * np.pi)
            L = w.rng.uniform(2.0, 4.0)
            dist.motion_px = (L * np.cos(a), L * np.sin(a))
            events.append(f"flou de bougé {L:.1f} px")
        if w.rng.random() < w.faults.glare_prob:
            # specular reflection of the lamp on the target surface
            spot = np.array([w.rng.uniform(0.25, 0.75) * w.board_spec.width_m,
                             w.rng.uniform(0.25, 0.75) * w.board_spec.height_m, 0.0])
            px = w.intr.project((w.R @ spot + w.t)[None, :])[0]
            dist.glare = (float(px[0]), float(px[1]), w.rng.uniform(22, 40), w.rng.uniform(0.9, 1.4))
            events.append("reflet sur la mire")
        w.log.append({"t": w.clock.now(), "pose": w.pose.label if w.pose else None, "events": events})
        ss = render_target(w.rays, w.R, w.t, w.tex)
        return expose(ss, w.intr, w.optics, w.exposure, dist, w.rng, w.shading)

    def write_calibration(self, blob: bytes) -> None:
        self.w.clock.wait(0.12)
        self.w.storage = bytes(blob)

    def read_calibration(self) -> bytes:
        self.w.clock.wait(0.05)
        return self.w.storage


class SimPositioner(Positioner):
    """Robot presenting the target. Repeatability +-0.3 mm / 0.1 deg; occasionally not settled in time."""

    def __init__(self, world: SimWorld):
        self.w = world
        self.last = None

    def move_to(self, pose: BenchPose) -> None:
        w = self.w
        travel = 0.9 if self.last is None else 0.6 + 0.8 * min(1.0, float(np.linalg.norm(pose.t() - self.last.t())) / 0.3)
        w.clock.wait(travel)
        jitter_r = w.rng.normal(0, np.radians(0.1), 3)
        jitter_t = w.rng.normal(0, 0.0003, 3)
        import cv2
        R = cv2.Rodrigues(jitter_r)[0] @ pose.R()
        w.pose, w.R, w.t = pose, R, pose.t() + jitter_t
        w.settled = False
        self.last = pose

    def settle(self) -> None:
        w = self.w
        w.clock.wait(0.25)
        w.settled = w.rng.random() >= w.faults.motion_blur_prob


class SimLighting(Lighting):
    def __init__(self, world: SimWorld):
        self.w = world

    def target_mode(self) -> None:
        self.w.clock.wait(0.2)
        self.w.mode = "target"

    def flat_field_mode(self) -> None:
        self.w.clock.wait(0.6)  # light panel swings in front of the lens
        self.w.mode = "flat"


def make_devices(module: ModuleTruth, board_spec: BoardSpec, faults: BenchFaults | None = None):
    clock = SimClock()
    world = SimWorld(module, board_spec, faults or BenchFaults(), clock)
    return SimCamera(world), SimPositioner(world), SimLighting(world), clock, world


def truth_json(modules: list[ModuleTruth]) -> str:
    return json.dumps([m.to_dict() for m in modules], indent=1, ensure_ascii=False)
