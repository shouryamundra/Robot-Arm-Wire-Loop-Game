"""Shared data types. Everything geometric is in metres, in the DEPTH camera frame (OpenCV convention: x right, y down, z forward)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Camera:
    fx: float; fy: float; cx: float; cy: float; width: int; height: int

    @classmethod
    def from_K(cls, K, width: int, height: int) -> "Camera":
        K = np.asarray(K, float); return cls(K[0, 0], K[1, 1], K[0, 2], K[1, 2], width, height)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def points(self, depth_m: np.ndarray) -> np.ndarray:
        """(H,W) depth -> (H,W,3) camera-frame points (invalid pixels keep z=0)."""
        v, u = np.mgrid[0:depth_m.shape[0], 0:depth_m.shape[1]].astype(np.float32)
        return np.stack([(u - self.cx) / self.fx * depth_m, (v - self.cy) / self.fy * depth_m, depth_m], -1)

    def project(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X); return np.stack([self.fx * X[:, 0] / X[:, 2] + self.cx, self.fy * X[:, 1] / X[:, 2] + self.cy], 1)


@dataclass
class Observation:
    """What the sensor gave us. No rod shape, no STL, ever."""
    camera: Camera
    depth_m: np.ndarray                              # fused depth, 0 = invalid
    depth_frames: list | None = None                 # raw per-frame depths (only for methods that fuse themselves)
    color_bgr: np.ndarray | None = None              # colour registered into the depth frame (can ghost thin objects on the D435)
    ir_left: np.ndarray | None = None                # left IR image (the depth camera's own image; use for overlays)
    meta: dict = field(default_factory=dict)         # camera name, rod name, depth source, ... (and for synthetic scenes: nothing about the truth)
    _pts: np.ndarray | None = field(default=None, repr=False)

    def points(self) -> np.ndarray:
        if self._pts is None: self._pts = self.camera.points(self.depth_m)
        return self._pts

    @property
    def valid(self) -> np.ndarray:
        return self.depth_m > 0


@dataclass(frozen=True)
class ObjectSpec:
    """Physical priors that are allowed: donut size (from the rules) and the rod's largest size. Never the rod's shape."""
    name: str
    scale: float                       # rod/donut size relative to the rule objects (1.0 = full size, 0.5 = lab half size); scales step sizes
    donut_outer_r: float               # outer radius of the donut AS IT APPEARS IN THE SCENE (m)
    donut_inner_r: float               # hole radius (m)
    donut_thickness: float             # height of the donut lying on its side (m)
    max_height: float                  # rod height above the plate (m)
    max_width: float                   # rod horizontal extent (m)
    rod_diameter: tuple | None = None  # (min, max) if known
    colour_hsv: tuple = ((18, 100, 80), (36, 255, 255))   # donut colour range for the colour locator (OpenCV HSV)

    @classmethod
    def custom(cls, outer_d: float, inner_d: float, thickness: float, rod_d: float | None = None, name: str = "custom",
               max_height: float = 0.456, max_width: float = 0.25, hsv: tuple | None = None) -> "ObjectSpec":
        """Donut given by its measured diameters (m). rod_d is optional: if None the rod radius is measured from the depth data.
        scale (only used for step sizes) = donut outer radius / the rule donut's 50 mm."""
        rd = None if rod_d is None else (0.9 * rod_d, 1.1 * rod_d)
        return cls(name, outer_d / 2 / 0.05, outer_d / 2, inner_d / 2, thickness, max_height, max_width, rd, hsv or cls.colour_hsv)

    @classmethod
    def from_file(cls, path: str) -> "ObjectSpec":
        """JSON with metres: {"outer_d":..,"inner_d":..,"thickness":..,"rod_d":null,"max_height":..,"max_width":..,"hsv":[[h,s,v],[h,s,v]]}."""
        import json
        d = json.load(open(path)); d.setdefault("name", path.rsplit("/", 1)[-1].removesuffix(".json"))
        if d.get("hsv"): d["hsv"] = tuple(tuple(x) for x in d["hsv"])
        return cls.custom(**d)

    @property
    def ring_R(self) -> float:   # torus major radius (axis to the middle of the cross-section)
        return (self.donut_outer_r + self.donut_inner_r) / 2

    @property
    def ring_r(self) -> float:   # torus minor radius
        return (self.donut_outer_r - self.donut_inner_r) / 2

    # ARC Events Manual v1.0, Objective C: donut OD 100 / ID 50 / 25 thick; 456 mm zig-zag pole on a 250 mm plate (pole diameter not given).
    @classmethod
    def rule_full(cls) -> "ObjectSpec":
        return cls("rule_full", 1.0, 0.050, 0.025, 0.025, 0.456, 0.250)

    @classmethod
    def lab_half(cls) -> "ObjectSpec":
        return cls("lab_half", 0.5, 0.025, 0.0125, 0.0125, 0.228, 0.130, (0.009, 0.011))

    @classmethod
    def lab_tape_roll(cls) -> "ObjectSpec":
        """The dataset: half-size rod, yellow TAPE ROLL as donut stand-in (outer R ~3.5 cm, ~2 cm tall; hole radius NOT measured, 2 cm assumed)."""
        return cls("lab_tape_roll", 0.5, 0.035, 0.020, 0.020, 0.250, 0.130, (0.009, 0.011))


@dataclass
class BaseFrame:
    """Plane frame: n = up (toward the camera), c0 a point on the plane, A rows = (e1, e2, up) expressed in the camera frame."""
    n: np.ndarray; c0: np.ndarray; A: np.ndarray

    def coords(self, P: np.ndarray) -> np.ndarray:
        return (P - self.c0) @ self.A.T

    def to_camera(self, q: np.ndarray) -> np.ndarray:
        return self.c0 + np.atleast_2d(q) @ self.A

    @classmethod
    def from_normal(cls, n, c0) -> "BaseFrame":
        n = np.asarray(n, float); n = n / np.linalg.norm(n); e1 = np.cross(n, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        return cls(n, np.asarray(c0, float), np.stack([e1, e2, n], 0))


@dataclass
class DonutPose:
    locator: str
    frame: BaseFrame
    xy: np.ndarray                     # donut axis position in plane coords (e1, e2)
    radius: float                      # outer radius as found
    top: float                         # height of the donut's top face above the plane
    body: np.ndarray                   # HxW bool: pixels belonging to the donut body (never rod)
    meta: dict = field(default_factory=dict)

    @property
    def start(self) -> np.ndarray:
        """Centre of the donut's top face, camera frame (where the rod leaves the donut)."""
        return self.frame.to_camera(np.array([self.xy[0], self.xy[1], self.top]))[0]

    @property
    def centre(self) -> np.ndarray:
        """Donut centre (half its height above the plane), camera frame."""
        return self.frame.to_camera(np.array([self.xy[0], self.xy[1], self.top / 2]))[0]

    @property
    def axis(self) -> np.ndarray:
        return self.frame.n


@dataclass
class Centerline:
    """Rod axis from the donut toward the free end, camera frame, roughly 4 mm apart."""
    points: np.ndarray
    radius: float | np.ndarray = float("nan")
    meta: dict = field(default_factory=dict)
    rod_mask: np.ndarray | None = None                # pixels that supported the estimate, for overlays

    @property
    def ok(self) -> bool:
        return len(self.points) >= 4

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum()) if len(self.points) > 1 else 0.0


@dataclass
class Trajectory:
    """Donut poses that slide it up the rod and past the free end (camera frame)."""
    centres: np.ndarray; axes: np.ndarray; clearance: np.ndarray
    feasible: bool; reason: str = ""; meta: dict = field(default_factory=dict)

    @property
    def min_clearance(self) -> float:
        return float(self.clearance.min()) if len(self.clearance) else float("nan")
