"""Camera model, donut model and small vector helpers.

Units are metres. Camera frame is OpenCV's: x right, y down, z forward.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The donut at FULL size (Donut.STL / drawing): OD 100 mm, ID 50 mm, 25 mm thick, modelled as a torus.
# The robot test objects are HALF size: pass scale=0.5 to Donut (and to fit_donut); everything else follows from it.
RING_R = 0.0375   # major radius: distance from the donut axis to the centre of its cross-section
RING_r = 0.0125   # minor radius: radius of that cross-section
HOLE_R = RING_R - RING_r  # 0.025: radius of the hole the tube passes through


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def perpendicular(axis) -> np.ndarray:
    """Some unit vector perpendicular to `axis`."""
    axis = unit(axis)
    helper = [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0]
    return unit(np.cross(axis, helper))


@dataclass(frozen=True)
class Camera:
    """Pinhole camera. `width`/`height` are the depth image size."""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_matrix(cls, K, width: int, height: int) -> "Camera":
        K = np.asarray(K, dtype=float)
        return cls(K[0, 0], K[1, 1], K[0, 2], K[1, 2], width, height)

    @classmethod
    def d435_640x360(cls) -> "Camera":
        """RealSense D435 colour FOV (69 deg wide) at 640x360. For real data use the camera's own intrinsics."""
        return cls(465.5, 465.5, 320.0, 180.0, 640, 360)

    def project(self, points: np.ndarray) -> np.ndarray:
        """(N,3) camera-frame points -> (N,2) pixel coordinates (u, v)."""
        p = np.atleast_2d(points)
        return np.stack([self.fx * p[:, 0] / p[:, 2] + self.cx, self.fy * p[:, 1] / p[:, 2] + self.cy], axis=1)

    def to_points(self, u, v, z) -> np.ndarray:
        """Pixel coordinates and depth (same shapes) -> (..., 3) camera-frame points."""
        u, v, z = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(z, float))
        return np.stack([(u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z], axis=-1)

    def depth_to_points(self, depth_m: np.ndarray, box=None, stride: int = 1) -> np.ndarray:
        """Back-project valid (> 0) depth pixels inside box = (x0, y0, x1, y1) into (N,3) points."""
        x0, y0, x1, y1 = box if box is not None else (0, 0, self.width, self.height)
        v, u = np.mgrid[y0:y1:stride, x0:x1:stride]
        z = depth_m[y0:y1:stride, x0:x1:stride]
        ok = z > 0
        return self.to_points(u[ok], v[ok], z[ok])

    def window_around(self, centre, radius: float, margin: int = 4):
        """Pixel box (x0, y0, x1, y1) that surely contains everything within `radius` of a 3D point."""
        u, v = self.project(centre)[0]
        half = int(radius * self.fx / max(centre[2] - 0.5 * radius, 0.3)) + margin
        return (max(int(u) - half, 0), max(int(v) - half, 0),
                min(int(u) + half, self.width), min(int(v) + half, self.height))


@dataclass(frozen=True)
class Donut:
    """Donut pose: centre and unit axis (the sign of the axis does not matter, a torus is symmetric).
    `scale` is the donut's size relative to the full-size one (0.5 = the half-size test objects). All length settings of the
    methods that are tied to the object's size (step sizes, windows, margins) are multiplied by it."""
    centre: np.ndarray
    axis: np.ndarray
    scale: float = 1.0
    R_major: float | None = None     # measured ring dimensions (m); None = the full-size constants times `scale`
    r_minor: float | None = None

    @property
    def R(self) -> float:
        """Major radius in metres (axis to the middle of the ring's cross-section)."""
        return self.R_major if self.R_major is not None else RING_R * self.scale

    @property
    def r(self) -> float:
        """Minor radius in metres (radius of the ring's cross-section)."""
        return self.r_minor if self.r_minor is not None else RING_r * self.scale

    def __post_init__(self):
        object.__setattr__(self, "centre", np.asarray(self.centre, dtype=float))
        object.__setattr__(self, "axis", unit(self.axis))

    def torus_distance(self, points: np.ndarray) -> np.ndarray:
        """Signed distance from (N,3) points to the donut surface (negative inside the solid)."""
        v = points - self.centre
        along = v @ self.axis
        radial = np.sqrt(np.maximum((v * v).sum(axis=1) - along ** 2, 0.0))
        return np.sqrt((radial - self.R) ** 2 + along ** 2) - self.r

    def core_circle(self, n: int = 72) -> np.ndarray:
        """(n,3) points on the circle of radius RING_R around the axis (the donut's 'spine')."""
        u = perpendicular(self.axis)
        w = np.cross(self.axis, u)
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return self.centre + self.R * (np.outer(np.cos(a), u) + np.outer(np.sin(a), w))


def ring_spines(centres: np.ndarray, axes: np.ndarray, n: int = 72, R: float = RING_R) -> np.ndarray:
    """Many donuts at once: (B,3) centres and (B,3) unit axes -> (B,n,3) points on each donut's spine circle of radius R."""
    helper = np.where((np.abs(axes[:, 0]) < 0.9)[:, None], [[1.0, 0, 0]], [[0, 1.0, 0]])
    u = np.cross(axes, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(axes, u)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return centres[:, None, :] + R * (np.cos(a)[None, :, None] * u[:, None, :] + np.sin(a)[None, :, None] * w[:, None, :])
