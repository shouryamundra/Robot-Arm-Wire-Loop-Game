"""Adapters for the legacy ring_on_tube library (src/squiggle/_legacy/tube_extract): every 'estimator.filter+refiner' spec becomes a squiggle estimator.
They take the donut pose from a squiggle locator and the depth frames from the Observation (30 raw frames when loaded with frames=True, else the one fused depth).
ORACLE refiners 'model' and 'planar' use the rod STL / its flatness: they are registered with the suffix '!oracle' and are NOT deployable
(the competition gives no STL). They exist only to reproduce the old best-looking number and for scoring comparisons."""
from __future__ import annotations

import numpy as np

from .._legacy.tube_extract import Camera as LCamera, Dimensions, Donut as LDonut, TubeEstimate
from .._legacy.tube_extract import pipelines as lp
from ..registry import ESTIMATORS
from ..types import Centerline, DonutPose, ObjectSpec, Observation

LEGACY_SPECS = ["trace.single", "trace.median", "global.single", "global.median", "global.median+polish", "global.median+jointd",
                "global.median+polish+jointd", "rod.single", "rod.median", "rod.median+polish", "silhouette.median", "select.median+joint"]
ORACLE_SPECS = ["rod.median+model", "rod.median+planar"]


def _make(spec_str: str):
    pipe = lp.get(spec_str)

    def estimator(obs: Observation, donut: DonutPose, spec: ObjectSpec) -> Centerline:
        cam = LCamera(obs.camera.fx, obs.camera.fy, obs.camera.cx, obs.camera.cy, obs.camera.width, obs.camera.height)
        frames = obs.depth_frames if obs.depth_frames else [obs.depth_m]
        scene = Dimensions(spec.max_height, spec.max_width, spec.rod_diameter).scene_config()
        lobs = lp.Observation(frames, cam, obs.color_bgr, "depth", scene)
        ldonut = LDonut(donut.centre, donut.axis, spec.scale)
        tube = pipe.run(lobs, ldonut, np.random.default_rng(0))
        pts = np.asarray(tube.forward)
        return Centerline(pts, tube.radius, dict(quality=tube.quality, legacy_ok=tube.ok, base_reached=tube.base_reached))
    estimator.__doc__ = f"legacy pipeline {spec_str}"
    return estimator


for _s in LEGACY_SPECS: ESTIMATORS.register("legacy:" + _s)(_make(_s))
for _s in ORACLE_SPECS: ESTIMATORS.register("legacy:" + _s + "!oracle")(_make(_s))
