"""Named perception pipelines, so any combination can be A/B tested by name.

A pipeline is   depth filter  ->  estimator  ->  refiners   and is written as a spec string:

    <estimator>.<depth filter>[+<refiner>[+<refiner>...]]          e.g.  global.median+polish+joint

Everything takes the same inputs and returns the same TubeEstimate, so the planner, the benchmark and the live UI do not
care which combination produced it. To add a variant: write one function with the right signature and add it to the
dictionary.

  depth filters   frames -> one depth frame                      (tube_extract/depth_filters.py)
  estimators      frame, donut, context -> TubeEstimate          ESTIMATORS below
  refiners        tube, frame, donut, context -> TubeEstimate    REFINERS below

The context carries the tube mask for the silhouette variants (an image, or the string "depth" to derive one from the
depth image, or None), the random generator, and the SceneConfig (where to look; built from the known squiggle size).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .combine import choose_estimate
from .depth_filters import FILTERS, DepthFilter
from .estimates import TubeEstimate
from .geometry import Camera, Donut
from .masks import depth_mask
from .planar import planar
from .rod_model import model_refiner
from .tube_rod import support_plane
from .refine import polish
from .scene import Frame, SceneConfig
from .tube_depth import trace_tube_depth
from .tube_global import trace_tube_global
from .tube_joint import fit_joint
from .tube_silhouette import trace_tube_silhouette
from .tube_rod import trace_tube_rod


@dataclass
class Observation:
    """What the camera gave us: several depth frames of the static scene (metres, 0 = missing), optional colour, an
    optional tube mask ("depth" = derive it from depth), and where to look (SceneConfig, from the known squiggle size)."""
    depth_frames: Sequence[np.ndarray]
    camera: Camera
    color_bgr: np.ndarray | None = None
    mask: "np.ndarray | str | None" = None
    scene: SceneConfig = field(default_factory=SceneConfig)


@dataclass
class Context:
    mask: "np.ndarray | str | None"
    rng: np.random.Generator
    scene: SceneConfig


Estimator = Callable[[Frame, Donut, Context], TubeEstimate]
Refiner = Callable[[TubeEstimate, Frame, Donut, Context], TubeEstimate]


def _mask_of(frame: Frame, donut: Donut, ctx: Context):
    """The tube mask as an image, deriving it from depth if asked to; None if there is none."""
    if isinstance(ctx.mask, str):
        return depth_mask(frame, donut, ctx.scene, rng=ctx.rng) if ctx.mask == "depth" else None
    return ctx.mask


def _no_mask(method: str, donut: Donut) -> TubeEstimate:
    return TubeEstimate(method, donut.centre[None], 0, 0.009, False, {"failed": "this variant needs a tube mask"})


# ------------------------------------------------------------------ estimators
def _trace(frame, donut, ctx):
    return trace_tube_depth(frame, donut, scene_cfg=ctx.scene, rng=ctx.rng)


def _global(frame, donut, ctx):
    return trace_tube_global(frame, donut, scene_cfg=ctx.scene, rng=ctx.rng)


def _silhouette(frame, donut, ctx):
    mask = _mask_of(frame, donut, ctx)
    return _no_mask("B-silhouette", donut) if mask is None else trace_tube_silhouette(frame, donut, mask, rng=ctx.rng)


def _select(frame, donut, ctx):
    """Global path and silhouette, whichever agrees and reaches further (needs a mask; without one, just global)."""
    glob = trace_tube_global(frame, donut, scene_cfg=ctx.scene, rng=ctx.rng)
    mask = _mask_of(frame, donut, ctx)
    if mask is None:
        return glob
    return choose_estimate(glob, trace_tube_silhouette(frame, donut, mask, rng=ctx.rng), agree_dist=0.015 * donut.scale)[0]


def _rod(frame, donut, ctx):
    return trace_tube_rod(frame, donut, scene_cfg=ctx.scene, rng=ctx.rng)


ESTIMATORS: dict[str, Estimator] = {
    "rod": _rod,                # Method R: tube footprint in depth from the donut centre only (local plane, geodesic path)
    "trace": _trace,            # Method A: step-by-step tracing along the tube in depth
    "global": _global,          # Method A2: cheapest path through the whole point cloud, jumps over gaps
    "silhouette": _silhouette,  # Method B: trace the mask, lift to 3D (needs a mask)
    "select": _select,          # global vs silhouette, picked by agreement (uses a mask if given)
}


# ------------------------------------------------------------------ refiners
def _polish(tube, frame, donut, ctx):
    return polish(tube, frame, donut, rng=ctx.rng, scene_cfg=ctx.scene)


def _joint(tube, frame, donut, ctx):
    """One smooth tube fitted to depth AND mask (just depth if there is no mask)."""
    return fit_joint(frame, donut, tube, _mask_of(frame, donut, ctx), rng=ctx.rng, scene_cfg=ctx.scene)


def _joint_depth(tube, frame, donut, ctx):
    """One smooth tube fitted to the depth points only."""
    return fit_joint(frame, donut, tube, None, rng=ctx.rng, scene_cfg=ctx.scene)


def _model(tube, frame, donut, ctx):
    return model_refiner(tube, frame, donut, support_plane(frame, donut.centre, donut.scale, ctx.rng))


def _planar(tube, frame, donut, ctx):
    return planar(tube, frame, donut)


REFINERS: dict[str, Refiner] = {
    "model": _model,            # fit the known rod (STL) to the traced path: exact shape, exact depth (needs the rod to be the STL rod)
    "planar": _planar,          # the rod is flat (STL): put every path point's depth on the best-fit plane, along its own camera ray
    "polish": _polish,          # re-centre the curve on nearby depth points
    "joint": _joint,            # smooth spline + radius fitted to depth and mask together
    "jointd": _joint_depth,     # same, depth only
}


# ------------------------------------------------------------------ pipelines
@dataclass(frozen=True)
class Pipeline:
    spec: str
    filter_name: str
    depth_filter: DepthFilter
    estimator: Estimator
    refiners: tuple

    def run(self, obs: Observation, donut: Donut, rng: np.random.Generator | None = None) -> TubeEstimate:
        frame = Frame(self.depth_filter(obs.depth_frames), obs.camera, obs.color_bgr)
        return self.run_filtered(frame, donut, obs.mask, obs.scene, rng)

    def run_filtered(self, frame: Frame, donut: Donut, mask=None, scene: SceneConfig | None = None,
                     rng: np.random.Generator | None = None) -> TubeEstimate:
        """Everything after the depth filter; lets a caller filter once and share the result between pipelines."""
        ctx = Context(mask, rng or np.random.default_rng(0), scene or SceneConfig())
        tube = self.estimator(frame, donut, ctx)
        for refine in self.refiners:
            tube = refine(tube, frame, donut, ctx)
        return tube


def get(spec: str) -> Pipeline:
    """Build a pipeline from 'estimator.filter+refiner+refiner'."""
    head, *refiners = spec.split("+")
    try:
        estimator, filt = head.split(".")
        return Pipeline(spec, filt, FILTERS[filt], ESTIMATORS[estimator], tuple(REFINERS[r] for r in refiners))
    except (ValueError, KeyError) as e:
        raise KeyError(f"bad pipeline spec {spec!r} ({e!r}); available: {describe()}") from None


def describe() -> str:
    return (f"estimators {sorted(ESTIMATORS)}, depth filters {sorted(FILTERS)}, refiners {sorted(REFINERS)}; "
            f"spec = estimator.filter[+refiner...]")


# Ready-made lists to A/B test
PRESETS: dict[str, list[str]] = {
    "core": ["trace.single", "trace.median", "global.single", "global.median", "global.median+polish",
             "silhouette.median", "select.median+polish", "global.median+jointd", "global.median+polish+jointd",
             "select.median+joint", "select.median+polish+joint"],
    "filters": [f"global.{f}+polish" for f in FILTERS],
    "refiners": ["global.median", "global.median+polish", "global.median+jointd", "global.median+polish+jointd",
                 "global.median+joint", "global.median+polish+joint", "select.median", "select.median+polish",
                 "select.median+joint", "select.median+polish+joint"],
    # six different methods for the live robot test. The mask-using one derives its mask from depth (no SAM needed).
    "best": ["rod.median+model"],                   # the method that works on the real scene (see HOW_ROD_WORKS.md)
    "live": ["rod.median+model", "rod.median+polish", "rod.median", "rod.single", "trace.median", "global.median+jointd"],
    "live_old": ["trace.median", "global.median", "global.median+polish", "global.median+jointd", "select.median+joint",
                 "global.single+polish"],
    "live_extra": ["silhouette.median", "global.median+polish"],        # available as an unticked option in the live tool (weak with a depth-derived mask)
}
PRESETS["all"] = sorted({*PRESETS["core"], *PRESETS["filters"], *PRESETS["refiners"]})
