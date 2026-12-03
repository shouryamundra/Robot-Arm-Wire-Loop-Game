"""Find the path that takes the donut off an unknown bent tube, from a RealSense RGB-D frame.

Method A  tube_depth.trace_tube_depth            depth only; fast; needs depth on the tube
Method B  tube_silhouette.trace_tube_silhouette  needs a tube mask; works where depth is missing
Then      planner.plan_slide                     slide path + clearance check
Helper    donut_fit.fit_donut                    donut pose from depth if only a rough position is known
"""
from .combine import choose_estimate
from .depth_filters import FILTERS
from .dimensions import Dimensions
from .masks import depth_mask
from .tube_joint import JointConfig, fit_joint
from .donut_fit import fit_donut
from .estimates import SlidePlan, TubeEstimate
from .geometry import Camera, Donut
from .pipelines import ESTIMATORS, PRESETS, REFINERS, Observation, Pipeline, describe, get
from .planner import PlanConfig, plan_slide, true_clearance
from .refine import polish
from .scene import Frame, Plane, SceneConfig, fit_plane, fuse_depth_frames
from .tube_depth import TraceConfig, trace_tube_depth
from .tube_global import GlobalConfig, trace_tube_global
from .tube_silhouette import SilhouetteConfig, trace_tube_silhouette
