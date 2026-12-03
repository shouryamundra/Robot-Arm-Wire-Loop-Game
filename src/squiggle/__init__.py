"""squiggle: perceive an unknown zig-zag rod with a donut at its base from stereo depth and plan the donut's slide-off trajectory.
Plug-in kinds (src/squiggle/registry.py): donut locators, centerline estimators, trajectory planners. Approaches = names in approaches.py."""
from .approaches import APPROACHES, deployable  # noqa: F401
from .io import list_recordings, load_recording  # noqa: F401
from .pipeline import Approach, Result  # noqa: F401
from .types import Camera, Centerline, DonutPose, ObjectSpec, Observation, Trajectory  # noqa: F401
