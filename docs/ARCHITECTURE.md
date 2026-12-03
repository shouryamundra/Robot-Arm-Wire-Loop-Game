# Architecture

```
Observation (depth, K, optional colour / IR / raw frames)
   |  DonutLocator.locate(obs, spec)        -> DonutPose   (plane frame, donut centre/radius/top, body mask)
   |  CenterlineEstimator.estimate(obs, donut, spec) -> Centerline (camera-frame points base->tip, radius, rod mask)
   |  TrajectoryPlanner.plan(centerline, donut, obs, spec) -> Trajectory (poses, clearance, feasible)
Approach = (locator, estimator, planner) by registry name; Result = donut + centerline + trajectory + timings (+ error string; a failing approach never stops a benchmark)
```
- **Everything is in the depth camera frame**, metres, OpenCV axes. `BaseFrame` = plane coordinates (e1, e2, up) with up toward the camera (works for a rolled camera).
- **Priors allowed** (`ObjectSpec`): donut size from the rules, rod max height/width (and diameter range if known). **Never** the rod shape or STL.
- **Three plug-in points** (`registry.py`). Add an approach: write a function, decorate with `@LOCATORS/@ESTIMATORS/@PLANNERS.register("name")`, add `_add(Approach(...))` in `approaches.py`. See `DEVELOPING.md`.
- **Depth sources**: `load_recording(path, "ffs")` (Fast-FoundationStereo depth) or `"camera"` (median of the camera's own frames); `frames=True` also loads the 30 raw frames for the legacy pipelines that fuse themselves.
- **Evaluation** is separate from inference: `eval/metrics.py` (truth, straightness, consensus), `eval/benchmark.py`, `eval/stl_truth.py` (the only module that reads the STL; the planner and estimators must not import it).
- **Dependencies**: `pyproject.toml` (uv). Core = numpy, scipy, opencv-headless. Extras: `ffs` (torch; GPU), `realsense` (pyrealsense2), `dev` (pytest). `uv.lock` pins the versions.
- **Output** (`trajectory_to_csv`): `i,x_m,y_m,z_m,axis_x,axis_y,axis_z`, camera frame unless a 4x4 camera->robot extrinsic is given (NOT calibrated yet).
