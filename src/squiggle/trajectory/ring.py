"""Planner 'ring': turn a centerline into donut poses (centre on the rod axis, ring axis = tangent) that slide it up and 7.5 cm (x scale) past the free end,
with a clearance check of the ring against the rod (legacy plan_slide: relaxes any initial offset, small random offset/tilt search where tight,
stops and flags infeasible where no clear pose exists). Clearance is against the ESTIMATED rod only; a check against the other observed points was tried and removed (FFS edge halo around the rod made it flag everything).
The ring is the torus given by spec (major radius (OD+ID)/4, minor radius (OD-ID)/4); rod radius is the median measured by the centerline estimator (spec.rod_diameter is only a fallback). Output is in the camera frame; use trajectory_to_csv for a robot frame."""
from __future__ import annotations

import numpy as np
from .._legacy.tube_extract import Donut as LDonut, TubeEstimate, plan_slide
from ..registry import PLANNERS
from ..types import Centerline, DonutPose, ObjectSpec, Observation, Trajectory


def _radius(cl: Centerline, spec: ObjectSpec) -> float:
    r = np.nanmedian(np.asarray(cl.radius, float)) if np.size(cl.radius) else np.nan
    return float(r) if np.isfinite(r) else (sum(spec.rod_diameter) / 4 if spec.rod_diameter else 0.5 * spec.ring_r)


@PLANNERS.register("ring")
def ring(cl: Centerline, donut: DonutPose, obs: Observation, spec: ObjectSpec) -> Trajectory:
    if not cl.ok: return Trajectory(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), False, "no centerline")
    r = _radius(cl, spec)
    tube = TubeEstimate("squiggle", np.asarray(cl.points, float), 0, r, False, {"trust_donut_axis": False})
    plan = plan_slide(tube, LDonut(donut.centre, donut.axis, spec.scale, spec.ring_R, spec.ring_r), rng=np.random.default_rng(0))
    meta = dict(plan_ms=plan.plan_ms, rod_radius=r)
    return Trajectory(plan.centres, plan.axes, plan.clearance, plan.feasible, plan.reason, meta)


def trajectory_to_csv(traj: Trajectory, path: str, T_robot_from_camera: np.ndarray | None = None) -> None:
    """Write i,x_m,y_m,z_m,axis_x,axis_y,axis_z (the format of ~/Desktop/trajectory_xforward_yright_zup_5mm.csv). The camera->robot extrinsic is NOT known:
    pass a 4x4 once calibrated; the default writes camera-frame values."""
    T = np.eye(4) if T_robot_from_camera is None else np.asarray(T_robot_from_camera, float)
    c = traj.centres @ T[:3, :3].T + T[:3, 3]; a = traj.axes @ T[:3, :3].T
    with open(path, "w") as f:
        f.write("i,x_m,y_m,z_m,axis_x,axis_y,axis_z\n")
        for i, (p, v) in enumerate(zip(c, a)): f.write(f"{i},{p[0]:.5f},{p[1]:.5f},{p[2]:.5f},{v[0]:.4f},{v[1]:.4f},{v[2]:.4f}\n")
