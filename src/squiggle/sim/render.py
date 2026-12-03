"""Synthetic scenes with GROUND TRUTH: a known tube path + donut + table + wall rendered to depth (sphere tracing), 1 mm depth noise.
World frame: x right, y away from the camera, z up (table z=0). Donut at the origin. The camera is 0.45 m in front, 10 cm up, looking at the donut.
make_observation(name, spec) -> (Observation, truth) where truth = dict(path_camera=(N,3) true centreline above the donut, path_world, donut=DonutPose (oracle), radius).
The shapes are chosen to break the assumptions of the slice tracker and to stress the graph estimators (loop, horizontal run, overhang, pointing at the camera, touching clutter)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..types import BaseFrame, Camera, DonutPose, ObjectSpec, Observation

RT, DR_OUT, DR_IN, DR_TOP = 0.0055, 0.035, 0.020, 0.019
W, H, F = 640, 480, 560.0
CAM = np.array([0, -0.45, 0.10]); TARGET = np.array([0, 0, 0.10])


def dense(wp, step=0.002):
    wp = np.asarray(wp, float); out = []
    for a, b in zip(wp[:-1], wp[1:]):
        n = max(int(np.linalg.norm(b - a) / step), 1); out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    out.append(wp[-1:]); return np.vstack(out)


def smooth(wp, win=0.05):
    p = dense(wp); k = max(int(win / 0.002) // 2, 1)
    pad = np.vstack([2 * p[0] - p[k:0:-1], p, 2 * p[-1] - p[-2:-k - 2:-1]])                  # reflect about the ends so the ends stay put
    c = np.cumsum(np.vstack([np.zeros((1, 3)), pad]), 0); return (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)


def loop_path():
    c = np.array([0.045, 0.0, 0.10]); t = np.linspace(np.pi, -np.pi, 140)
    circ = np.stack([c[0] + 0.045 * np.cos(t), c[1] + 0.03 * (np.pi - t) / (2 * np.pi), c[2] + 0.045 * np.sin(t)], 1)
    return np.vstack([dense([(0, 0, 0), (0, 0, 0.10)]), circ[1:], dense([(0, 0.03, 0.10), (0, 0.03, 0.20)])[1:]])


def s_path():                                       # vertical for 5 cm (rod must leave through the 2 cm hole), then a gentle S
    z = np.linspace(0, 0.25, 126); x = np.where(z > 0.05, 0.03 * np.sin(2 * np.pi * (z - 0.05) / 0.2), 0.0); return smooth(np.stack([x, np.zeros_like(z), z], 1), 0.04)


SHAPES = {   # name -> (list of main paths [dense Nx3], list of distractor paths)
    "S_control":      ([s_path()], []),
    "loop":           ([loop_path()], []),
    "horizontal_run": ([smooth([(0, 0, 0), (0, 0, 0.07), (0, 0, 0.09), (0.15, 0, 0.09), (0.15, 0, 0.09), (0.15, 0, 0.20)], 0.05)], []),
    "overhang_down":  ([smooth([(0, 0, 0), (0, 0, 0.15), (0.0, 0, 0.19), (0.09, 0, 0.19), (0.09, 0, 0.08)], 0.05)], []),
    "toward_camera":  ([smooth([(0, 0, 0), (0, 0, 0.08), (0, 0, 0.10), (0, -0.14, 0.10), (0, -0.14, 0.10), (0, -0.14, 0.20)], 0.05)], []),
    "zigzag_3d":      ([smooth([(0, 0, 0), (0, 0, 0.06), (0.06, 0, 0.06), (0.06, 0.05, 0.10), (0, 0.05, 0.12), (0, 0.05, 0.22)], 0.05)], []),
    "S_clutter_near": ([s_path()],
                       [dense([(0.07, 0.03, 0), (0.07, 0.03, 0.22)])]),
    "S_clutter_touch": ([s_path()],
                        [dense([(0.0, 0.0, 0.10), (0.06, 0.05, 0.14), (0.14, 0.05, 0.14)])]),
}


def render(paths, extra, seed=0):
    segs = []
    for p in paths + extra: vv = np.vstack([p[::3], p[-1:]]); segs.append(np.stack([vv[:-1], vv[1:]], 1))        # capsules between vertices 6 mm apart
    S = np.vstack(segs); a, b = S[:, 0], S[:, 1]; ab = b - a; ab2 = np.maximum((ab ** 2).sum(1), 1e-12)
    fwd = (TARGET - CAM) / np.linalg.norm(TARGET - CAM); right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], 1)                                                      # camera axes in world
    v, u = np.mgrid[0:H, 0:W]; d = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u, float)], -1).reshape(-1, 3); d /= np.linalg.norm(d, axis=1, keepdims=True)
    dw = d @ R.T                                                                             # ray directions in world
    def sd_tube(p):
        out = np.full(len(p), 9.0)
        for i in range(0, len(p), 4000):
            q = p[i:i + 4000, None, :]; t = np.clip(((q - a) * ab).sum(-1) / ab2, 0, 1); out[i:i + 4000] = (np.linalg.norm(q - (a + t[..., None] * ab), axis=-1) - RT).min(1)
        return out
    def sd_donut(p):
        r = np.hypot(p[:, 0], p[:, 1]); return np.maximum(np.abs(r - (DR_OUT + DR_IN) / 2) - (DR_OUT - DR_IN) / 2, np.abs(p[:, 2] - DR_TOP / 2) - DR_TOP / 2)
    # analytic table (z=0) and wall (y=0.8); sphere tracing only for rays that pass near the tube or donut
    t_tab = np.where(dw[:, 2] < -1e-6, -CAM[2] / dw[:, 2], 9.0); t_wall = np.where(dw[:, 1] > 1e-6, (0.8 - CAM[1]) / dw[:, 1], 9.0); tt = np.minimum(t_tab, t_wall)
    samp = np.vstack([p[::6] for p in paths + extra] + [np.array([[DR_OUT * np.cos(a_), DR_OUT * np.sin(a_), DR_TOP / 2] for a_ in np.linspace(0, 2 * np.pi, 24)])])
    rel = samp - CAM; proj = dw @ rel.T; dist = np.sqrt(np.maximum((rel ** 2).sum(1)[None] - proj ** 2, 0)); near = np.flatnonzero((dist.min(1) < 0.03))
    lab = np.zeros(H * W, np.uint8); t = tt.copy()
    for i in range(0, len(near), 4000):
        idx = near[i:i + 4000]; tr = np.full(len(idx), 0.2); hit = np.zeros(len(idx), bool); alive = np.ones(len(idx), bool)
        for _ in range(90):
            p = CAM + tr[:, None] * dw[idx]; dd = np.minimum(sd_tube(p), sd_donut(p)); tr = np.where(alive, tr + np.maximum(dd, 1e-5), tr)
            h_ = alive & (dd < 2e-4); hit |= h_; alive &= ~h_ & (tr < tt[idx])
            if not alive.any(): break
        p = CAM + tr[:, None] * dw[idx]; use = hit & (tr < tt[idx]); t[idx[use]] = tr[use]; lab[idx[use]] = np.where(sd_donut(p[use]) < sd_tube(p[use]), 1, 2)
    t = t.reshape(H, W); z = (t * d[:, 2].reshape(H, W)).astype(np.float32)                 # depth along the optical axis
    z += np.random.default_rng(seed).normal(0, 0.001, z.shape).astype(np.float32)
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
    Pc = np.stack([(u - W / 2) / F * z, (v - H / 2) / F * z, z], -1)
    c0 = -R.T @ CAM; A = R                                                                   # Q = (P - c0) @ A.T = world coordinates
    return z, K, Pc, (z > 0) & (z < 2.9), (lab.reshape(H, W) == 1), (Pc - c0) @ A.T, c0, A, R


def score(est, truth):
    """est, truth: Nx3 polylines in the SAME frame. Returns mean/p95/max distance of est to truth (mm), coverage of truth within 5 mm of est, length ratio."""
    de, dt = dense(est, 0.001), dense(truth, 0.001)
    e = cKDTree(dt).query(de)[0] * 1000; cov = (cKDTree(de).query(dt)[0] < 0.005).mean()
    return e.mean(), np.percentile(e, 95), e.max(), cov, np.linalg.norm(np.diff(est, axis=0), axis=1).sum() / np.linalg.norm(np.diff(truth, axis=0), axis=1).sum()




def shape_names():
    return list(SHAPES)


def make_observation(name: str, spec: ObjectSpec | None = None, seed: int = 0):
    """Render shape `name`. The donut in the scene is the annulus DR_OUT/DR_IN/DR_TOP below (tape-roll-like), independent of `spec`."""
    paths, extra = SHAPES[name]
    z, K, P, ok, dm, Q, c0, A, R = render(paths, extra, seed)
    frame = BaseFrame(np.array(A[2]), c0, np.array(A))                                       # up = world z expressed in the camera frame
    donut = DonutPose("given", frame, np.array([0.0, 0.0]), DR_OUT, DR_TOP, dm)
    tw = paths[0][paths[0][:, 2] > DR_TOP + 0.006]
    obs = Observation(Camera.from_K(K, W, H), z, None, None, None, dict(name="synth/" + name, camera="synthetic", source="synthetic", donut=donut))
    truth = dict(path_camera=(tw - CAM) @ R, path_world=tw, radius=RT, donut=donut)
    return obs, truth
