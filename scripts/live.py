"""One command: D435 -> Fast-FoundationStereo -> rod trajectory (camera frame), with the time taken by each stage.

    /home/aruw/Documents/robot_data/ffs/venv/bin/python scripts/live.py --spec specs/tape_roll.json

The camera and the depth model start once (a few seconds). Then press Enter each time the robot has stopped; q quits. --once does a single shot.
Output (stdout): one "x y z  tx ty tz  nx ny nz  bx by bz" line per point (as deploy/orin/rod.py, which is faster), RealSense depth (left infrared) frame:
x right, y down, z forward. Points run from the rod base
to just past the tip, --spacing apart along the curve (the last gap is shorter). Everything else (status, timings) goes to stderr.
--save also writes data/runs/<time>/ (images, depth, the full trajectory.csv of scripts/a4.py), which scripts/view3d.py can open.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.append(os.path.join(ROOT, "deploy", "orin"))
import a3_roi, a4
from squiggle.stereo.ffs import disparity
from frames import FORMAT, frames

W, H, FPS = 1280, 720, 15                    # same streams as scripts/collect.py, which made the test recordings


def start_camera():
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    for i in (1, 2): cfg.enable_stream(rs.stream.infrared, i, W, H, rs.format.y8, FPS)
    pipe = rs.pipeline(); prof = pipe.start(cfg)
    sensor = prof.get_device().first_depth_sensor(); sensor.set_option(rs.option.emitter_enabled, 1)
    ir1, ir2, col = (prof.get_stream(*s).as_video_stream_profile() for s in ((rs.stream.infrared, 1), (rs.stream.infrared, 2), (rs.stream.color,)))
    K = lambda p: np.array([[p.get_intrinsics().fx, 0, p.get_intrinsics().ppx], [0, p.get_intrinsics().fy, p.get_intrinsics().ppy], [0, 0, 1]])
    e = ir1.get_extrinsics_to(col)
    cam = dict(K_ir_left=K(ir1), K_color=K(col), baseline=abs(ir1.get_extrinsics_to(ir2).translation[0]), depth_scale=sensor.get_depth_scale(),
               R_ir_to_color=np.array(e.rotation).reshape(3, 3), t_ir_to_color=np.array(e.translation))
    for _ in range(45): pipe.wait_for_frames(15000)                       # let auto exposure settle
    return pipe, cam


def capture(pipe, n):
    """n fresh infrared pairs (frames queued before this call are thrown away) and the last colour image."""
    while pipe.poll_for_frames().size(): pass
    pipe.wait_for_frames(15000)
    left, right = [], []
    while len(left) < n:
        f = pipe.wait_for_frames(15000)
        l, r, c = f.get_infrared_frame(1), f.get_infrared_frame(2), f.get_color_frame()
        if not (l and r and c): continue
        left.append(np.asarray(l.get_data()).copy()); right.append(np.asarray(r.get_data()).copy()); colour = np.asarray(c.get_data()).copy()
    return left, right, colour


def median(frames):
    return frames[0] if len(frames) == 1 else np.median(np.array(frames), 0).astype(np.uint8)


def log(*x):
    print(*x, file=sys.stderr, flush=True)


def resample(C, T, step):
    """Points of the polyline C every `step` metres of arc length, plus its last point -> (points, tangents interpolated from T)."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    g = np.arange(0, s[-1], step)
    if s[-1] - g[-1] < 1e-6: g = g[:-1]
    g = np.r_[g, s[-1]]
    return [np.stack([np.interp(g, s, V[:, k]) for k in range(3)], 1) for V in (C, T)]


def save(cam, L, R, colour, depth, C, T):
    out = os.path.join(ROOT, "data", "runs", time.strftime("%Y%m%d_%H%M%S")); os.makedirs(out, exist_ok=True)
    for name, img in (("ir_left_median", L), ("ir_right_median", R), ("color_median", colour)): cv2.imwrite(os.path.join(out, name + ".png"), img)
    np.save(os.path.join(out, "ffs_depth_m.npy"), depth); np.savez(os.path.join(out, "cam.npz"), **cam)
    if C is not None: np.savetxt(os.path.join(out, "trajectory.csv"), np.c_[np.arange(len(C)), C, T], "%g,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f", header="i,x,y,z,ax,ay,az", comments="")
    log("  saved", out)


def shot(pipe, cam, spec, method, a):
    n = a.frames
    t = [time.perf_counter()]
    left, right, colour = capture(pipe, n); t.append(time.perf_counter())
    L, R = median(left), median(right); t.append(time.perf_counter())
    d = disparity(L, R); depth = (cam["K_ir_left"][0, 0] * cam["baseline"] / np.maximum(d, 0.5)).astype(np.float32); t.append(time.perf_counter())
    C = T = error = None
    try:
        z = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
        C, T, radius, _ = method.run(z, cam["K_ir_left"], spec)
    except RuntimeError as e: error = str(e)
    t.append(time.perf_counter())
    s = np.diff(t)
    if error: log("FAILED:", error)
    else:
        P, D = resample(C, T, a.spacing)
        for row in np.hstack([P, *frames(D, a.ref)]): print(FORMAT % tuple(row))
        sys.stdout.flush()
        log(f"{len(P)} points, {a.spacing * 1e3:.0f} mm apart, rod radius {radius * 1e3:.1f} mm")
    log(f"  capture {n} frames {s[0]:.2f} s | median {s[1]:.2f} s | depth {s[2]:.2f} s | trajectory {s[3]:.2f} s | total {t[-1] - t[0]:.2f} s")
    if a.save: save(cam, L, R, colour, depth, C, T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, help="JSON: outer_d, thickness, max_height, max_width (m)")
    ap.add_argument("--method", choices=["a4", "a3_roi"], default="a4")
    ap.add_argument("--frames", type=int, default=30, help="infrared frames to take the median of (the test recordings used 30)")
    ap.add_argument("--ref", type=float, nargs=3, default=[0, 0, 1], help="the normal is kept as far toward this direction as the rod allows")
    ap.add_argument("--spacing", type=float, default=0.01, help="distance between printed points (m)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--save", action="store_true", help="also keep images, depth and trajectory.csv under data/runs/")
    a = ap.parse_args()
    spec = json.load(open(a.spec)); method = {"a4": a4, "a3_roi": a3_roi}[a.method]
    t0 = time.perf_counter(); pipe, cam = start_camera(); t1 = time.perf_counter()
    try:
        left, right, _ = capture(pipe, 1); disparity(left[0], right[0]); t2 = time.perf_counter()
        log(f"ready: camera start {t1 - t0:.1f} s, depth model load + first run {t2 - t1:.1f} s")
        while True:
            if not a.once:
                print("Enter = new trajectory, q = quit > ", end="", file=sys.stderr, flush=True)
                line = sys.stdin.readline()
                if not line or line.strip() == "q": break
            shot(pipe, cam, spec, method, a)
            if a.once: break
    finally: pipe.stop()
