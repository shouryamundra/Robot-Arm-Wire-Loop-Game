"""RealSense D435 -> rod trajectory as points with orientation, with the time each stage took.

    python3 rod.py                 # live: starts camera and model once, then Enter = one trajectory, q = quit
    python3 rod.py --once          # live: a single trajectory
    python3 rod.py --check         # no camera: runs every saved scene in examples/ and compares with its expected points
    python3 rod.py --bench 10      # no camera: times 10 runs on one example (--example NAME) and prints timing and memory

stdout: one line per point, "x y z  tx ty tz  nx ny nz  bx by bz", in the RealSense depth (left infrared) frame, RDF convention: x right, y down,
z forward (right-handed). x y z in metres. t = unit tangent from base to tip (the ring's axis). n = normal: at right angles to t, with the largest
positive component along --ref (default camera forward). b = t x n. Points run from the rod base to just past the tip, --spacing apart along the curve
(the last gap is shorter). Lines starting with # carry the timing (milliseconds) and counts, so numpy.loadtxt reads the file.
"""
import argparse
import json
import os
import platform
import resource
import sys
import time

import depth as stereo                      # first: it sets an environment variable that must exist before torch is imported
import cv2
import numpy as np
import torch

import tracer
from frames import COLUMNS, FORMAT, frames

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1280, 720
CHECK_MM = 5.0                               # --check passes if every point is this close to an expected one
TIMES = {}


def timed(name):
    f = getattr(tracer, name)
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); TIMES[name] = (time.perf_counter() - t) * 1e3; return r
    setattr(tracer, name, g)


for _n in ("find_donut", "split", "trace_rod"): timed(_n)


def log(*x):
    print(*x, file=sys.stderr, flush=True)


def resample(C, T, step):
    """Points of the polyline C every `step` metres of arc length, plus its last point -> (N,6): position, unit tangent (interpolated from T)."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    g = np.arange(0, s[-1], step)
    if s[-1] - g[-1] < 1e-6: g = g[:-1]
    g = np.r_[g, s[-1]]
    P, D = (np.stack([np.interp(g, s, V[:, k]) for k in range(3)], 1) for V in (C, T))
    return np.hstack([P, D / np.linalg.norm(D, axis=1, keepdims=True)])


def process(model, left, right, cam, spec, a, capture_ms=0.0):
    """Lists of infrared frames -> (points or None, error, {stage: ms}, median images, depth)."""
    t0 = time.perf_counter()
    L, R = stereo.median(left), stereo.median(right); t1 = time.perf_counter()
    z = stereo.depth(model, L, R, cam["K_ir_left"][0, 0], float(cam["baseline"]), a.scale, a.iters, a.max_disp); t2 = time.perf_counter()
    TIMES.clear(); P = error = radius = None
    try:
        C, T, radius, _ = tracer.run(z, cam["K_ir_left"], spec)
        Q = resample(C, T, a.spacing)
        P = np.hstack([Q[:, :3], *frames(Q[:, 3:], a.ref)])         # P stays None if this fails
    except RuntimeError as e: error = str(e)
    t3 = time.perf_counter()
    ms = dict(capture=capture_ms, median=(t1 - t0) * 1e3, depth=(t2 - t1) * 1e3, trajectory=(t3 - t2) * 1e3)
    ms["total"] = sum(ms.values())
    ms.update({f"of_which_{k}": v for k, v in TIMES.items()})
    return P, error, radius, ms, (L, R), z


def show(P, error, radius, ms, a):
    print("# frame=D435_left_infrared convention=RDF(x_right,y_down,z_forward) columns=" + COLUMNS + " units=m ref=%g,%g,%g" % tuple(a.ref))
    if error: print("# FAILED:", error)
    else:
        for p in P: print(FORMAT % tuple(p))
        print(f"# points={len(P)} spacing_mm={a.spacing * 1e3:g} rod_radius_mm={radius * 1e3:.1f}")
    print("# latency_ms " + " ".join(f"{k}={v:.0f}" for k, v in ms.items()), flush=True)


def device_info():
    log(f"{platform.machine()}  python {platform.python_version()}  torch {torch.__version__}  GPU {torch.cuda.get_device_name(0)}  "
        f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")


def memory():
    print(f"# memory_GB process_peak_RAM={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} "
          f"gpu_peak_used={torch.cuda.max_memory_allocated() / 1e9:.1f} gpu_reserved={torch.cuda.memory_reserved() / 1e9:.1f}")


EXAMPLES = os.path.join(HERE, "examples")


def load_example(name):
    d = os.path.join(EXAMPLES, name)
    L, R = (cv2.imread(os.path.join(d, f"ir_{s}.png"), 0) for s in ("left", "right"))
    if L is None or R is None: raise SystemExit(f"no image pair in {d}")
    return L, R, dict(np.load(os.path.join(d, "cam.npz"))), np.loadtxt(os.path.join(d, "expected_xyz.txt"))


def worst_mm(P, E):
    """Largest distance from a point of P to its nearest point in E (mm)."""
    return max(np.linalg.norm(E[:, :3] - p[:3], axis=1).min() for p in P) * 1e3


def default_settings(a):
    return (a.spacing, a.scale, a.iters, a.max_disp) == (0.01, 1.0, 8, 256)


def check(model, spec, a):
    """Every example once -> True if all match their expected points."""
    if not default_settings(a): raise SystemExit("--check compares with results made with the default settings")
    good = True
    for name in sorted(os.listdir(EXAMPLES)):
        if not os.path.isdir(os.path.join(EXAMPLES, name)): continue
        L, R, cam, E = load_example(name)
        P, error, _, ms, _, _ = process(model, [L] * a.frames, [R] * a.frames, cam, spec, a)
        if error: line, ok = f"FAILED: {error}", False
        else:
            d = max(worst_mm(P, E), worst_mm(E, P)); ok = d <= CHECK_MM
            line = f"{len(P)} points (expected {len(E)}), farthest {d:.1f} mm"
        good &= ok
        print(f"# check {name:14s} {'PASS' if ok else 'FAIL'}  {line}")
    return good


def bench(model, spec, a):
    L, R, cam, E = load_example(a.example)
    copies = lambda x: [x] * a.frames                    # same median work as live; the result is the image itself
    process(model, copies(L), copies(R), cam, spec, a)   # warm up
    torch.cuda.reset_peak_memory_stats()
    runs = []
    for _ in range(a.bench):
        P, error, radius, ms, _, _ = process(model, copies(L), copies(R), cam, spec, a); runs.append(ms)
    for r in runs: del r["capture"]
    show(P, error, radius, runs[-1], a)
    for k in runs[0]:
        v = [r[k] for r in runs if k in r]
        print(f"# bench {k:22s} median {np.median(v):7.0f} ms   min {min(v):7.0f}   max {max(v):7.0f}")
    print(f"# bench capture is not included: live it takes about (frames + 1) / fps = {(a.frames + 1) / a.fps * 1e3:.0f} ms")
    memory()
    if P is not None and default_settings(a):
        print(f"# check against examples/{a.example}/expected_xyz.txt: {len(P)} points (expected {len(E)}), farthest point {worst_mm(P, E):.1f} mm from an expected one")


def start_camera(a):
    import pyrealsense2 as rs
    cfg = rs.config()
    for i in (1, 2): cfg.enable_stream(rs.stream.infrared, i, W, H, rs.format.y8, a.fps)
    pipe = rs.pipeline(); prof = pipe.start(cfg)
    prof.get_device().first_depth_sensor().set_option(rs.option.emitter_enabled, 1)        # the dot projector must be on
    ir1, ir2 = (prof.get_stream(rs.stream.infrared, i).as_video_stream_profile() for i in (1, 2))
    k = ir1.get_intrinsics()
    cam = dict(K_ir_left=np.array([[k.fx, 0, k.ppx], [0, k.fy, k.ppy], [0, 0, 1]]), baseline=abs(ir1.get_extrinsics_to(ir2).translation[0]))
    for _ in range(3 * a.fps): pipe.wait_for_frames(15000)                                 # let auto exposure settle
    return pipe, cam


def capture(pipe, n):
    """n fresh infrared pairs; frames queued before this call (the robot may still have been moving) are thrown away."""
    while pipe.poll_for_frames().size(): pass
    pipe.wait_for_frames(15000)
    left, right = [], []
    while len(left) < n:
        f = pipe.wait_for_frames(15000)
        l, r = f.get_infrared_frame(1), f.get_infrared_frame(2)
        if not (l and r): continue
        left.append(np.asarray(l.get_data()).copy()); right.append(np.asarray(r.get_data()).copy())
    return left, right


def save(L, R, z, cam, P):
    out = os.path.join(HERE, "runs", time.strftime("%Y%m%d_%H%M%S")); os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "ir_left.png"), L); cv2.imwrite(os.path.join(out, "ir_right.png"), R)
    np.save(os.path.join(out, "depth_m.npy"), z); np.savez(os.path.join(out, "cam.npz"), **cam)
    if P is not None: np.savetxt(os.path.join(out, "xyz.txt"), P, "%.4f")
    log("saved", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default=os.path.join(HERE, "spec.json"), help="JSON: donut outer_d, inner_d, thickness, max_height, max_width (m)")
    ap.add_argument("--spacing", type=float, default=0.01, help="distance between points (m)")
    ap.add_argument("--ref", type=float, nargs=3, default=[0, 0, 1], help="the normal is kept as far toward this direction as the rod allows")
    ap.add_argument("--frames", type=int, default=3, help="infrared frames to take the median of")
    ap.add_argument("--fps", type=int, default=30, help="camera frame rate (at 1280x720 the D435 offers 6, 15, 30)")
    ap.add_argument("--scale", type=float, default=1.0, help="depth model input scale; below 1 is faster and less accurate")
    ap.add_argument("--iters", type=int, default=8, help="depth model refinement steps")
    ap.add_argument("--max-disp", type=int, default=256)
    ap.add_argument("--full-search", action="store_true", help="slower, original donut search (every point, 800 samples)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--save", action="store_true", help="keep images, depth and points under runs/")
    ap.add_argument("--bench", type=int, default=0, metavar="N", help="no camera: time N runs on one example")
    ap.add_argument("--example", default="helix_rolled", help="folder under examples/ used by --bench")
    ap.add_argument("--check", action="store_true", help="no camera: run every example and compare with its expected points")
    a = ap.parse_args()
    if a.full_search: tracer.PLANE_STRIDE, tracer.RANSAC_ITERS = 1, 800
    spec = json.load(open(a.spec))
    device_info()
    t0 = time.perf_counter(); model = stereo.load(); t1 = time.perf_counter()
    log(f"model loaded in {t1 - t0:.1f} s")
    if a.check: sys.exit(0 if check(model, spec, a) else 1)
    if a.bench: return bench(model, spec, a)
    pipe, cam = start_camera(a); t2 = time.perf_counter()
    try:
        left, right = capture(pipe, 1); process(model, left * a.frames, right * a.frames, cam, spec, a)      # first run is slow: do it now
        log(f"camera started in {t2 - t1:.1f} s, warm-up run {time.perf_counter() - t2:.1f} s. ready")
        while True:
            if not a.once:
                print("Enter = new trajectory, q = quit > ", end="", file=sys.stderr, flush=True)
                line = sys.stdin.readline()
                if not line or line.strip() == "q": break
            t = time.perf_counter(); left, right = capture(pipe, a.frames); ms_capture = (time.perf_counter() - t) * 1e3
            P, error, radius, ms, (L, R), z = process(model, left, right, cam, spec, a, ms_capture)
            show(P, error, radius, ms, a)
            if a.save: save(L, R, z, cam, P)
            if a.once: memory(); break
    finally: pipe.stop()


if __name__ == "__main__":
    main()
