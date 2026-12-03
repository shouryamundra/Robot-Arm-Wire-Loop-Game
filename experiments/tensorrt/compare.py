"""Time the TensorRT engine and compare its depth and trajectory with the PyTorch path used by deploy/orin. Runs the engine through trtexec.

    python experiments/tensorrt/compare.py [engine file] [recording folder ...]     # folders default to deploy/orin/examples/*
"""
import glob, json, os, pickle, re, subprocess, sys, tempfile, threading, time
import numpy as np, cv2
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); OUT = ROOT + "/outputs/trt"
sys.path[:0] = [ROOT + "/deploy/orin", ROOT + "/src"]
import depth as stereo, tracer
import torch
from squiggle.eval.metrics import centerline_error
ENGINE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else OUT + "/ffs_736x1280_fp16.engine"
spec = json.load(open(ROOT + "/deploy/orin/spec.json")); TAIL = len(np.arange(tracer.BIN, 0.75 * spec["outer_d"], tracer.BIN))
truth = pickle.load(open(OUT + "/truth.pkl", "rb")) if os.path.exists(OUT + "/truth.pkl") else {}     # optional: rod model curves per recording
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32) * 255, np.array([0.229, 0.224, 0.225], np.float32) * 255
recs = [os.path.abspath(d) for d in sys.argv[2:]] or sorted(glob.glob(ROOT + "/deploy/orin/examples/*"))


def prep(img):
    x = np.pad(img.astype(np.float32), ((8, 8), (0, 0)), mode="edge")                     # same replicate padding as the PyTorch path
    return ((np.repeat(x[None], 3, 0) - MEAN[:, None, None]) / STD[:, None, None])[None].astype(np.float32)


def engine_disparity(L, R):
    with tempfile.TemporaryDirectory() as t:
        prep(L).tofile(t + "/l.bin"); prep(R).tofile(t + "/r.bin")
        p = subprocess.run(["trtexec", f"--loadEngine={ENGINE}", f"--loadInputs=left_image:{t}/l.bin,right_image:{t}/r.bin", "--dumpRawBindingsToFile",
                            "--iterations=1", "--warmUp=0", "--duration=0"], cwd=t, capture_output=True, text=True, timeout=300)
        f = glob.glob(t + "/*disparity*.raw")
        if not f: raise RuntimeError("no output file; trtexec said:\n" + p.stdout[-1500:] + p.stderr[-500:])
        return np.fromfile(f[0], np.float32).reshape(736, 1280)[8:-8]


def gpu_used():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True).stdout)


# ---- speed and memory of the engine alone (before PyTorch takes GPU memory)
base, peak, stop = gpu_used(), [0], []
def watch():
    while not stop: peak[0] = max(peak[0], gpu_used()); time.sleep(0.2)
th = threading.Thread(target=watch); th.start()
p = subprocess.run(["trtexec", f"--loadEngine={ENGINE}", "--iterations=40", "--warmUp=5", "--duration=0", "--percentile=50"], capture_output=True, text=True, timeout=400)
stop.append(1); th.join()
lines = [l for l in p.stdout.splitlines() if re.search(r"Latency:|Throughput|\[E\]", l)]
print("\n".join(l.split("[I] ")[-1] for l in lines)); print(f"engine GPU memory about {(peak[0] - base) / 1024:.1f} GB", flush=True)

model = stereo.load()
for r in recs:
    c = np.load(r + "/cam.npz"); K = c["K_ir_left"]; fB = K[0, 0] * float(c["baseline"])
    L, R = (stereo.median([cv2.imread(f, 0) for f in sorted(glob.glob(f"{r}/ir_{s}_[0-9]*.png"))[:3] or [f"{r}/ir_{s}.png"]]) for s in ("left", "right"))
    zp = stereo.depth(model, L, R, K[0, 0], float(c["baseline"]))
    zt = (fB / np.maximum(engine_disparity(L, R), 0.5)).astype(np.float32)
    near = (zp > 0.1) & (zp < 1.0); d = np.abs(zt - zp)[near] * 1000
    line = f"{os.path.relpath(r, ROOT):36s} depth diff within 1 m: median {np.median(d):.2f}, p99 {np.percentile(d, 99):.1f} mm"
    res = []
    for z in (zp, zt):
        try: res.append(tracer.run(z, K, spec)[0])
        except RuntimeError as e: res.append(None)
    a, b = res
    if a is None or b is None: line += f" | trajectory: pytorch {'ok' if a is not None else 'fails'}, tensorrt {'ok' if b is not None else 'fails'}"
    else:
        ca, cb = a[:-TAIL], b[:-TAIL]
        dense = np.vstack([ca[:-1] + (ca[1:] - ca[:-1]) * f for f in np.linspace(0, 1, 9)])
        e = np.array([np.linalg.norm(dense - q, axis=1).min() for q in cb]) * 1000
        line += f" | rod diff median {np.median(e):.2f}, max {e.max():.1f} mm, tail end {np.linalg.norm(a[-1] - b[-1]) * 1000:.1f} mm"
        key = os.path.relpath(r, ROOT)
        if key in truth: line += f" | model error mean: pytorch {centerline_error(ca, truth[key])['mean']:.2f}, tensorrt {centerline_error(cb, truth[key])['mean']:.2f}"
    print(line, flush=True)
