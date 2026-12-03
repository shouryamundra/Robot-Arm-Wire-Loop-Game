"""Overlay the centerlines of a2_geodesic, a3_colourfree and a3_roi on the colour image and the FFS depth map of each recording.

    python scripts/overlay_methods.py data/recordings/d435/comp [more folders] -o outputs/overlay

Projection: a camera-frame point (x, y, z) lands on pixel u = fx*x/z + cx, v = fy*y/z + cy (K = K_ir_left). Depth and colour share that grid
(colour was resampled into the depth pixels), so the same pixel coordinates are drawn on both panels. Lines: a2 red (thickest), a3 green, a3_roi blue (thinnest,
on top) so identical results show as nested stripes. Dashed white = the extension past the rod tip. Circles = each method's donut centre.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import a2_geodesic, a3_colourfree, a3_roi, a4
from squiggle import load_recording

SPEC = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "specs", "tape_roll.json")))
BIN_TAIL = len(np.arange(a3_roi.BIN, 0.75 * SPEC["outer_d"], a3_roi.BIN))          # number of tail poses past the rod tip
METHODS = [("a2", (0, 0, 255), 5, lambda o: a2_geodesic.run(o.depth_m, o.camera.K, o.color_bgr, SPEC["outer_d"])),
           ("a3", (0, 200, 0), 3, lambda o: a3_colourfree.run(o.depth_m, o.camera.K, SPEC["outer_d"], SPEC["thickness"])),
           ("a3_roi", (255, 100, 0), 1, lambda o: a3_roi.run(o.depth_m, o.camera.K, SPEC)),
           ("a4", (255, 0, 255), 1, lambda o: a4.run(o.depth_m, o.camera.K, SPEC))]


def project(K, X):
    return np.stack([K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2], K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]], 1)


def draw(img, K, C, don, colour, width, scale, x0, y0):
    uv = (project(K, C) - [x0, y0]) * scale; n = len(C) - BIN_TAIL
    cv2.polylines(img, [uv[:n].astype(np.int32)], False, colour, width, cv2.LINE_AA)
    for a, b in zip(uv[n::2], uv[n + 1::2]): cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (255, 255, 255), 1, cv2.LINE_AA)   # dashed tail
    cv2.circle(img, tuple(((project(K, don[None])[0] - [x0, y0]) * scale).astype(int)), 6 + width, colour, 2, cv2.LINE_AA)


def overlay(rec):
    obs = load_recording(rec); K = obs.camera.K; res, fail = [], []
    for name, colour, width, f in METHODS:
        try: C, _, r, don = f(obs); res.append((name, colour, width, C, don, r))
        except Exception as e: fail.append(f"{name} failed: {str(e)[:50]}")
    allpix = np.vstack([project(K, C) for _, _, _, C, _, _ in res] + [project(K, d[None]) for *_, d, _ in res])
    x0, y0 = np.maximum(allpix.min(0) - 60, 0).astype(int); x1, y1 = np.minimum(allpix.max(0) + 60, [obs.camera.width, obs.camera.height]).astype(int)
    scale = min(3, 640 / max(x1 - x0, y1 - y0))
    z = obs.depth_m; zc = z[y0:y1, x0:x1]; v = zc[zc > 0]
    d8 = np.clip((z - np.percentile(v, 1)) / (np.percentile(v, 99) - np.percentile(v, 1)) * 255, 0, 255).astype(np.uint8)
    depth = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO); depth[z <= 0] = 0
    panels = []
    for base in (obs.color_bgr, depth):
        img = cv2.resize(base[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        for _, colour, width, C, don, _ in res: draw(img, K, C, don, colour, width, scale, x0, y0)
        panels.append(img)
    out = np.hstack(panels); bar = np.zeros((26 * (1 + len(fail)), out.shape[1], 3), np.uint8)
    cv2.putText(bar, obs.meta["name"] + "   colour | FFS depth   " + "  ".join(f"{n}: {len(C) - BIN_TAIL} pts" for n, _, _, C, _, _ in res), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for i, m in enumerate(fail): cv2.putText(bar, m, (6, 18 + 26 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, out]), obs.meta["name"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+"); ap.add_argument("-o", default="outputs/overlay")
    a = ap.parse_args(); os.makedirs(a.o, exist_ok=True)
    for rec in a.folders:
        img, name = overlay(rec); path = os.path.join(a.o, name.replace("/", "_") + ".png"); cv2.imwrite(path, img); print(path)
