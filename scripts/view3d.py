"""3D viewer (viser) for the trajectories of a2_geodesic, a3_colourfree and a3_roi, in the camera frame.

    pip install viser                      # not a project dependency
    python scripts/view3d.py data/recordings/d435/comp [--methods a2 a3 a3_roi]     # then open http://localhost:8080

Scene = the RealSense depth frame (left infrared imager, metres): x right, y down, z forward, origin at the camera (drawn as the axes at the origin; red x, green y, blue z).
The scene is shown with "up" = -y so the table is the floor. Point cloud = FFS depth coloured by the colour image resampled into the depth pixels.
Per method: line = rod centerline, white = extension past the tip, small circles = ring (outer and hole radius) every 6th pose with its axis, sphere = donut centre.
"""
import argparse
import os
import sys
import time

import numpy as np
import viser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overlay_methods import BIN_TAIL, METHODS, SPEC
from squiggle import load_recording


def circle(centre, axis, radius, n=40):
    """Points of a circle of the given radius around `axis` at `centre`, as (n, 2, 3) line segments."""
    e1 = np.cross(axis, [0, 0, 1.0])
    e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-6 else np.array([1.0, 0, 0])
    e2 = np.cross(axis, e1)
    a = np.linspace(0, 2 * np.pi, n + 1)
    p = centre + radius * (np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2))
    return np.stack([p[:-1], p[1:]], 1)


def segments(P):
    return np.stack([P[:-1], P[1:]], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder"); ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--methods", nargs="+", default=["a3_roi"], choices=[m[0] for m in METHODS], help="default: the best one, a3_roi")
    a = ap.parse_args()

    obs = load_recording(a.folder); K = obs.camera.K
    P = obs.points()[::2, ::2].reshape(-1, 3); rgb = obs.color_bgr[::2, ::2, ::-1].reshape(-1, 3)
    keep = (P[:, 2] > 0) & (P[:, 2] < 1.5); P, rgb = P[keep], rgb[keep]

    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction("-y")
    server.scene.add_frame("/camera", axes_length=0.05, axes_radius=0.002)
    cloud = server.scene.add_point_cloud("/cloud", P, rgb, point_size=0.002)

    handles, centre = {}, None
    for name, colour, _, run in (m for m in METHODS if m[0] in a.methods):
        try: C, T, radius, donut = run(obs)
        except Exception as e: print(f"{name} failed: {e}"); continue
        n, rgb_col = len(C) - BIN_TAIL, np.array(colour[::-1]) / 255.0                  # METHODS colours are BGR
        centre = C[:n].mean(0) if centre is None else centre
        rings = np.concatenate([circle(C[i], T[i], r) for i in range(0, len(C), 6) for r in (SPEC["outer_d"] / 2, SPEC["inner_d"] / 2)]
                               + [segments(np.stack([C[i], C[i] + 0.02 * T[i]], 0)) for i in range(0, len(C), 6)])
        handles[name] = [server.scene.add_line_segments(f"/{name}/centerline", segments(C[:n]), rgb_col, line_width=4),
                         server.scene.add_line_segments(f"/{name}/tail", segments(C[n - 1:]), (1.0, 1.0, 1.0), line_width=2),
                         server.scene.add_line_segments(f"/{name}/rings", rings, rgb_col, line_width=1),
                         server.scene.add_icosphere(f"/{name}/donut", 0.008, tuple(rgb_col), position=tuple(donut))]
        with server.gui.add_folder(name):
            for h, label in zip(handles[name], ["centerline", "tail", "rings + axes", "donut centre"]):
                cb = server.gui.add_checkbox(label, True)
                cb.on_update(lambda _, h=h, cb=cb: setattr(h, "visible", cb.value))
    cb = server.gui.add_checkbox("point cloud", True); cb.on_update(lambda _: setattr(cloud, "visible", cb.value))
    size = server.gui.add_slider("point size (m)", 0.0005, 0.01, 0.0005, 0.002); size.on_update(lambda _: setattr(cloud, "point_size", size.value))

    @server.on_client_connect
    def _(client):                                                                       # start just behind the camera, looking at the rod
        client.camera.position = (0.0, -0.05, -0.2); client.camera.look_at = tuple(centre if centre is not None else (0, 0, 0.4))

    print(f"open http://localhost:{a.port}  (Ctrl+C to quit)")
    while True: time.sleep(1)


if __name__ == "__main__":
    main()
