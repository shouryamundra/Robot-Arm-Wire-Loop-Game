"""Draw a trajectory file ("x y z tx ty tz ..." per line, camera frame RDF, metres; # lines ignored) as a PNG.

    python3 scripts/plot_xyz.py outputs/waypoints/live_20261202_xyz_tangent.txt [-o out.png] [--tail 0.052]

--tail is the length of the extension past the rod tip (0.75 x donut outer diameter), drawn in a second colour.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, GREY = "#2a78d6", "#eb6834", "#33322e", "#8a8880"
ARROW = 12                                                  # drawn length of a tangent (mm)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("file"); ap.add_argument("-o"); ap.add_argument("--tail", type=float, default=0.052)
a = ap.parse_args()
A = np.loadtxt(a.file); P, T = A[:, :3] * 1000, A[:, 3:6]
s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
cut = s[-1] - a.tail * 1000
tip = np.array([np.interp(cut, s, P[:, k]) for k in range(3)])
rod, ext = np.vstack([P[s <= cut], tip]), np.vstack([tip, P[s > cut]])
col = np.where(s <= cut, BLUE, ORANGE)

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY})
fig = plt.figure(figsize=(13, 9))
grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[2.1, 1])


def flat(ax, i, j, title):
    ax.plot(rod[:, i], rod[:, j], color=BLUE, lw=2, label="rod"); ax.plot(ext[:, i], ext[:, j], color=ORANGE, lw=2, label="extension past the tip")
    ax.scatter(P[:, i], P[:, j], c=col, s=22, zorder=3)
    ax.quiver(P[:, i], P[:, j], T[:, i] * ARROW, T[:, j] * ARROW, color=INK, angles="xy", scale_units="xy", scale=1, width=0.0025, zorder=4, label="tangent")
    for k, name in ((0, "base"), (len(P) - 1, "end")): ax.annotate(f"{name}\n({P[k, 0]:.0f}, {P[k, 1]:.0f}, {P[k, 2]:.0f})", (P[k, i], P[k, j]), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=8.5)
    ax.set_title(title, loc="left"); ax.set_xlabel("xyz"[i] + " (mm)"); ax.set_ylabel("xyz"[j] + " (mm)"); ax.grid(alpha=0.2); ax.spines[["top", "right"]].set_visible(False)


ax = fig.add_subplot(grid[0, 0]); flat(ax, 0, 1, "What the camera sees: x right, y down")
ax.set_aspect("equal", "datalim"); ax.margins(0.12); ax.invert_yaxis(); ax.legend(frameon=False, loc="lower left")
ax = fig.add_subplot(grid[1, 0]); flat(ax, 0, 2, "From above: depth z (away from the camera)")
ax.set_aspect("equal", "datalim"); ax.margins(0.12, 1.2)

ax = fig.add_subplot(grid[:, 1], projection="3d")
view = lambda V: (V[:, 0], V[:, 2], -V[:, 1])                # plot axes: right, forward, up in the image
ax.plot(*view(rod), color=BLUE, lw=2); ax.plot(*view(ext), color=ORANGE, lw=2); ax.scatter(*view(P), c=col, s=18, depthshade=False)
ax.quiver(*view(P), *view(T), length=ARROW, color=INK, lw=0.9, arrow_length_ratio=0.35)
c = (P.max(0) + P.min(0)) / 2; r = np.ptp(P, axis=0).max() / 2 + 20
ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[2] - r, c[2] + r); ax.set_zlim(-c[1] - r, -c[1] + r); ax.set_box_aspect((1, 1, 1))
ax.set_xlabel("x right (mm)"); ax.set_ylabel("z forward (mm)"); ax.set_zlabel("up in image, -y (mm)"); ax.view_init(22, -68); ax.set_title("3D, equal scale", loc="left")

fig.suptitle(f"{len(P)} points with unit tangents (arrows drawn {ARROW} mm long). Rod {cut:.0f} mm along the curve, extension {a.tail * 1000:.0f} mm.", x=0.02, ha="left")
fig.tight_layout()
out = a.o or os.path.splitext(a.file)[0] + ".png"
fig.savefig(out, dpi=130); print(out)
