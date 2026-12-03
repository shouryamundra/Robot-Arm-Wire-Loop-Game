"""How far apart can waypoints be if the robot moves in straight lines between them? Measured on the rod STL (design analysis only, not perception).

    python scripts/waypoint_spacing.py          # prints the table, writes outputs/waypoints/spacing.png

The rod STL is flat (x-z plane) and 10 mm thick: the vertices at y = +5 mm sit exactly over its centerline.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#b5b3ac", "#33322e"


def stl_centerline(step=0.1):
    """(N,2) x, z in mm from base to tip, one point per `step` mm."""
    raw = open(os.path.join(ROOT, "resources/stl/00_half_scale_original_base_rod.stl"), "rb").read()
    tri = np.frombuffer(raw[84:], dtype=[("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")])["v"].reshape(-1, 3)
    V = np.unique(tri.round(3), axis=0)
    P = V[(np.abs(V[:, 1] - 5) < 0.002) & (V[:, 2] > 3)][:, [0, 2]]
    left, order = list(range(len(P))), [int(P[:, 1].argmin())]
    left.remove(order[0])
    while left:                                                   # chain nearest neighbours from the base up
        order.append(left.pop(int(np.linalg.norm(P[left] - P[order[-1]], axis=1).argmin())))
    return resample(P[order], step)


def resample(P, step, offset=0.0):
    """Points every `step` of arc length along polyline P, starting `offset` in; both ends are always kept."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    g = np.unique(np.r_[0, np.arange(offset, s[-1], step), s[-1]])
    return np.stack([np.interp(g, s, P[:, k]) for k in range(P.shape[1])], 1)


def chord_error(curve, spacing):
    """Largest distance (mm) from the true curve to the straight segments, worst over where the first waypoint falls."""
    return max(cKDTree(resample(resample(curve, spacing, o), 0.05)).query(curve)[0].max() for o in np.linspace(0, spacing, 20, endpoint=False))


def bend_radius(curve, step=0.1):
    heading = np.unwrap(np.arctan2(*np.diff(curve, axis=0).T))
    k = np.abs(heading[20:] - heading[:-20]) / (20 * step)        # curvature over 2 mm
    return 1 / np.percentile(k, 99)


if __name__ == "__main__":
    C = stl_centerline()
    rho = bend_radius(C)
    S = np.array([4, 6, 8, 10, 12, 15, 20, 25, 30])
    E = np.array([chord_error(C, s) for s in S])
    print(f"rod diameter 10.0 mm, tightest bend radius {rho:.1f} mm")
    for s, e in zip(S, E): print(f"spacing {s:2d} mm -> max straight-line error {e:.2f} mm (s^2/8R = {s * s / 8 / rho:.2f})")

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.25, 1, 1.35]})
    arc = np.arange(len(C)) * 0.1
    part = C[(arc >= 60) & (arc <= 240)]                           # the two big bends and the straight run between them

    def rod(a):
        t = np.gradient(part, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; n = np.c_[-t[:, 1], t[:, 0]]
        a.fill(*np.r_[part + 5 * n, (part - 5 * n)[::-1]].T, color=GREY, alpha=0.35, lw=0, label="rod (10 mm)")
        a.plot(*part.T, color=INK, lw=1.2, label="true centerline")
        a.set_aspect("equal"); a.set_xlabel("x (mm)")

    rod(ax[0])
    for s, col in ((10, BLUE), (30, ORANGE)):
        W = resample(part, s)
        ax[0].plot(*W.T, color=col, lw=2, marker="o", ms=5, label=f"{s} mm waypoints: {chord_error(part, s):.1f} mm off")
    ax[0].set_ylabel("height (mm)"); ax[0].set_title("The two big bends of the STL rod", loc="left")
    ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9)

    rod(ax[1])
    for s, col in ((10, BLUE), (30, ORANGE)):
        ax[1].plot(*resample(part, s).T, color=col, lw=2, marker="o", ms=6)
    mid = part[int(np.abs(part[:, 0] - part[:, 0].min()).argmin())]  # apex of the left-most bend
    ax[1].set_xlim(mid[0] - 8, mid[0] + 22); ax[1].set_ylim(mid[1] - 22, mid[1] + 22); ax[1].set_title("Zoom on one bend", loc="left")

    x = np.linspace(4, 30, 100)
    ax[2].plot(x, x * x / 8 / rho, color=GREY, lw=2, ls="--", label=f"formula s² / (8 × {rho:.0f})")
    ax[2].plot(S, E, color=BLUE, lw=2, marker="o", ms=6, label="measured on the STL")
    for s in (10, 15, 20, 30):
        e = E[list(S).index(s)]; ax[2].annotate(f"{e:.1f}", (s, e), textcoords="offset points", xytext=(-6, 7), ha="right")
    ax[2].axvline(10, color=INK, lw=0.8, alpha=0.4); ax[2].text(10.3, E.max() * 0.62, "use 10 mm")
    ax[2].set_xlabel("waypoint spacing along the rod (mm)"); ax[2].set_ylabel("max distance from true curve (mm)")
    ax[2].set_title("Straight-line error vs spacing", loc="left"); ax[2].grid(alpha=0.25); ax[2].legend(frameon=False)

    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "outputs/waypoints"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "outputs/waypoints/spacing.png"), dpi=140)
