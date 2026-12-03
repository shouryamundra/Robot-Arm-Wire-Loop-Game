"""Add the normal and binormal to a saved trajectory file "x y z tx ty tz": writes "x y z  tx ty tz  nx ny nz  bx by bz", the same columns as
deploy/orin/rod.py. The rule is in deploy/orin/frames.py.

    python3 scripts/add_frames.py outputs/waypoints/helix_live_xyz_tangent.txt [-o out.txt] [--ref 0 0 1]
"""
import argparse
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "deploy", "orin"))
from frames import COLUMNS, FORMAT, frames

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("file"); ap.add_argument("-o"); ap.add_argument("--ref", type=float, nargs=3, default=[0, 0, 1])
a = ap.parse_args()
A = np.loadtxt(a.file)
rows = np.hstack([A[:, :3], *frames(A[:, 3:6], a.ref)])
out = a.o or a.file.replace("_tangent.txt", "").replace(".txt", "") + "_frames.txt"
with open(out, "w") as f:
    f.write("# frame=D435_left_infrared convention=RDF(x_right,y_down,z_forward) columns=%s units=m ref=%g,%g,%g\n" % (COLUMNS, *a.ref))
    for row in rows: f.write(FORMAT % tuple(row) + "\n")
print(out)
