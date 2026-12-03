"""Compute Fast-FoundationStereo depth for recordings that lack ffs_depth_m.npy (needs `uv sync --extra ffs` and a GPU).
    uv run python scripts/run_ffs.py [recording_dir ...]   (default: every recording without ffs_depth_m.npy)"""
import os, sys
from squiggle import list_recordings
from squiggle.stereo.ffs import depth_from_recording

for p in (sys.argv[1:] or [r for r in list_recordings() if not os.path.exists(os.path.join(r, "ffs_depth_m.npy"))]):
    z = depth_from_recording(p); print(p, "depth range", float(z.min()), float(z.max()))
