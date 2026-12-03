"""Fast-FoundationStereo (FFS) wrapper: rectified IR pair -> disparity (px) -> depth (m). Needs the `ffs` extra (torch) and a GPU.
Input is the rectified left/right IR images (grey tiled to 3 channels), scale 1.0, valid_iters 8, max_disp 256, fp16. Output is DISPARITY, never colour;
depth = fx * baseline / max(disp, 0.5). Code and weights: third_party/Fast-FoundationStereo (set SQUIGGLE_FFS to override)."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
FFS_DIR = os.environ.get("SQUIGGLE_FFS", os.path.join(ROOT, "third_party", "Fast-FoundationStereo"))
WEIGHTS = os.environ.get("SQUIGGLE_FFS_WEIGHTS", os.path.join(ROOT, "third_party", "ffs_weights_dl", "fast", "model_best_bp2_serialize.pth"))
_MODEL = None


def _load(max_disp: int, iters: int):
    global _MODEL
    import torch
    if FFS_DIR not in sys.path: sys.path.insert(0, FFS_DIR)
    if _MODEL is None:
        path = WEIGHTS if os.path.exists(WEIGHTS) else os.path.join(FFS_DIR, "weights", "fast", "model_best_bp2_serialize.pth")
        _MODEL = torch.load(path, map_location="cpu", weights_only=False)
        if not hasattr(_MODEL.args, "normalize") and "normalize" not in _MODEL.args: _MODEL.args.normalize = True   # the released config lacks it; the function default is True
        _MODEL.cuda().eval()
    _MODEL.args.valid_iters, _MODEL.args.max_disp = iters, max_disp
    return _MODEL


def disparity(left: np.ndarray, right: np.ndarray, scale: float = 1.0, iters: int = 8, max_disp: int = 256) -> np.ndarray:
    import torch
    m = _load(max_disp, iters)
    from core.utils.utils import InputPadder   # after _load: it puts the FFS repo on sys.path
    a = [np.tile(x[..., None], (1, 1, 3)) if x.ndim == 2 else x[..., :3] for x in (left, right)]
    if scale != 1: a = [cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for x in a]
    H, W = a[0].shape[:2]
    t = [torch.as_tensor(x).cuda().float()[None].permute(0, 3, 1, 2) for x in a]
    pad = InputPadder(t[0].shape, divis_by=32, force_square=False); t = pad.pad(*t)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
        d = m.forward(*t, iters=iters, test_mode=True, optimize_build_volume="pytorch1")
    d = pad.unpad(d.float()).cpu().numpy().reshape(H, W) / scale
    return d if scale == 1 else cv2.resize(d, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_LINEAR)   # back to the input size


def depth_from_recording(path: str) -> np.ndarray:
    """Run FFS on a recording's ir_left_median/ir_right_median, write ffs_disparity_px.npy + ffs_depth_m.npy next to them, return the depth."""
    c = np.load(os.path.join(path, "cam.npz")); f, B = float(c["K_ir_left"][0, 0]), float(c["baseline"])
    L, R = (cv2.imread(os.path.join(path, f"ir_{s}_median.png"), 0) for s in ("left", "right"))
    d = disparity(L, R); z = (f * B / np.maximum(d, 0.5)).astype(np.float32)
    np.save(os.path.join(path, "ffs_disparity_px.npy"), d.astype(np.float32)); np.save(os.path.join(path, "ffs_depth_m.npy"), z); return z
