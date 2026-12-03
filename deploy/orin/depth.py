"""Infrared pair -> depth (m) with Fast-FoundationStereo on the GPU. Same settings as the project's squiggle/stereo/ffs.py."""
import os
import sys

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")          # the model marks a few functions torch.compile; that needs triton, which we do without

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "model"))


def gwc_volume(ref, tar, maxdisp, num_groups, normalize=True):
    """Same volume as the model's build_gwc_volume_optimized_pytorch1, filled one disparity at a time. The original needs torch.compile to
    fuse its steps; without it, it allocates several extra GB."""
    B, C, H, W = ref.shape
    r, t = (x.reshape(B, num_groups, C // num_groups, H, W) for x in (ref, tar))
    if normalize: r, t = (torch.nn.functional.normalize(x.float(), dim=2).to(ref.dtype) for x in (r, t))
    out = ref.new_zeros(B, num_groups, maxdisp, H, W)
    for d in range(maxdisp): out[:, :, d, :, d:] = (r[..., d:] * t[..., :W - d]).sum(2)
    return out


def load(weights=os.path.join(HERE, "weights", "model.pth")):
    model = torch.load(weights, map_location="cpu", weights_only=False)
    if not hasattr(model.args, "normalize") and "normalize" not in model.args: model.args.normalize = True
    sys.modules["core.foundation_stereo"].build_gwc_volume_optimized_pytorch1 = gwc_volume
    return model.cuda().eval()


def median(frames):
    """Per-pixel median of a list of uint8 images, on the GPU (same result as numpy's median cast to uint8)."""
    if len(frames) == 1: return frames[0]
    s = torch.from_numpy(np.stack(frames)).cuda().sort(dim=0).values
    n = len(frames)
    m = s[n // 2] if n % 2 else ((s[n // 2 - 1].short() + s[n // 2].short()) // 2).byte()
    return m.cpu().numpy()


def depth(model, left, right, fx, baseline, scale=1.0, iters=8, max_disp=256):
    """left, right: rectified grey infrared images -> depth (H,W) float32 metres, same size as the input."""
    from core.utils.utils import InputPadder
    model.args.valid_iters, model.args.max_disp = iters, max_disp
    a = [np.tile(x[..., None], (1, 1, 3)) for x in (left, right)]
    if scale != 1: a = [cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for x in a]
    h, w = a[0].shape[:2]
    t = [torch.from_numpy(np.ascontiguousarray(x)).cuda().float()[None].permute(0, 3, 1, 2) for x in a]
    pad = InputPadder(t[0].shape, divis_by=32, force_square=False); t = pad.pad(*t)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
        d = model.forward(*t, iters=iters, test_mode=True, optimize_build_volume="pytorch1")
    d = pad.unpad(d.float()).cpu().numpy().reshape(h, w) / scale
    if scale != 1: d = cv2.resize(d, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_LINEAR)
    z = (fx * baseline / np.maximum(d, 0.5)).astype(np.float32)
    z[~np.isfinite(z)] = 0
    return z
