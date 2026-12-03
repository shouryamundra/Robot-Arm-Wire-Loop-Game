"""Export the depth model to ONNX at the D435 size (720x1280 padded to 736x1280), using the repo's single-ONNX recipe with a memory-light cost volume.

    python experiments/tensorrt/export_onnx.py 736 1280      # needs third_party/Fast-FoundationStereo and its weights"""
import sys, os, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path[:0] = [ROOT + "/third_party/Fast-FoundationStereo/scripts", ROOT + "/third_party/Fast-FoundationStereo"]
import make_single_onnx as m                     # sets TORCH_COMPILE_DISABLE before torch is used
import torch, torch.nn.functional as F
H, W, ITERS, MAXD = int(sys.argv[1]), int(sys.argv[2]), 8, 256
def gwc(ref, tar, maxdisp, num_groups, normalize=True):
    B, C, h, w = ref.shape
    r, t = (x.view(B, num_groups, C // num_groups, h, w) for x in (ref, tar))
    if normalize: r, t = (F.normalize(x.float(), dim=2).to(ref.dtype) for x in (r, t))
    return torch.stack([F.pad((r[..., d:] * t[..., :w - d]).sum(2), (d, 0)) for d in range(maxdisp)], 2)
model = torch.load(ROOT + "/third_party/ffs_weights_dl/fast/model_best_bp2_serialize.pth", map_location="cpu", weights_only=False)
if not hasattr(model.args, "normalize") and "normalize" not in model.args: model.args.normalize = True
model.args.max_disp, model.args.valid_iters, model.args.mixed_precision = MAXD, ITERS, False
model.cuda().eval()
m._fs_module.normalize_image = lambda x: x
m._fs_module.build_gwc_volume_optimized_pytorch1 = gwc
m._fs_module.build_concat_volume_optimized_pytorch1 = m._build_concat_volume_onnx
wrap = m.FastFoundationStereoSingleOnnx(model).cuda().eval()
x = torch.randn(1, 3, H, W, device="cuda")
os.makedirs(ROOT + "/outputs/trt", exist_ok=True); out = f"{ROOT}/outputs/trt/ffs_{H}x{W}.onnx"; t = time.time()
with torch.no_grad(): torch.onnx.export(wrap, (x, x), out, opset_version=17, input_names=["left_image", "right_image"], output_names=["disparity"], do_constant_folding=True, dynamo=False)
print("exported", out, "%.0f s, %.0f MB, peak GPU %.1f GB" % (time.time() - t, os.path.getsize(out) / 1e6, torch.cuda.max_memory_allocated() / 1e9))
