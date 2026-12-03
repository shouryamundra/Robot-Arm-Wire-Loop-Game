# TensorRT experiment (not wired into the pipeline)

Runs the depth model as a TensorRT engine and compares it with the PyTorch path in `deploy/orin/`.
Needs `third_party/Fast-FoundationStereo` with weights (for the export), `onnx` and `trtexec`. Engines are specific to the GPU and TensorRT version: build on the machine that runs them.

```bash
python experiments/tensorrt/export_onnx.py 736 1280
```
```bash
cd outputs/trt && trtexec --onnx=ffs_736x1280.onnx --saveEngine=ffs_736x1280_fp16.engine --fp16 --skipInference
```
```bash
python experiments/tensorrt/compare.py
```

## Measured (RTX 2080, TensorRT 10.14.1)
Export 7 s (136 MB ONNX), engine build about 18 min (42 MB). Engine 208 ms + 4 ms transfers, against about 395 ms for the PyTorch depth step. Engine GPU memory about 2.8 GB.

On `deploy/orin/examples/`, engine against PyTorch (distance between rod traces):
| Example | median | max | end of extension |
|---|---|---|---|
| comp | 0.35 mm | 1.1 mm | 3.2 mm |
| helix_rolled | 0.26 mm | 2.9 mm | 4.8 mm |
| line | 0.20 mm | 1.0 mm | 0.9 mm |

Known problem: on D405 recordings (not in the repository) one trajectory failed with the engine and another differed by up to 9 mm. Cause not investigated.
To use it live, `deploy/orin/depth.py` would need the TensorRT Python bindings; that is not done.
