"""(Run with a python that has pyrealsense2: the workstation system python, or `uv sync --extra realsense`.) Record one rod with one camera, raw, into rod_dataset/<camera>/<rod>/.   usage: python collect.py d435|d405 ROD_NAME [--root DIR] [--preview-only]
Saved (all PNG, raw units, 30 consecutive frames of the static scene at 1280x720, 15 fps):
  color_NNN.png      colour (BGR)
  depth_NNN.png      16-bit depth. D435: millimetres in the LEFT-IR frame. D405: units of depth_scale (0.1 mm), already in the colour frame
  depth_color_NNN    D435 only: the same depth aligned to the colour frame (what the old pipeline used)
  ir_left_NNN / ir_right_NNN   rectified infrared pair (D435: projector ON), the input for Fast-FoundationStereo
  *_median.png       per-pixel median over the 30 frames (depth: valid pixels only, 0 if < 10 valid)
  cam.npz, info.json intrinsics (colour + left IR), baseline, depth scale, extrinsics, serial, time"""
import sys, os, json, time, numpy as np, cv2, pyrealsense2 as rs
cam_name, rod = sys.argv[1].lower(), sys.argv[2]
root = sys.argv[sys.argv.index("--root") + 1] if "--root" in sys.argv else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "recordings")
preview_only = "--preview-only" in sys.argv
out = f"{root}/{cam_name}/{rod}"; N, W, H, FPS = 30, 1280, 720, 15
ctx = rs.context(); dev0 = [d for d in ctx.query_devices() if cam_name.upper() in d.get_info(rs.camera_info.name)]
if not dev0: raise SystemExit(f"{cam_name} not connected")
serial = dev0[0].get_info(rs.camera_info.serial_number)
if not preview_only and os.path.exists(out) and os.listdir(out): raise SystemExit(f"{out} already has files; pick another name")
def grab(kinds, n_frames):
    """Stream depth plus the given kinds ('color', 'ir') and return (frames, info). The D405 cannot stream colour and IR together (same sensor), so it is recorded in two passes."""
    cfg = rs.config(); cfg.enable_device(serial); cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    if "color" in kinds: cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    if "ir" in kinds:
        for a in (1, 2): cfg.enable_stream(rs.stream.infrared, a, W, H, rs.format.y8, FPS)
    pipe = rs.pipeline(); prof = pipe.start(cfg); sensor = prof.get_device().first_depth_sensor()
    if sensor.supports(rs.option.emitter_enabled): sensor.set_option(rs.option.emitter_enabled, 1)
    align = rs.align(rs.stream.color) if (cam_name == "d435" and "color" in kinds) else None
    for _ in range(45): pipe.wait_for_frames(15000)                                # let auto exposure settle
    rec = {k: [] for k in ("color", "depth", "depth_color", "ir_left", "ir_right")}
    need = ("depth",) + (("color",) if "color" in kinds else ()) + (("ir_left", "ir_right") if "ir" in kinds else ())
    while len(rec["depth"]) < n_frames:
        f = pipe.wait_for_frames(15000); z = f.get_depth_frame(); got = {"depth": z}
        if "color" in kinds: got["color"] = f.get_color_frame()
        if "ir" in kinds: got["ir_left"], got["ir_right"] = f.get_infrared_frame(1), f.get_infrared_frame(2)
        if not all(got.values()): continue
        for k, fr in got.items(): rec[k].append(np.asarray(fr.get_data()).copy())
        if align: rec["depth_color"].append(np.asarray(align.process(f).get_depth_frame().get_data()).copy())
    info = dict(scale=sensor.get_depth_scale(), name=prof.get_device().get_info(rs.camera_info.name))
    if "ir" in kinds:
        k1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile(); k2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        info.update(K_ir_left=Km(k1.get_intrinsics()), baseline=abs(k1.get_extrinsics_to(k2).translation[0]))
        if "color" in kinds:
            kc = prof.get_stream(rs.stream.color).as_video_stream_profile(); e = k1.get_extrinsics_to(kc)
            info.update(K_color=Km(kc.get_intrinsics()), R=np.array(e.rotation).reshape(3, 3), t=np.array(e.translation))
    if "color" in kinds and "K_color" not in info: info["K_color"] = Km(prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics())
    pipe.stop(); time.sleep(1)
    return rec, info
Km = lambda x: [[x.fx, 0, x.ppx], [0, x.fy, x.ppy], [0, 0, 1]]
n_frames = 1 if preview_only else N
if True: rec, info = grab(("color", "ir"), n_frames)           # D435 and D405 (on USB 3) both stream everything in one pass
else:
    rec, info = grab(("color",), n_frames); rec2, info2 = grab(("ir",), n_frames)
    rec["ir_left"], rec["ir_right"] = rec2["ir_left"], rec2["ir_right"]; info.update({k: v for k, v in info2.items() if k not in ("scale", "name")})
scale = info["scale"]
os.makedirs(out, exist_ok=True)
if preview_only:
    z = rec["depth"][0].astype(float) * scale * 1000; col = rec["color"][0]
    cm = cv2.applyColorMap(np.clip((z - 150) / (900 - 150) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO); cm[z == 0] = 0
    cv2.imwrite(f"{out}/preview.jpg", cv2.resize(np.hstack([col, cm]), (1280, 360))); print("preview", out + "/preview.jpg"); sys.exit()
for k, arr in rec.items():
    if not arr: continue
    for j, a in enumerate(arr): cv2.imwrite(f"{out}/{k}_{j:03d}.png", a)
    A = np.array(arr)
    if k.startswith("depth"):
        v = np.where(A > 0, A, np.nan).astype(np.float32)
        with np.errstate(all="ignore"): med = np.nanmedian(v, 0)
        med[(A > 0).sum(0) < 10] = 0; med = np.nan_to_num(med).astype(np.uint16)
    else: med = np.median(A, 0).astype(np.uint8)
    cv2.imwrite(f"{out}/{k}_median.png", med)
R, t = info.get("R", np.eye(3)), info.get("t", np.zeros(3))
np.savez(f"{out}/cam.npz", K_ir_left=np.array(info["K_ir_left"]), K_color=np.array(info["K_color"]), baseline=info["baseline"], depth_scale=scale, R_ir_to_color=R, t_ir_to_color=t)
json.dump(dict(camera=info["name"], serial=serial, rod=rod, frames=N, size=[W, H], fps=FPS, depth_scale=scale, baseline_m=info["baseline"], K_ir_left=info["K_ir_left"], K_color=info["K_color"],
               time=time.strftime("%Y-%m-%d %H:%M:%S"), projector="on" if cam_name == "d435" else "none (D405 has no projector)",
               note="depth_*: units of depth_scale, in the colour/left-imager frame." if cam_name == "d405" else ""), open(f"{out}/info.json", "w"), indent=1)
print("saved", out, {k: len(v) for k, v in rec.items() if v})
