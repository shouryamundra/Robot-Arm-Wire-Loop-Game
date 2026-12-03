import numpy as np, sys, glob, os
sys.path.insert(0,"src")
from squiggle import load_recording, APPROACHES, ObjectSpec
from squiggle.eval.stl_truth import register
from squiggle.eval.metrics import centerline_error
spec=ObjectSpec.lab_tape_roll()
R="/home/aruw/Documents/robot_data/rod_dataset_side/"
comp=[("d405/comp","data/recordings/d405/comp"),("d435/comp","data/recordings/d435/comp"),("d405/comp_side",R+"d405/comp_side")]
print("== A. STL-scored mean error mm (coverage) by depth source")
for name,p in comp:
    row=[]
    for src in ("ffs","camera"):
        o=load_recording(p,src,frames=True); res={a:APPROACHES[a].run(o,spec,plan=False) for a in ("a2-geodesic","a3-colourfree")}
        if src=="ffs": truth,_=register(o,res["a2-geodesic"].donut)
        for a,r in res.items():
            if r.error or not r.centerline.ok: row.append(f"{src} {a[:2]}: fail"); continue
            e=centerline_error(r.centerline.points,truth); row.append(f"{src} {a[:2]}: {e['mean']:.1f} ({e['coverage']:.2f})")
    print(f"{name:16s}"," | ".join(row))
print("== B. donut agreement, colour locator vs size locator (ffs depth)")
recs=sorted(glob.glob("data/recordings/*/*"))+[R+"d405/comp_side",R+"d405/side_test",R+"d435/tilt_test2"]
for p in recs:
    if not os.path.exists(p+"/ffs_depth_m.npy"): continue
    o=load_recording(p,"ffs",frames=True)
    try:
        c=APPROACHES["a2-geodesic"].run(o,spec,plan=False).donut; s=APPROACHES["a3-colourfree"].run(o,spec,plan=False).donut
        d=np.linalg.norm(c.centre-s.centre)*1000; dxy=np.linalg.norm(np.array(c.xy)-np.array(s.xy))*1000
        print(f"{p.split('recordings/')[-1].split('rod_dataset_side/')[-1]:16s} centre apart {d:5.1f} mm (in plane {dxy:5.1f}); radius colour {c.radius*1000:.0f} / size {s.radius*1000:.0f} mm; top {c.top*1000:.0f}/{s.top*1000:.0f}")
    except Exception as ex: print(p, "error", str(ex)[:80])
