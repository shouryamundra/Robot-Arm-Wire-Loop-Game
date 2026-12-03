"""Self-occlusion of random rods: longest hidden arc from one view vs two views. Lab (half) scale, metres."""
import numpy as np
r, ds, dist = 0.005, 0.003, 0.5

def rod(rng, rho):
    while True:
        p, t, k = [np.zeros(3)], np.array([0, 0, 1.0]), np.zeros(3)
        for _ in range(140):
            k = 0.9 * k + rng.normal(0, 0.45 / rho, 3)
            pos = p[-1]; lat = np.linalg.norm(pos[:2])
            if lat > 0.045: k -= np.r_[pos[:2] / lat, 0] * (0.5 / rho)
            if pos[2] < 0.04: k += np.array([0, 0, 0.5 / rho])
            kp = k - (k @ t) * t; n = np.linalg.norm(kp)
            if n > 1 / rho: kp *= 1 / (rho * n)
            t = t + kp * ds; t /= np.linalg.norm(t); p.append(pos + t * ds)
            if p[-1][2] > 0.228: break
        P = np.array(p)
        if P[-1, 2] < 0.15 or np.abs(P[:, :2]).max() > 0.065 or P[:, 2].min() < -0.005: continue
        D = np.linalg.norm(P[:, None] - P[None], axis=2); i, j = np.indices(D.shape)
        if (D[np.abs(i - j) * ds > 4 * r] < 2 * r).any(): continue   # rod must not pass through itself
        return P

def hidden(P, C):
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    v = P - C; v /= np.linalg.norm(v, axis=1, keepdims=True)
    n = v - (v * T).sum(1)[:, None] * T; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    S = P - r * n                                                    # front-surface point of each cross-section
    d = S - C; L = np.linalg.norm(d, axis=1); d /= L[:, None]
    w = P[None] - C                                                  # (1,N,3)
    along = (w * d[:, None]).sum(2)                                  # (i,j)
    perp = np.linalg.norm(w - along[..., None] * d[:, None], axis=2)
    i, j = np.indices(perp.shape); far = np.abs(i - j) * ds > 4 * r
    return (far & (perp < r) & (along < L[:, None])).any(1)

def longest(h):
    best = run = 0
    for x in h: run = run + 1 if x else 0; best = max(best, run)
    return best * ds

def cam(az, el): return np.array([0, 0, 0.11]) + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

for rho in (0.02, 0.03, 0.05):
    rng = np.random.default_rng(1); res = {k: [] for k in ("1 view", 17, 45, 90, 180, "best of 2: pick 90 or 180")}
    for _ in range(400):
        P = rod(rng, rho)
        for _ in range(5):
            az, el = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(10, 45))
            h1 = hidden(P, cam(az, el)); res["1 view"].append(longest(h1))
            hs = {a: h1 & hidden(P, cam(az + np.radians(a), el)) for a in (17, 45, 90, 180)}
            for a, h in hs.items(): res[a].append(longest(h))
            res["best of 2: pick 90 or 180"].append(min(longest(hs[90]), longest(hs[180])))
    print(f"min bend radius {rho*1000:.0f} mm (2000 rod/view trials)")
    for k, v in res.items():
        v = np.array(v) * 1000
        print(f"  {str(k):28s} any hidden {100*(v>0).mean():5.1f}%   gap>25mm {100*(v>25).mean():5.1f}%   gap>35mm {100*(v>35).mean():5.1f}%   gap>50mm {100*(v>50).mean():5.1f}%")
