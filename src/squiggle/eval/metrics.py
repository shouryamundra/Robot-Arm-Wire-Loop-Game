"""Scoring. Real recordings have no ground truth except what is listed here; synthetic scenes have exact truth (sim.make_observation)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def dense(wp: np.ndarray, step: float = 0.001) -> np.ndarray:
    wp = np.asarray(wp, float); out = []
    for a, b in zip(wp[:-1], wp[1:]):
        n = max(int(np.linalg.norm(b - a) / step), 1); out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    out.append(wp[-1:]); return np.vstack(out)


def centerline_error(est: np.ndarray, truth: np.ndarray) -> dict:
    """Distance of the estimate to the true path (mm): mean/p95/max; coverage = share of the true path within 5 mm of the estimate; length ratio."""
    if len(est) < 2: return dict(mean=np.nan, p95=np.nan, max=np.nan, coverage=0.0, length_ratio=0.0)
    de, dt = dense(est), dense(truth)
    e = cKDTree(dt).query(de)[0] * 1000; cov = float((cKDTree(de).query(dt)[0] < 0.005).mean())
    L = lambda p: np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    return dict(mean=float(e.mean()), p95=float(np.percentile(e, 95)), max=float(e.max()), coverage=cov, length_ratio=float(L(est) / L(truth)))


def straightness(pts: np.ndarray) -> dict:
    """Model-free accuracy proxy for the straight `line` rod: rms / max distance (mm) from the best-fit line."""
    c = pts.mean(0); d = np.linalg.svd(pts - c, full_matrices=False)[2][0]; res = np.linalg.norm((pts - c) - np.outer((pts - c) @ d, d), axis=1)
    return dict(rms=float(res.std() * 1000), max=float(res.max() * 1000))


def consensus_error(estimates: dict[str, np.ndarray]) -> dict[str, float]:
    """No ground truth: distance (mm, mean over the estimate) of each approach's centreline to the point-wise median of the other approaches.
    Agreement, NOT accuracy: methods can share a bias."""
    out = {}
    names = [n for n, p in estimates.items() if len(p) > 3]
    for n in names:
        others = [dense(estimates[m], 0.002) for m in names if m != n]
        if not others: out[n] = np.nan; continue
        trees = [cKDTree(o) for o in others]; mine = dense(estimates[n], 0.002)
        d = np.stack([t.query(mine)[0] for t in trees], 0)
        out[n] = float(np.median(d, axis=0).mean() * 1000)
    return out
