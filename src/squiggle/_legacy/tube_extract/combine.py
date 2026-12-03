"""Choose between the depth estimate (A) and the silhouette estimate (B) by whether they agree."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from .estimates import TubeEstimate


def choose_estimate(a: TubeEstimate, b: TubeEstimate, agree_dist: float = 0.015, min_agreement: float = 0.7):
    """Return (estimate, note).

    A and B fail in different ways (A stops at depth holes, B is jittery or misses the start), so when one is missing
    take the other. When both exist and agree on the stretch they share, take the longer one: the shorter one most
    likely just stopped early. When they disagree, trust A (depth is metric) and say so in the note.
    """
    if not b.ok:
        return a, "A only (B found nothing)"
    if not a.ok:
        return b, "B only (A found nothing)"
    shorter, longer = (a, b) if len(a.forward) <= len(b.forward) else (b, a)
    gap = cKDTree(longer.centerline).query(shorter.forward)[0]
    agreement = float((gap < agree_dist).mean())
    if agreement >= min_agreement:
        return replace(longer, method="A+B"), f"agree ({agreement:.2f}), took the longer"
    return a, f"disagree ({agreement:.2f}), kept A"
