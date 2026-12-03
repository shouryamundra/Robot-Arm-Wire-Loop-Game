"""Full orientation at each trajectory point. numpy only; used by rod.py, scripts/live.py and scripts/add_frames.py."""
import numpy as np

COLUMNS = "x,y,z,tx,ty,tz,nx,ny,nz,bx,by,bz"
FORMAT = "%.4f %.4f %.4f  %.4f %.4f %.4f  %.4f %.4f %.4f  %.4f %.4f %.4f"


def frames(T, ref=(0, 0, 1)):
    """T (N,3) tangents -> (t, n, b), each (N,3) unit vectors. n is the direction at right angles to t with the largest positive component along
    `ref` (default: camera forward); b = t x n. Fails if the rod runs almost along `ref`, where n would be unstable and could flip."""
    t = T / np.linalg.norm(T, axis=1, keepdims=True)
    ref = np.asarray(ref, float) / np.linalg.norm(ref)
    n = ref - (t @ ref)[:, None] * t
    size = np.linalg.norm(n, axis=1)
    if size.min() < 0.2: raise RuntimeError(f"the rod runs almost along the reference direction at point {size.argmin() + 1}; choose another --ref")
    n /= size[:, None]
    return t, n, np.cross(t, n)
