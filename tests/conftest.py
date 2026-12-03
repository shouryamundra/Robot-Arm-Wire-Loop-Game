import os, pytest

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
REC = os.path.join(ROOT, "data", "recordings", "d405", "helix")
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(REC, "ffs_depth_m.npy")), reason="recordings not present")
