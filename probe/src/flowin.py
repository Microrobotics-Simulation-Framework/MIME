"""the reference's flow as proj.py wants it: from the file named in FLOWFILE"""
import os, numpy as np
from flowfast import Fast
f = Fast(os.environ.get('FLOWFILE', 'r_flow.npz'))
def speed(X):
    u = np.concatenate([f(X[i:i + 200000] - [float(os.environ.get("SHIFT", 0)), 0, 0]) for i in range(0, len(X), 200000)]); print('{"lost": %s, "places": %d}' % (f.lost, len(X)), flush=True); return u
