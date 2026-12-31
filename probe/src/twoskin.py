"""twoskin.py: twotri.py with the round-skin rule put on sharp outlines too: table free at the skin, times D^2 (POW=1: planted, slope not nought)"""
import sys, os, runpy, inspect, numpy as np
os.environ["TAU"] = "0"
import tri; from tri import Tri; from taylor import T
src = inspect.getsource(Tri.table); src = src[src.index('def table'):]; a = "S[:3 * nv].reshape(nv, 3)[rim] = 0; S[3 * nv:][one & rim[u[:, 0]]] = 0;"; assert a in src; exec(src.replace(a, 'pass;'), tri.__dict__); Tri.table = staticmethod(tri.table); old = Tri.funcs
def funcs(s, X):
    I, v = old(s, X); D = s.dist(*T.xy(X)); D.c = np.nan_to_num(D.c); p = [q[:, None] for q in (D * D if os.environ.get('POW', '2') == '2' else D).d2()]
    return I, np.stack([p[0] * v[0], p[1] * v[0] + p[0] * v[1], p[2] * v[0] + p[0] * v[2], p[3] * v[0] + 2 * p[1] * v[1] + p[0] * v[3], p[4] * v[0] + p[1] * v[2] + p[2] * v[1] + p[0] * v[4], p[5] * v[0] + 2 * p[2] * v[2] + p[0] * v[5]])
Tri.funcs = funcs; sys.argv = ['twotri.py'] + sys.argv[1:]; runpy.run_path('twotri.py', run_name='__main__')
