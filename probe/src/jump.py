"""false jumps by the points: a body moves over the lattice in small steps, 48 a cell; error of the resistance against n = 18. python jump.py out.json kind gap a dir"""
import sys, json, numpy as np, leanb as L, pts
from rest2 import get
out, kind, g, a, way = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]; C0, B, _ = get(kind, g); o = {}; h = 1.; Ls = L.lengths(h, a)
for sp in ('n18', 'n6', 'n4', 'c1e-1', 'c1e-2', 'c1e-3'):
    v = []
    for i in range(49):
        d = np.array([1., 0.] if way == 'x' else [.6, .8])*i/48; P = [C0]+[np.array(b, float)+d for b in B]; ref = [b.mean(0) for b in P[1:]]; L.quad = pts.Rule(None, int(sp[1:])) if sp[0] == 'n' else pts.Rule(float(sp[1:]), Ls=Ls, count='auto'); S = L.Space(P, ref, (.137, .211), h, a, Ls=Ls); v.append(np.diag(S.R())[:3].tolist())
    o[sp] = v; e = 100*(np.array(v)/np.array(o['n18'])-1); s = np.abs(np.diff(e, axis=0)); T = np.array(o['n18']); print(kind, g, a, way, sp, 'error worst %.3f%%, largest change of it in a step %.3f%% (median %.4f); true change in a step up to %.2f%%' % (abs(e).max(), s.max(), np.median(s), 100*abs(np.diff(T, axis=0)/T[1:]).max()), flush=True); json.dump(o, open(out, 'w'))
