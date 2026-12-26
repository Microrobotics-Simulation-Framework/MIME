"""Held thin sheet between a box and a floor; both gaps g. Work matrix and the speed below the sheet, lists of functions compared."""
import sys, json
from slim import *
from scene import rect
kw = dict(a.split('=') for a in sys.argv[2:]); g = float(kw['g']); out = {}; h = float(kw.get('h', 1)); lev = int(kw.get('lev', 0))
sets = kw.get('sets', 'S,+k,+gn,+cn,+n,all').split(','); need = []; NB = 3
for q in sets: need += [f for f in names(q, NB) if f not in need]
for t in map(float, kw['t'].split(',')):
    y = g + t + g; sc = (rect(0, 7, 0, 5), [rect(1.2, 5.8, g, g + t), rect(2.4, 4.6, y, y + 1.3)], [1])
    C = Case('sheet', g, h, need, small=.1, levels=lev, p=int(kw.get('p', 3)), scn=sc, nq=8, below=g); out[t] = {q: (lambda z: np.diag(z[0]).tolist() + (100 * np.diag(z[1]) / np.diag(z[0])).tolist())(C.solve(names(q, NB), sub=C.K2)) for q in sets}; print(g, t, h, C.npt, {q: [round(v, 4) for v in r] for q, r in out[t].items()}, flush=True)
json.dump(out, open(sys.argv[1], 'w'))
