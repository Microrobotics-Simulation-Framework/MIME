"""counts of a dense scene from thinned points, no matrix: unknowns alive, stored numbers"""
from form3 import *; from scene3 import Scene3; import sys, json
a = dict(q.split('=') for q in sys.argv[2:]); S = Scene3('scenes3/%s.json' % sys.argv[1])
o = {k: float(v) for k, v in a.items()}; f = Form3(S.bodies, S.room, S.al, h=o.pop('cell', 1.), nq=3, **o); f.points(S); G = f.groups(); pos = np.full(f.N, -1, np.int64); ids = np.zeros(f.N, np.int64); C = []
for q in G: w = np.ones(len(q)); C.append(np.sort(f.block(f.x[q], f.lab[q], w, w, 9, pos, ids, None, False)[0]))
seen = np.zeros(f.N, bool)
for c in C: seen[c] = True
new = np.cumsum(seen)-1; C = [new[c] for c in C]; ip, ix = pattern(int(seen.sum()), np.r_[0, np.cumsum([len(c) for c in C])].astype(np.int64), np.concatenate(C).astype(np.int64)); print(sys.argv[1:], 'ramps', [round(w, 3) for w in f.ws], 'points', f.npt, 'unknowns', int(seen.sum()), 'stored M', round(len(ix)/1e6, 1), 'cols', round(np.mean([len(c) for c in C])), flush=True)
