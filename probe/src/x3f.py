"""second reference code on film scenes with convex solids in a plain closed room: python x3f.py SEED NAMES"""
import sys, json, numpy as np, fref, film
from geo import Disc, Poly
def means(sc, I):
    H = np.array(sc['wall']['hull']); a, b = H.min(0), H.max(0); m = np.ceil(b-a-1e-9).astype(int); c = np.floor(I['X']-a).astype(int); c = c[:, 0]*m[1]+c[:, 1]; w = np.bincount(c, I['W']); u = I['u']
    return dict(area=w.tolist(), u=[[(np.bincount(c, I['W']*u[:, d, k])/np.maximum(w, 1e-300)).tolist() for d in (0, 1)] for k in range(u.shape[2])])
for n in sys.argv[2].split(','):
    sc = film.one(int(sys.argv[1]), n); b = [Poly(np.array(sc['wall']['hull']), True, 6.)]
    for s in sc['solids']: q = Disc(s['disc'][:2], s['disc'][2]) if s['disc'] else Poly(np.array(s['conv'][0])); q.c = np.array(s['ref'], float); b.append(q)
    for q in (.3, .17):
        for lay in (1.6, 1.9, 1.4, 2.2):
            try: R, I = fref.solve(b, q=q, lay=lay, smin=3e-4); print(json.dumps(dict(name=sc['name'], q=q, nt=I['nt'], R=R.tolist(), M=means(sc, I))), flush=True); break
            except Exception as e: print(json.dumps(dict(name=sc['name'], q=q, fail=repr(e)[:100])), flush=True)
