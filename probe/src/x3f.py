"""second reference code on film scenes with convex solids in a plain closed room: python x3f.py SEED NAMES"""
import sys, json, numpy as np, fref, film
from geo import Disc, Poly
for n in sys.argv[2].split(','):
    sc = film.one(int(sys.argv[1]), n); b = [Poly(np.array(sc['wall']['hull']), True, 6.)]
    for s in sc['solids']: q = Disc(s['disc'][:2], s['disc'][2]) if s['disc'] else Poly(np.array(s['conv'][0])); q.c = np.array(s['ref'], float); b.append(q)
    for q in (.3, .17):
        for lay in (1.6, 1.9, 1.4, 2.2):
            try: R, I = fref.solve(b, q=q, lay=lay, smin=3e-4); print(json.dumps(dict(name=sc['name'], q=q, nt=I['nt'], R=R.tolist())), flush=True); break
            except Exception as e: print(json.dumps(dict(name=sc['name'], q=q, fail=repr(e)[:100])), flush=True)
