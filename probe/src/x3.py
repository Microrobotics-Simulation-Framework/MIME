"""second code on every trial scene it can take (one plain room, convex solids, no open side): python x3.py PART PARTS"""
import sys, json, numpy as np, fref, gen
from geo import Disc, Poly
a, n = map(int, sys.argv[1:]); L = [s for s in gen.scenes(90210) if not s['wall']['blocks'] and not s['wall']['ends'] and all(len(q['conv']) < 2 and q['body'] >= 0 for q in s['solids'])]
for sc in L[a::n]:
    b = [Poly(np.array(sc['wall']['hull']), True, 6.)]
    for s in sc['solids']: q = Disc(s['disc'][:2], s['disc'][2]) if s['disc'] else Poly(np.array(s['conv'][0])); q.c = np.array(s['ref'], float); b.append(q)
    for q in (.3, .17):
        for lay in (1.6, 1.9, 1.4, 2.2):
            try: R, I = fref.solve(b, q=q, lay=lay, smin=3e-4); print(json.dumps(dict(name=sc['name'], q=q, nt=I['nt'], R=R.tolist())), flush=True); break
            except Exception as e: print(json.dumps(dict(name=sc['name'], q=q, fail=repr(e)[:100])), flush=True)
