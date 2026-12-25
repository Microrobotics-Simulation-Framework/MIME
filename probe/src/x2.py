"""second code (quadratic velocity, linear pressure, another mesher and solver) on open scenes: prints the resistance matrices at two sizes"""
import json, numpy as np, fref, iface
from geo import Disc, Poly
E = iface.examples()
for n in ('film-disc', 'film-box', 'edge', 'closing', 'long', 'fall'):
    sc = E[n]; b = [Poly(np.array(sc['wall']['hull']), True, 6.)]
    for s in sc['solids']: q = Disc(s['disc'][:2], s['disc'][2]) if s['disc'] else Poly(np.array(s['conv'][0])); q.c = np.array(s['ref'], float); b.append(q)
    for q in (.3, .15):
        for lay in (1.6, 1.9, 1.4, 2.2):
            try: R, I = fref.solve(b, q=q, lay=lay); print(json.dumps(dict(name=n, q=q, nt=I['nt'], R=R.tolist())), flush=True); break
            except (RuntimeError, AssertionError) as e: print(json.dumps(dict(name=n, q=q, fail=repr(e)[:100])), flush=True)
