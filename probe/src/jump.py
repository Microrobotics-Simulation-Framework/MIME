"""python jump.py [tie] CASE... : functions with two values on one wet face, and the sum of the flux rows; tie=0 the split as it was, tie=1 mended.
CASE: a name of mk.keys(), optionally name@seed."""
import sys
import numpy as np
from base import CASE, build
from geom import gauss01
from mesh import Disc, Mesh
from cellfn import lattice_eval
from mk import keys


def jumps(dc):
    M, seen, worst, bad = dc.mesh, {}, 0.0, 0
    for u, l in enumerate(dc.fl):
        for d, sg, P, W in l:
            seen.setdefault((d, P.tobytes()), []).append((u, P))

    def trace(u, P):
        cf = M.fn[u]
        gk, H = M.local(u)
        return dict(zip(gk[:H.shape[1]].tolist(), (lattice_eval(cf.x0, cf.h, P)[:, cf.sh] @ H[:len(cf.sh)]).T))
    for l in seen.values():
        (u, P), (v, _) = l
        a, b = trace(u, P), trace(v, P)
        e = max(float(abs(a.get(k, 0) - b.get(k, 0)).max()) for k in set(a) | set(b))
        worst, bad = max(worst, e), bad + (e > 1e-11)
    return len(seen), bad, worst


if __name__ == '__main__':
    K = keys()
    for q in sys.argv[1:]:
        n, _, sd = q.partition('@')
        c = dict(CASE)
        for a in K[n].split():
            k, v = a.split('=')
            c[k] = type(CASE[k])(float(v)) if not isinstance(CASE[k], str) else v
        if sd:
            c['seed'] = int(sd)
        geo, t = build(c)
        geo.vr = (gauss01(3), gauss01(2))
        for tie in (False, True):
            Mesh.tie = tie
            dc = Disc(t, bool(c['split']))
            print(q, 'mended' if tie else 'as was', 'functions', dc.mesh.nf, 'copies tied', getattr(dc.mesh, 'tied', 0), 'faces %d, two-valued %d, worst %.1e' % jumps(dc), flush=True)
