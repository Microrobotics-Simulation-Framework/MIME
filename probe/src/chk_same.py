"""python chk_same.py POSE GAP OUT [h L m]: the first rig's two spheres through this layer, by its own fixed rule (order 4) and by the closed rule."""
import csv, json, sys, time
import numpy as np
from geom import Rig, Body, Ellipsoid
from disc import Disc
from levels import Solver
from loop import Sys, block_cg, count, direct


def first(p, gap, h, L, m, order=None, **k):
    row = list(csv.DictReader(open('poses.csv')))[p]
    off, d = (np.array([float(row[q + c]) for c in 'xyz']) for q in ('off_', 'd_'))
    ecc = {0.03: 3.97, 0.01: 3.99, 0.1: 3.9}[gap]
    b = Body([Ellipsoid(off + ecc * d, 3.0)], length=3.0)
    return Rig([b], Ellipsoid(off, 7.0), off + (ecc + 3 + (4 - ecc) / 2) * d, h, L, m, order=order, **k)


def solve(r):
    t = time.time()
    dc = Disc(r)
    dc.assemble()
    S = Sys(Solver(dc, lambda *a: None))
    U, p, H = block_cg(S, dc.F, dc.G)
    Ud, pd, info = direct(S, dc.F, dc.G, lambda *a: None)
    DU, x = S.l.Dx(Ud), dc.F.T @ Ud
    E = dc.D0 - x - x.T + DU.T @ DU
    return dict(unknowns=dc.n, pieces=len(dc.leaves), steps=count(H, 'whole'), whole=[q['whole'] for q in H], drag=E.tolist(), residual=info['residual'], closure=dc.closure,
                volume=sum(l.vol for l in dc.leaves), stat={k: int(v) for k, v in r.stat.items()}, seconds=time.time() - t)


if __name__ == '__main__':
    a = sys.argv
    q = (float(a[4]), int(a[5]), float(a[6])) if len(a) > 4 else (1.0, 3, 3.0)
    out = {}
    for o, k in (('order4', dict(order=4)), ('closed', {}), ('closed_more', dict(orders=(8, 10, 16)))):
        out[o] = R = solve(first(int(a[1]), float(a[2]), *q, **k))
        print(o, {k: v for k, v in R.items() if k not in ('drag', 'whole')}, flush=True)
        json.dump(out, open(a[3], 'w'), default=float)
    A = np.array(out['closed_more']['drag'])
    for k in ('order4', 'closed'):
        print(k, 'against closed_more', np.linalg.norm(A - np.array(out[k]['drag'])) / np.linalg.norm(A))
