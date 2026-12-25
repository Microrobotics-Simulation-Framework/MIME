"""python runr.py OX OY OZ DX DY DZ ECC L OUT RLIST DROPLIST: the multiplier CG over r and the inner stop, beside the in-rows loop; rows put wrong on purpose as control"""
import json
import sys
import numpy as np
from geom import Rig
from disc import Disc
from levels import Solver
from loop import Sys, direct
import others as o

a = sys.argv[1:]
off, d, ecc, L, out = [float(x) for x in a[:3]], [float(x) for x in a[3:6]], float(a[6]), int(a[7]), a[8]
dc = Disc(Rig(off, d, ecc, 1., L, 3.))
dc.assemble()
sv = Solver(dc, lambda *b: None)
S = Sys(sv)
F, G, D0 = dc.F, dc.G, dc.D0
S.norms(F, G)
Ud, pd, info = direct(S, F, G)
E = D0 - F.T @ Ud - Ud.T @ F + S.l.Dx(Ud).T @ S.l.Dx(Ud)
q = pd.T @ (dc.pj(S.B @ Ud) - G)
Ds = 0.5 * (E + E.T) + q + q.T
rec = dict(off=off, d=d, ecc=ecc, L=L, n=dc.n, rows=len(G), pieces=len(dc.leaves), Ds=Ds.tolist(), reference_reads_differ=float(np.linalg.norm(D0 - F.T @ Ud - G.T @ pd - Ds) / np.linalg.norm(Ds)), runs={})


def put(tag, h, **k):
    rec['runs'][tag] = dict(o.summary(h), rows_end=h[-1][2], energy_read_end=h[-1][3], hist=h, **k)
    print(tag, {x: (v if not isinstance(v, float) else '%.1e' % v) for x, v in o.summary(h).items()}, 'rows %.1e' % h[-1][2], k, flush=True)
    json.dump(rec, open(out, 'w'), default=lambda x: x.item())


put('in rows, block', o.inrows(sv, F, G, D0, Ud, Ds, True, 45))
for r in [float(x) for x in a[9].split(',')]:
    A = o.AL(sv, r)
    for dr in [float(x) for x in a[10].split(',')]:
        see = o.Seen(S, D0, Ud, Ds)
        _, _, i = o.alcg(S, A, F, G, see, 120, drop=dr)
        put('r %g drop %g' % (r, dr), see.h, **i)
if 'control' in a:                                             # one level's patches left out of the cycle
    A.patch[len(A.lv) - 4] = []
    see = o.Seen(S, D0, Ud, Ds)
    _, _, i = o.alcg(S, A, F, G, see, 120)
    put('control: one level left out', see.h, **i)
