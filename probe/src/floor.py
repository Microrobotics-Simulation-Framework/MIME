"""floor.py OUT CASE: why the thin-gap cases stay above 1e-10: graph start, corrections back in the rows; the block made conjugate to the last block only
(the loop as it is), to all blocks, and one column at a time to the last. Records whole residual, loss of conjugacy to the older blocks, size spread of the step."""
import json, sys
import numpy as np
from disc import Disc
from gcases import rig
from graph import Graph
from levels import Solver
from loop import Sys

nr = np.linalg.norm
out, name = sys.argv[1:3]
dc = Disc(rig(name))
dc.assemble()
S = Sys(Solver(dc, lambda *a: None))
g = Graph(dc, S.B)
pj, F, G, l = g.pj, dc.F, g.pj(dc.G), S.l
rec = dict(case=name)
for mode in ('last', 'all', 'column'):
    S.norms(F, G)
    U = g.start(G)
    Qs, H = [], []
    for k in range(46):
        KU = l.Dty(l.Dx(U))
        rr = F - KU
        p = pj(g.read(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        h = dict(whole=w, scaled=sc, rows=rows)
        H.append(h)
        if w < 1e-10:
            break
        Z = S.sv.cycle(rr)
        Z = Z - g.T(pj(S.B @ Z))
        DZ = l.Dx(Z)
        if mode == 'column':
            if Qs:
                Q, DQ = Qs[-1]
                a = (DQ * DZ).sum(0)
                Z, DZ = Z - Q * a, DZ - DQ * a
            s = nr(DZ, axis=0)
            Q, DQ = Z / s, DZ / s
            U = U + Q * (Q * rr).sum(0)
        else:
            for _ in range(2):
                for Q, DQ in (Qs if mode == 'all' else Qs[-1:]):
                    a = DQ.T @ DZ
                    Z, DZ = Z - Q @ a, DZ - DQ @ a
            s = nr(DZ, axis=0)
            q, r = np.linalg.qr(DZ / s)
            h['spread'] = float(np.linalg.cond(r))
            Q, DQ = np.linalg.solve(r.T, (Z / s).T).T, q
            h['old'] = max([float(nr(D.T @ DQ, 2)) for _, D in Qs[:-1]], default=0.0)
            U = U + Q @ (Q.T @ rr)
        Qs.append((Q, DQ))
        if mode != 'all':
            Qs = Qs[-1:] if mode == 'column' else Qs[-40:]
    rec[mode] = H
    print(name, mode, 'steps', next((k for k, h in enumerate(H) if h['whole'] < 1e-8), None), next((k for k, h in enumerate(H) if h['whole'] < 1e-10), None), 'least %.1e last %.1e' % (min(h['whole'] for h in H), H[-1]['whole']), flush=True)
    json.dump(rec, open(out + '/floor_%s.json' % name.replace(':', '_'), 'w'))
