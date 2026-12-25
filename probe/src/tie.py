"""python tie.py: the union layer given the single nested cube must repeat the first layer's resistance (two balls, gap 0.3, three levels)."""
import json, os
import numpy as np
from parts import Ellipsoid, Body
from geom import Rig
from disc import Disc
from union import URig, UDisc
from levels import Solver
from loop import Sys, block_cg, count

off, d = np.array([.31, .17, .43]), np.array([.36, .48, .8])
b = [Body([Ellipsoid(off + s * 1.75 * d, 1.6)], length=1.6) for s in (-1, 1)]
cav = Ellipsoid(off, 6.0)
old = Rig(b, cav, off, 1.0, 2, 2.0)
S = []
for k in range(old.L):
    r = range(old.n[k])
    S.append(np.array([(a, c, e) for a in range(old.o[k][0], old.o[k][0] + old.n[k]) for c in range(old.o[k][1], old.o[k][1] + old.n[k]) for e in range(old.o[k][2], old.o[k][2] + old.n[k]) if old.refined(k, (a, c, e))]))
out = []
for dc in (Disc(old), UDisc(URig(b, cav, S))):
    dc.assemble()
    s = Sys(Solver(dc, log=lambda *x: None))
    U, p, H = block_cg(s, dc.F, dc.G, limit=60, keep=False)
    x, DU = dc.F.T @ U, s.l.Dx(U)
    R = dc.D0 - x - x.T + DU.T @ DU
    out.append(dict(n=dc.n, leaves=len(dc.leaves), closure=dc.closure, passes=count(H, 'whole', 1e-8), R=R))
    print({k: v for k, v in out[-1].items() if k != 'R'}, np.diag(R)[:3], flush=True)
e = np.linalg.norm(out[0]['R'] - out[1]['R']) / np.linalg.norm(out[0]['R'])
print('difference %.2e' % e)
os.makedirs('out', exist_ok=True)
json.dump(dict(difference=e, runs=[{k: v for k, v in o.items() if k != 'R'} for o in out]), open('out/tie.json', 'w'))
