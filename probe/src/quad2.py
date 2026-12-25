"""quad2.py CFG POSE L NG MAP NQ OUT: the drag when only the quadrature changes. Second code, solver files unchanged.
NG points a direction in the volume rule of CUT cells (uncut cells keep the code's 4-point rule), MAP 1 = the face rule's end map t*t*(3-2t) on them;
NQ points in the face rule (through geom_n, a copy of geom whose face rule takes any number of points; the two differing lines are the point count)."""
import json, sys, time
import numpy as np

a = sys.argv
cfg, p, L, ng, mp, nq, out = a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]), int(a[6]), a[7]
if nq != 8:
    import geom_n
    sys.modules['geom'] = geom_n
import geom
from geom import gauss01, f_exact
from disc import Disc
from levels import Solver
from loop import Sys
import rigs2
from fine2 import run_loop

if nq != 8:
    geom.G8, geom.W8 = gauss01(nq)
g, w = gauss01(ng)
PT = (g * g * (3 - 2 * g), w * 6 * g * (1 - g)) if mp else (g, w)
t0 = time.time()
rig = rigs2.make(cfg, p, L)
Base = type(rig)


class QRig(Base):
    def vol_quad(self, x0, h):
        q = Base.vol_quad(self, x0, h)
        if q is None or not q[2] or (ng == 4 and not mp):
            return q
        keep = geom.G4, geom.W4
        geom.G4, geom.W4 = PT
        try:
            return Base.vol_quad(self, x0, h)
        finally:
            geom.G4, geom.W4 = keep


rig.__class__ = QRig
dc = Disc(rig)
dc.assemble()
sv = Solver(dc, lambda *q: None)
S = Sys(sv)
l, F, G, D0 = S.l, dc.F, dc.G, dc.D0
last = {}


def hook(k, U, DU, rr, p_, w_, sc, rows, Z, DZ):
    E = D0 - F.T @ U - U.T @ F + DU.T @ DU
    last['D'] = 0.5 * (E + E.T)
    return dict(whole=w_, rows=rows)


H, end = run_loop(S, F, G, 45, 1e-11, 0, hook)
D = last['D']
d = rig.d
vol = sum(x.vol for x in dc.leaves)
rec = dict(cfg=cfg, pose=p, L=L, ng=ng, map=mp, nq=nq, unknowns=int(l.n), pieces=len(dc.leaves), steps8=next((k for k, x in enumerate(H) if x['whole'] < 1e-8), None), end=end, last_whole=H[-1]['whole'],
           rows_worst=max(x['rows'] for x in H), D=D.tolist(), drag_axis=float(d @ D[:3, :3] @ d), exact=f_exact(rig.ecc), volume_error=vol / (4 / 3 * np.pi * (343 - 27)) - 1, seconds=time.time() - t0)
json.dump(rec, open(out, 'w'))
print(cfg, p, L, ng, mp, nq, 'steps', rec['steps8'], 'drag', repr(rec['drag_axis']), 'exact', rec['exact'], 'vol', rec['volume_error'], round(rec['seconds']), flush=True)
