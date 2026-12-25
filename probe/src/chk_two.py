"""python chk_two.py close GAP/A R L OUT | far A OUT : two equal balls against the free-space series; two far balls against each one alone."""
import json, sys, time
import numpy as np
from geom import Rig, Body, Ellipsoid
from disc import Disc
from levels import leaf_level
from loop import Sys, direct
from refs import approach, f_exact


class Z:
    pass


def drag(r):
    dc = Disc(r)
    dc.assemble()
    s = Z()
    s.lv, s.dc = [leaf_level(dc)], dc
    S = Sys(s)
    U, p, i = direct(S, dc.F, dc.G, lambda *a: None)
    DU, x = S.l.Dx(U), dc.F.T @ U
    E = dc.D0 - x - x.T + DU.T @ DU
    R = dc.D0 - x - dc.G.T @ p
    return E, dict(unknowns=dc.n, residual=i['residual'], closure=dc.closure, reaction=float(np.linalg.norm(R - E) / np.linalg.norm(E)), asym=float(np.linalg.norm(E - E.T) / np.linalg.norm(E)), least=float(np.linalg.eigvalsh(E + E.T)[0] / 2))


off = np.array([0.31, 0.17, 0.43])
d = np.array([0.36, 0.48, 0.8])
a = sys.argv
if a[1] == 'close':
    A, xi, R, L = 1.5, float(a[2]), float(a[3]), int(a[4])
    h = {14.0: 2.0, 28.0: 4.0}.get(R, 1.0)
    b = [Body([Ellipsoid(off + s * (1 + xi / 2) * A * d, A)], length=A) for s in (-1, 1)]
    E, i = drag(Rig(b, Ellipsoid(off, R), off, h, L, 3.0, half=8.0 * h))
    v = np.concatenate([d, 0 * d, -d, 0 * d])
    f = v @ E @ v / 2 / (6 * np.pi * A)
    rec = dict(xi=xi, R=R, L=L, h=h, finest=h / 2**L, drag=f, free=approach(xi), error=f / approach(xi) - 1, **i)
else:
    A, x = float(a[2]), 3.4
    c = [off + s * x * d for s in (-1, 1)]
    b = [Body([Ellipsoid(q, A)], length=A) for q in c]
    cav = Ellipsoid(off, 7.0)
    E, i = drag(Rig(b, cav, off, 1.0, 0, 3.0))
    one = [drag(Rig([q], cav, off, 1.0, 0, 3.0))[0] for q in b]
    rec = dict(A=A, change=[float(np.linalg.norm(E[6 * j:6 * j + 6, 6 * j:6 * j + 6] - one[j]) / np.linalg.norm(one[j])) for j in (0, 1)], coupling=float(np.linalg.norm(E[:6, 6:]) / np.linalg.norm(E[:6, :6])),
               axial=[float(d @ o[:3, :3] @ d / f_exact(x, A, 7.0) - 1) for o in one], **i)
json.dump(rec, open(a[-1], 'w'), indent=1, default=float)
print(rec)
