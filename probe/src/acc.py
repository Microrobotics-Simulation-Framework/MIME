# acc.py: steady drag of a body beside a fixed wall body (a film) or alone, forms none and bw, at one lattice.
# Usage: acc.py N OUT CASES...   case = name:gap:angle:ux:uy:shift   (gap in units of 0.5; angle of the mover in degrees)
import sys, json, numpy as np
from b3 import *
N, out = int(sys.argv[1]), sys.argv[2]
fo = open(out, 'w')
for cs in sys.argv[3:]:
    name, gap, ang, ux, uy, sh = cs.split(':'); gap, ang, ux, uy, sh = float(gap) * 0.5, float(ang), float(ux), float(uy), float(sh)
    # fixed slab: a rectangle below y = -0.6 + sh; mover: a square of half side 0.45 whose lowest point is gap above it
    top = -0.6 + sh
    slab = polygon([[-1.3, top - 0.5], [1.3, top - 0.5], [1.3, top], [-1.3, top]])
    a = np.radians(ang); c, s_ = np.cos(a), np.sin(a); hs = 0.45
    V = np.array([[-hs, -hs], [hs, -hs], [hs, hs], [-hs, hs]]) @ np.array([[c, s_], [-s_, c]])
    V = V + np.array([0.07 + sh, top + gap - V[:, 1].min()])
    bodies = [dict(f=polygon(V))] + ([dict(f=slab)] if name[0] == 'f' else [])
    for form in (None, 'bw'):
        # static: both bodies at rest, a body force (ux, uy) drives the flow; E = F.u, the compliance (it can only rise with a richer space)
        m = Model(N, bodies, form=form, H=0.5, ng=9, frc=((ux, 0, 1.0), (uy, -0.7, 0)))
        o = m.solve()
        fo.write(json.dumps(dict(case=cs, N=N, form=str(form), D=o['E'], n=o['n'], m=o['m'], rowmis=m.rowmis)) + '\n'); fo.flush()
