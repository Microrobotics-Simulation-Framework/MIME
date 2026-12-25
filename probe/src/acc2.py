# acc2.py: steady drag of a square beside the box's bottom wall (a film against a lattice-aligned wall), forms none and bw.
# Usage: acc2.py N OUT CASES...   case = gap:tilt:ux:uy   (lengths in box units; the weight's width is 0.25 at every lattice)
import sys, json, numpy as np
from b3 import *
N, out = int(sys.argv[1]), sys.argv[2]
fo = open(out, 'w')
for cs in sys.argv[3:]:
    gap, tilt, ux, uy = [float(v) for v in cs.split(':')]
    a = np.radians(tilt); c, s_ = np.cos(a), np.sin(a); hs = 0.45
    V = np.array([[-hs, -hs], [hs, -hs], [hs, hs], [-hs, hs]]) @ np.array([[c, s_], [-s_, c]])
    V = V + np.array([0.07, -2 + gap - V[:, 1].min()])
    for form in (None, 'bw'):
        m = Model(N, [dict(f=polygon(V))], form=form, mv=0, H=0.25)
        try:
            o = m.solve(U=(ux, uy)); D = o['diss']
        except Exception as e:
            D = None
        fo.write(json.dumps(dict(case=cs, N=N, form=str(form), D=D, meansum=m.meansum, rowmis=m.rowmis)) + '\n'); fo.flush()
