# film.py: least eigenvalues of the scaled energy matrix and drag in films. Usage: film.py N OUT
import sys, json, numpy as np
from b3 import *
N, out = int(sys.argv[1]), sys.argv[2]
h = 4.0 / N; fo = open(out, 'w')
for tilt in (0.0, 3.0, 7.0):
    for off in (0.4, 0.05):          # the slab's top lies off * h below a lattice line
        for gap in (0.8, 0.6, 0.45, 0.3, 0.15):
            top = -0.5 - off * h
            slab = polygon([[-1.3, top - 0.5], [1.3, top - 0.5], [1.3, top], [-1.3, top]]); hs = 0.43
            a = np.radians(tilt); c, s_ = np.cos(a), np.sin(a)
            V = np.array([[-hs, -hs], [hs, -hs], [hs, hs], [-hs, hs]]) @ np.array([[c, s_], [-s_, c]])
            V = V + np.array([0.07, top + gap * h - V[:, 1].min()])
            for form in (None, 'bw', 'bn'):
                m = Model(N, [dict(f=polygon(V)), dict(f=slab)], form=form, H=0.5, ng=9, frc=((0.3, 0, 1.0), (0.2, -0.7, 0)))
                n = len(m.unk); d = np.diag(m.K); f = [k for k in range(n) if d[k] > 0]
                sc = 1 / np.sqrt(d[f]); ev = np.linalg.eigvalsh(m.K[np.ix_(f, f)] * np.outer(sc, sc))
                rec = dict(tilt=tilt, off=off, gap=gap, form=str(form), n=len(f), e0=float(ev[0]), nz=int((ev < 1e-12).sum()), nsmall=int((ev < 1e-6).sum()), emax=float(ev[-1]))
                try:
                    rec['D'] = m.solve()['E']
                except Exception as e:
                    rec['D'] = None
                fo.write(json.dumps(rec) + '\n'); fo.flush()
