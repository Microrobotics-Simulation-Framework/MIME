"""python weak.py CASE S: share of the solution's energy carried by the weakest Schur modes: the matrix error left if such a mode is not met"""
import sys
import numpy as np
import m2
from cases import case
name = sys.argv[1]
for s in [float(x) for x in sys.argv[2].split(',')]:
    N, rects = case(name, s)
    md = m2.Model(N, rects)
    Ud, pd, res = m2.direct(md)
    Ds, _ = m2.reads(md, Ud, pd)
    sc = 1 / np.sqrt(np.diag(md.K))
    w, V = np.linalg.eigh(md.K * sc[:, None] * sc)
    X = (md.B * sc) @ (V / np.sqrt(w))
    Uu, sv, _ = np.linalg.svd(X, full_matrices=False)
    k = np.argsort(sv)[1:4]                      # weakest three after the constant
    out = []
    for i in k:
        c = Uu[:, i] @ pd                        # multiplier's component, three motions
        out.append((sv[i]**2, np.linalg.norm(sv[i]**2 * np.outer(c, c)) / np.linalg.norm(Ds)))
    print(name, s, 'reference residual %.0e' % res, ' '.join('mu %.1e share %.1e' % o for o in out), flush=True)
