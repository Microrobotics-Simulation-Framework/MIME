"""read2b.py: corners of a box's straight grid for s_max .25 and .125; two discs at rest with and without the slope term, tables on; the weak law's effect at 1e-5 and 1e-4"""
import numpy as np, sys
from tri import lay
from shapes import Star
from taylor import T
import weakmany as wm, multi as m, go
P = np.array([[-1, -.8], [1, -.8], [1, .8], [-1, .8]]); z = Star.__new__(Star); z.P = P; z.true = False; z.c = np.zeros(2)
def D(X): q = np.abs(X) - [1, .8]; return np.hypot(*np.maximum(q, 0).T)
for sm in (.25, .125):
    V, E = lay(P, D, 0, .004, sm, .6, 1.); inn = 0; e = np.unique(np.sort(np.concatenate([E[:, [0, 1]], E[:, [1, 2]], E[:, [2, 0]]]), 1), axis=0); print('box, L 1, s_c .004, g .6, s_max %.3f: corners %d, amounts %d' % (sm, len(V), 3 * len(V) + len(e)), flush=True)
def three(H, g, eps, sl):
    m.SLOPE = sl; B = [m.Disc(.8, 1., 2 * H, H, h0=.015, g=.6), m.Disc(.8, 1., 2 * H, H, h0=.015, g=.6)]; s = (wm.weak(m.Many, eps) if eps else m.Many)((8, 6), H, B, rho=1., rb=0., gs=8, gt=8, gr=8); C = np.array([[3.15, 3.05, 0], [3.15 + 1.6 + g, 3.05, 0]]); J = m.held(s, C, 0.); return s.nun, np.array([J[0, 0], J[1, 1], J[2, 2], J[5, 5]])
for g in (.1, .01, .001):
    b = None
    for eps, sl in ((1e-7, 1), (1e-5, 1), (1e-4, 1), (1e-5, 0)):
        n, F = three(.25, g, eps, sl); b = F if b is None else b; print('two discs, gap', g, 'eps', eps, 'slope term', sl, 'n', n, 'forces (approach, slide, turn, turn)', np.round(F, 4).tolist(), 'against eps 1e-7: % ', np.round(100 * (F / b - 1), 4).tolist(), flush=True)
