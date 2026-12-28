"""an iterative solve of the same equations: conjugate steps with one sweep over cells there and back. A cell's patch holds every number that acts in the cell, of all fields and families; The numbers on outlines and of holders, with every family on cells twice as wide, are solved together first and last. The same helper on near-repeats as the direct solve"""
import numpy as np, scipy.linalg as sl
from .opt import OPT
class Sweep:
    def __init__(s, sp, K, free, helper):
        s.K = K = K[np.ix_(free, free)]; d = np.diag(K); s.q = q = 1/np.sqrt(np.maximum(d, 1e-22*d.max())); s.A = A = K*q*q[:, None]+np.diag(helper); pos = {c: i for i, c in enumerate(free)}; cells = {}; far = []; wide = {}; bend = lambda i, a: (.75, .25)[(i+a) % 2]
        for key, c in sp.col.items():
            if len(key) == 6 and key[1] in ('z', 'u', 'v'):
                if c in pos:
                    for a in range(3):
                        for b in range(3): cells.setdefault((key[4]-a, key[5]-b), []).append(pos[c])
                    for a in range(2):                                         # families on cells twice as wide: 1/4, 3/4, 3/4, 1/4 of the narrow ones
                        for b in range(2): wide.setdefault((*key[:4], (key[4]+2*a)//2, (key[5]+2*b)//2), []).append((pos[c], bend(key[4], a)*bend(key[5], b)))
            else: far += [pos[c+i] for i in range(sp.wide[c]) if c+i in pos]
        E = np.zeros((len(free), len(far)+len(wide))); E[far, np.arange(len(far))] = 1
        for j, v in enumerate(wide.values()):
            for i, x in v: E[i, len(far)+j] = x/s.q[i]
        E = E/np.sqrt(np.einsum('ij,ij->j', E, A@E)); s.E = E; s.c0 = sl.cho_factor(E.T@A@E+OPT['patch']*np.eye(E.shape[1]), lower=True); far = []
        s.P = [np.array(v) for k, v in sorted(cells.items()) if len(v) >= 9]; s.C = [sl.cho_factor(A[np.ix_(p, p)]+OPT['patch']*np.eye(len(p)), lower=True) for p in s.P if len(p)]; s.P = [p for p in s.P if len(p)]
    def sweep(s, r):
        z = s.E@sl.cho_solve(s.c0, s.E.T@r); r = r-s.A@z
        for p, c in [*zip(s.P, s.C), *list(zip(s.P, s.C))[::-1]]: d = sl.cho_solve(c, r[p]); z[p] += d; r -= s.A[:, p]@d
        return z+s.E@sl.cho_solve(s.c0, s.E.T@r)
    def steps(s, b, ref, most=200, tol=1e-6):
        r = s.q*b; y = ref/s.q; top = y@(s.A@y); x = np.zeros_like(r); z = s.sweep(r); p = z; e = r@z; W = []
        while len(W) < most and e > 0 and (not W or W[-1] > tol): v = s.A@p; a = e/(p@v); x += a*p; d = x-y; W.append(d@(s.A@d)/top); r = r-a*v; z = s.sweep(r); f = r@z; p = z+f/e*p; e = f
        return W
