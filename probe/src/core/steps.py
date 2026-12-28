"""an iterative solve of the same equations: conjugate steps with one sweep over cells there and back. A cell's patch holds every number that acts in the cell, of all fields and families; the numbers on outlines and of holders are solved together first and last. The same helper on near-repeats as the direct solve"""
import numpy as np, scipy.linalg as sl
from .opt import OPT
class Sweep:
    def __init__(s, sp, K, free, helper):
        s.K = K = K[np.ix_(free, free)]; d = np.diag(K); s.q = q = 1/np.sqrt(np.maximum(d, 1e-22*d.max())); s.A = A = K*q*q[:, None]+np.diag(helper); pos = {c: i for i, c in enumerate(free)}; cells = {}; far = []
        for key, c in sp.col.items():
            if len(key) == 5 and isinstance(key[3], int) and key[1] in ('z', 'u', 'v'):
                if c in pos:
                    for a in range(3):
                        for b in range(3): cells.setdefault((key[3]-a, key[4]-b), []).append(pos[c])
            else: far += [pos[c+i] for i in range(sp.wide[c]) if c+i in pos]
        s.P = [np.array(far)]+[np.array(v) for k, v in sorted(cells.items()) if len(v) >= 9]; s.C = [sl.cho_factor(A[np.ix_(p, p)]+OPT['ridge']*10*np.eye(len(p)), lower=True) for p in s.P if len(p)]; s.P = [p for p in s.P if len(p)]
    def sweep(s, r):
        z = np.zeros_like(r); r = r.copy()
        for p, c in [*zip(s.P, s.C), *list(zip(s.P, s.C))[::-1]]: d = sl.cho_solve(c, r[p]); z[p] += d; r -= s.A[:, p]@d
        return z
    def steps(s, b, most=200):
        """answer, and the work b . x after each step; the work still missing is the square of the error in energy"""
        r = s.q*b; x = np.zeros_like(r); z = s.sweep(r); p = z; e = e0 = r@z; W = [0.]
        while len(W) <= most and e > 1e-20*e0: v = s.A@p; a = e/(p@v); x += a*p; W.append(W[-1]+a*e); r = r-a*v; z = s.sweep(r); f = r@z; p = z+f/e*p; e = f
        return s.q*x, W
