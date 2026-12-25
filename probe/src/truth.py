"""truth.py: the reference of the problem with the one flux row left out: double-double residuals, corrections from the second code's factor (corr.py, ref.py, unchanged)."""
import numpy as np, scipy.sparse as sp
import corr, ref
from dd import DD
LD = np.longdouble
nr = np.linalg.norm


class Same:
    def __call__(s, X):
        return X if isinstance(X, DD) else DD(X)


class Truth:
    def __init__(s, P, drop, rounds=25):
        k = np.ones(4 * P.N)
        k[drop] = 0
        B = (sp.diags(k) @ P.B).tocsr()
        B.eliminate_zeros()
        s.C = corr.Corr(P.D, B, corr.level(P.D, np.repeat(np.arange(P.N), np.diff(P.at)), P.n))
        G = P.G * k[:, None]
        Y = ref.System(P.D, B, P.F, G, P.D0, P.one)
        Y.pj = Same()
        U, p, h = Y.refine(s.C, rounds)
        s.h, s.l, s.U = U.h.astype(LD), U.l.astype(LD), U.f()
        s.info = dict(ru=h[-1]['ru'], rp=h[-1]['rp'], last_change=h[-1]['dE'], last_correction=h[-2].get('step'), rounds=len(h) - 1)
        s.n, s.m = P.n, 4 * P.N

    def err(s, x):
        k = x.shape[1] // 6
        return np.asarray(x, LD) - np.tile(s.h, k) - np.tile(s.l, k)

    def soft(s, v, k=2):
        """inverse iteration on the rows' kernel"""
        for _ in range(k):
            s.C.Z = []
            v = s.C(v, np.zeros((s.m, v.shape[1])))[0]
            v = v / np.abs(v).max(0)
        s.C.Z = []
        return v
