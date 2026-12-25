"""Lattice functions and own-box functions of a cell (copied unchanged)."""
import itertools
import math
import numpy as np
from geom import G4

LOC = np.array(list(itertools.product(range(3), repeat=3)))          # node j -> (i0,i1,i2)
NB26 = [v for v in itertools.product((-1, 0, 1), repeat=3) if v != (0, 0, 0)]
FACEN = {(d, s): np.nonzero(LOC[:, d] == 2 * s)[0] for d in range(3) for s in (0, 1)}
EDGES = []                                                            # (dir e, cross a, side, cross b, side, nodes)
for _e in range(3):
    _a, _b = (_e + 1) % 3, (_e + 2) % 3
    for _sa in (0, 1):
        for _sb in (0, 1):
            EDGES.append((_e, _a, _sa, _b, _sb, np.nonzero((LOC[:, _a] == 2 * _sa) & (LOC[:, _b] == 2 * _sb))[0]))
HW = {1: (3 / 8, 3 / 4, -1 / 8), 3: (-1 / 8, 3 / 4, 3 / 8)}


def lag(t):
    return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1)


def dlag(t):
    return np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], -1)


def tens(f):
    a, b, c = f
    n = a.shape[0]
    return (a[:, :, None, None] * b[:, None, :, None] * c[:, None, None, :]).reshape(n, -1)


def kron3(M):
    return np.kron(np.kron(M[0], M[1]), M[2])


def lattice_eval(x0, h, X, grad=False):
    t = (X - x0) / h
    f = [lag(t[:, d]) for d in range(3)]
    v = tens(f)
    if not grad:
        return v
    g = [dlag(t[:, d]) / h for d in range(3)]
    return v, [tens([g[i] if i == d else f[i] for i in range(3)]) for d in range(3)]


def bern(t, deg):
    if deg == 2:
        return np.stack([(1 - t)**2, 2 * t * (1 - t), t * t], -1), np.stack([2 * t - 2, 2 - 4 * t, 2 * t], -1)
    if deg == 1:
        return np.stack([1 - t, t], -1), np.stack([-np.ones_like(t), np.ones_like(t)], -1)
    return np.ones(t.shape + (1,)), np.zeros(t.shape + (1,))


BPTS = {2: np.array([0, .5, 1]), 1: np.array([0., 1.]), 0: np.array([.5])}


def to_bern(P):
    """values at BPTS (rows) -> Bernstein coefficients."""
    if len(P) == 3:
        return np.stack([P[0], 2 * P[1] - 0.5 * (P[0] + P[2]), P[2]])
    return P


class CellFn:
    """The function set of one level-k cell: shared nodes and own functions in the box [a, a+l]."""

    def __init__(self, k, I, x0, h, shared, a, l):
        self.k, self.I, self.x0, self.h, self.a, self.l = k, I, x0, h, a, l
        self.sh, self.ow = np.nonzero(shared)[0], np.nonzero(~shared)[0]
        self.zero = np.array([[bool(shared[FACEN[d, s]].all()) for s in (0, 1)] for d in range(3)])
        self.deg = 2 - self.zero.sum(1)
        self.b = a + l
        nf = int(np.prod(self.deg + 1))
        free = np.ones(27, bool)
        for d in range(3):
            for s in (0, 1):
                if self.zero[d, s]:
                    free[FACEN[d, s]] = False
        self.grid = np.nonzero(free)[0]                               # nodes outside the zero faces: nf of them
        assert len(self.grid) == nf
        if nf == len(self.ow):
            self.N = None
        else:
            rows, done = [], np.zeros(27, bool)
            for e, a_, sa, b_, sb, nd in EDGES:
                if shared[nd].all():
                    done[nd] = True
                    if not (self.zero[a_, sa] or self.zero[b_, sb]):
                        va = self.f1(a_, np.array([x0[a_] + sa * h]))[0][0]
                        vb = self.f1(b_, np.array([x0[b_] + sb * h]))[0][0]
                        for m in range(self.deg[e] + 1):
                            ve = np.zeros(self.deg[e] + 1)
                            ve[m] = 1
                            F = [None] * 3
                            F[e], F[a_], F[b_] = ve, va, vb
                            rows.append(np.kron(np.kron(F[0], F[1]), F[2]))
            for j in np.nonzero(shared & free & ~done)[0]:
                x = x0 + LOC[j] * 0.5 * h
                rows.append(tens([self.f1(d, x[d:d + 1])[0] for d in range(3)])[0])
            R = np.array(rows)
            R /= np.linalg.norm(R, axis=1)[:, None]
            Vt = np.linalg.svd(R)[2]
            self.N = Vt[nf - len(self.ow):].T

    def f1(self, d, x):
        """1-D functions of direction d and their derivative at x."""
        t = (x - self.a[d]) / self.l[d]
        v, g = bern(t, self.deg[d])
        g = g / self.l[d]
        x0, h = self.x0[d], self.h
        if self.zero[d, 0]:
            s = 1 / (self.b[d] - x0)
            f = (x - x0) * s
            g = g * f[:, None] + v * s
            v = v * f[:, None]
        if self.zero[d, 1]:
            s = 1 / (x0 + h - self.a[d])
            f = (x0 + h - x) * s
            g = g * f[:, None] - v * s
            v = v * f[:, None]
        return v, g

    def own_eval(self, X, grad=False):
        F = [self.f1(d, X[:, d]) for d in range(3)]
        N = self.N
        ap = (lambda M: M) if N is None else (lambda M: M @ N)
        v = ap(tens([f[0] for f in F]))
        if not grad:
            return v
        return v, [ap(tens([F[i][1] if i == d else F[i][0] for i in range(3)])) for d in range(3)]

    def T_own(self):
        """values at the own nodes -> own coefficients (exact, factor by factor in the box)."""
        M = []
        for d in range(3):
            y = self.a[d] + self.l[d] * BPTS[int(self.deg[d])]
            t = (y - self.x0[d]) / self.h
            lo, hi = self.zero[d]
            c = np.ones_like(t)
            if lo:
                c = c * (self.b[d] - self.x0[d]) / self.h
            if hi:
                c = c * (self.x0[d] + self.h - self.a[d]) / self.h
            cols = []
            if not lo:
                cols.append((1 - 2 * t) if hi else (1 - t) * (1 - 2 * t))
            cols.append(4 * np.ones_like(t) if lo and hi else 4 * (1 - t) if lo else 4 * t if hi else 4 * t * (1 - t))
            if not hi:
                cols.append((2 * t - 1) if lo else t * (2 * t - 1))
            M.append(to_bern(np.stack(cols, 1) * c[:, None]))
        T = kron3(M)[:, np.isin(self.grid, self.ow)]
        return T if self.N is None else self.N.T @ T

    def into_child(self, c):
        """case (b): own functions of self written in the only child c's own functions; None if it does not apply."""
        if (c.zero & ~self.zero).any() or len(c.ow) == 0:
            return None
        M = []
        for d in range(3):
            y = c.a[d] + c.l[d] * BPTS[int(c.deg[d])]
            t = (y - self.a[d]) / self.l[d]
            v = bern(t, self.deg[d])[0]
            for s in (0, 1):
                if self.zero[d, s]:
                    if s == 0:
                        x0, den = self.x0[d], self.b[d] - self.x0[d]
                        f = (c.b[d] - x0) / den if c.zero[d, 0] else (y - x0) / den
                    else:
                        x1 = self.x0[d] + self.h
                        den = x1 - self.a[d]
                        f = (x1 - c.a[d]) / den if c.zero[d, 1] else (x1 - y) / den
                    v = v * np.reshape(f, (-1, 1))
            M.append(to_bern(v))
        T = kron3(M)
        if self.N is not None:
            T = T @ self.N
        return T if c.N is None else c.N.T @ T


