"""Lean potential form in 3-D: flow = curl A, one rigid body in a room, implicit steps with inertia, direct solve.

A = H_b L (rigid potential) + chi a + phi grad H_b + sum_j H_w psi(d_w; L_j) c_j                        on the room's lattice
  + sum_k n_k [chi s_b g_k + sum_j H_b psi(d_b; L_j) c_jk],  n = (1, slope of d_b in the body's axes)       on the lattice the body carries.
d_b: smooth distance, dist.py. a, g, c: matched edge splines (degree 1 along, 2 across); phi: cubic node splines.
"""
import collections
import itertools
import time

import numpy as np
import scipy.sparse as sp

import copy

import dist
import fast
import quad
import travel

EPS = np.zeros((3, 3, 3))
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    EPS[_i, _j, _k] = 1.0
    EPS[_i, _k, _j] = -1.0
CROSS = [(i, j, k, EPS[i, j, k]) for i in range(3) for j in range(3) for k in range(3) if EPS[i, j, k]]


# ---------------------------------------------------------------- solids
class Box:
    def __init__(self, c, half, R=None):
        self.c = np.array(c, float)
        self.half = np.array(half, float)
        self.R = np.eye(3) if R is None else np.array(R, float)
        self.vol = 8 * np.prod(self.half)
        self.mesh = dist.box(self.half)
        self.area = 8 * (self.half[0] * self.half[1] + self.half[1] * self.half[2] + self.half[2] * self.half[0])

    def smooth(self, X):
        return dist.surface((X - self.c) @ self.R, *self.mesh)

    def at(self, c, R):
        return Box(c, self.half, R)

    def planes(self):
        out = []
        for i in range(3):
            n = self.R[:, i]
            m = n @ self.c
            out += [(n, m + self.half[i]), (-n, -m + self.half[i])]
        return out

    def reach(self):
        return np.abs(self.R) @ self.half

    def offset(self, X):
        """way from the nearest point of the solid, own axes; which parts move with the point."""
        q = (X - self.c) @ self.R
        return q - np.clip(q, -self.half, self.half), (np.abs(q) > self.half).astype(float)

    def inside(self, X, tol=0.0):
        return np.all(np.abs((X - self.c) @ self.R) <= self.half + tol, axis=-1)

    def dist(self, X):
        q = (X - self.c) @ self.R
        v = q - np.clip(q, -self.half, self.half)
        d = np.maximum(np.sqrt((v * v).sum(-1)), 1e-300)
        n = v / d[:, None]
        free = (np.abs(q) > self.half).astype(float)
        Hq = -n[:, :, None] * n[:, None, :]
        for i in range(3):
            Hq[:, i, i] += free[:, i]
        Hq /= d[:, None, None]
        return d, n @ self.R.T, np.einsum("ia,nab,jb->nij", self.R, Hq, self.R, optimize=True)

    def zspan(self, x, y):
        lo = np.full(y.shape, -np.inf)
        hi = np.full(y.shape, np.inf)
        for n, b in self.planes():
            r = b - n[0] * x - n[1] * y
            if n[2] > 1e-14:
                hi = np.minimum(hi, r / n[2])
            elif n[2] < -1e-14:
                lo = np.maximum(lo, r / n[2])
            else:
                hi = np.where(r < 0, -np.inf, hi)
        return lo, np.maximum(hi, lo)

    def inertia(self):
        """volume integral of r r^T about the centre."""
        s = self.vol * self.half ** 2 / 3
        return self.R @ np.diag(s) @ self.R.T


class Ring(Box):
    """level square ring, axis its own z: the box `half` with a square hole of half width `hole` through it."""

    def __init__(self, c, half, hole, R=None):
        super().__init__(c, half, R)
        self.hole = g = float(hole)
        a, b, t = self.half
        self.vol = 8 * t * (a * b - g * g)
        self.area = 2 * (4 * a * b - 4 * g * g) + 8 * t * (a + b + 2 * g)
        V, F = [], []
        for z in (-t, t):                               # 16 places of a 4 x 4 net on each flat side
            V += [(x, y, z) for x in (-a, -g, g, a) for y in (-b, -g, g, b)]

        def quad4(p, q, r, s, out):                     # corners in a ring order; turned so that the normal points along out
            P = [np.array(V[i], float) for i in (p, q, r, s)]
            if np.cross(P[1] - P[0], P[2] - P[0]) @ np.array(out, float) < 0:
                p, q, r, s = s, r, q, p
            F.extend([(p, q, r), (p, r, s)])
        for i in range(3):
            for j in range(3):
                k = 4 * i + j
                if (i, j) != (1, 1):
                    quad4(k, k + 1, k + 5, k + 4, (0, 0, -1))
                    quad4(k + 16, k + 17, k + 21, k + 20, (0, 0, 1))
            for e, o in ((0, -1), (3, 1)):
                quad4(4 * i + e, 4 * i + 4 + e, 4 * i + 20 + e, 4 * i + 16 + e, (0, o, 0))
                quad4(4 * e + i, 4 * e + i + 1, 4 * e + i + 17, 4 * e + i + 16, (o, 0, 0))
        quad4(5, 9, 25, 21, (0, 1, 0)), quad4(6, 10, 26, 22, (0, -1, 0)), quad4(5, 6, 22, 21, (1, 0, 0)), quad4(9, 10, 26, 25, (-1, 0, 0))
        self.mesh = np.array(V, float), np.array(F)

    def at(self, c, R):
        return Ring(c, self.half, self.hole, R)

    def inside(self, X, tol=0.0):
        q = np.abs((X - self.c) @ self.R)
        return np.all(q <= self.half + tol, axis=-1) & ~np.all(q[..., :2] < self.hole - tol, axis=-1)

    def inertia(self):
        a, t, g = self.half[0], self.half[2], self.hole
        s = 8 * t / 3 * (a * a * np.array([a * a, a * a, t * t]) - g * g * np.array([g * g, g * g, t * t]))
        return self.R @ np.diag(s) @ self.R.T

    def swirl(self, X, H, grad=True):
        """flow of one unit of net flow number through the hole: curl of H (slope of the angle round the axis, made smooth inside the hole). H: share, slope, second slope."""
        r = (X - self.c) @ self.R
        x, y, g = r[:, 0], r[:, 1], self.hole
        q = x * x + y * y
        s = np.minimum(q / g ** 2, 1.0)
        i = q < g * g
        z = np.maximum(q, g * g)
        w, w1, w2 = np.where(i, (3 - 3 * s + s * s) / g ** 2, 1 / z), np.where(i, (2 * s - 3) / g ** 4, -1 / z ** 2), np.where(i, 2 / g ** 6, 2 / z ** 3)
        o = 0 * x
        G = np.stack([-w * y, w * x, o], 1)
        c = 2 * w + 2 * q * w1                          # curl of G, along the axis
        h1 = H[1] @ self.R
        u = np.cross(h1, G)
        u[:, 2] += H[0] * c
        if not grad:
            return u @ self.R.T, None
        D = np.zeros((len(X), 3, 3))                    # D[k, l] = slope l of G_k
        D[:, 0, 0], D[:, 0, 1] = -2 * w1 * x * y, -w - 2 * w1 * y * y
        D[:, 1, 0], D[:, 1, 1] = w + 2 * w1 * x * x, 2 * w1 * x * y
        h2 = np.matmul(self.R.T, np.matmul(H[2], self.R))
        U = np.zeros((len(X), 3, 3))
        for a, b, k, e in CROSS:
            for l in range(3):
                U[:, a, l] += e * (h2[:, b, l] * G[:, k] + h1[:, b] * D[:, k, l])
        d = 4 * w1 + 2 * q * w2
        U[:, 2, :] += h1 * c[:, None]
        U[:, 2, 0] += H[0] * d * 2 * x
        U[:, 2, 1] += H[0] * d * 2 * y
        return u @ self.R.T, np.matmul(self.R, np.matmul(U, self.R.T))


class Ball:
    def __init__(self, c, a, outer=False):
        self.c = np.array(c, float)
        self.a = float(a)
        self.outer = outer
        self.R = np.eye(3)
        self.vol = 4 * np.pi * a ** 3 / 3
        self.area = 4 * np.pi * a ** 2

    def smooth(self, X):
        return dist.sphere((X - self.c) @ self.R, self.a)

    def at(self, c, R):
        b = Ball(c, self.a, self.outer)
        b.R = np.array(R, float)
        return b

    def planes(self):
        return []

    def reach(self):
        return np.full(3, self.a)

    def offset(self, X):
        r = (X - self.c) @ self.R
        return r, np.ones_like(r)

    def inside(self, X, tol=0.0):
        return ((X - self.c) ** 2).sum(-1) <= (self.a + tol) ** 2

    def dist(self, X):
        r = X - self.c
        q = np.maximum(np.sqrt((r * r).sum(-1)), 1e-300)
        n = r / q[:, None]
        H = (np.eye(3) - n[:, :, None] * n[:, None, :]) / q[:, None, None]
        return (self.a - q, -n, -H) if self.outer else (q - self.a, n, H)

    def zspan(self, x, y):
        s = self.a ** 2 - (x - self.c[0]) ** 2 - (y - self.c[1]) ** 2
        s = np.sqrt(np.maximum(s, 0))
        return self.c[2] - s, self.c[2] + s

    def inertia(self):
        return np.eye(3) * self.vol * self.a ** 2 / 5


HOLE = True         # False: control, a ring without the number of its hole


class Room:
    """Level box room."""
    round = False

    def __init__(self, lo, hi):
        self.lo = np.array(lo, float)
        self.hi = np.array(hi, float)

    def walls(self, X):
        for i in range(3):
            for s, w in ((1.0, self.lo[i]), (-1.0, self.hi[i])):
                n = np.zeros(3)
                n[i] = s
                yield s * (X[:, i] - w), n, None


class RoundRoom:
    round = True

    def __init__(self, c, R):
        self.ball = Ball(c, R, outer=True)
        self.lo = self.ball.c - R
        self.hi = self.ball.c + R

    def walls(self, X):
        yield self.ball.dist(X)


# ---------------------------------------------------------------- shares
def times(P, Q):
    x = P[1][:, :, None] * Q[1][:, None, :]
    return (P[0] * Q[0], P[1] * Q[0][:, None] + P[0][:, None] * Q[1],
            P[2] * Q[0][:, None, None] + x + x.transpose(0, 2, 1) + P[0][:, None, None] * Q[2])


def weight(d, D, p):
    """w = (1 - d/D)^p / d and two slopes, zero beyond D."""
    on = d < D
    d = np.where(on, d, 0.5 * D)
    t = 1 - d / D
    f = t ** p
    f1 = -p * t ** (p - 1) / D
    f2 = p * (p - 1) * t ** (p - 2) / D ** 2
    return on * f / d, on * (f1 / d - f / d ** 2), on * (f2 / d - 2 * f1 / d ** 2 + 2 * f / d ** 3)


def solidweight(parts, D, p, npt):
    W = np.zeros(npt)
    W1 = np.zeros((npt, 3))
    W2 = np.zeros((npt, 3, 3))
    for d, n, H in parts:
        if not (d < D).any():
            continue
        w, a, b = weight(d, D, p)
        W += w
        if H is None:
            i = int(np.argmax(np.abs(n)))
            W1[:, i] += a * n[i]
            W2[:, i, i] += b
        else:
            W1 += a[:, None] * n
            W2 += b[:, None, None] * n[:, :, None] * n[:, None, :] + a[:, None, None] * H
    return W, W1, W2


def chain(s, s1, s2, f, f1, f2):
    return f, f1[:, None] * s1, f2[:, None, None] * s1[:, :, None] * s1[:, None, :] + f1[:, None, None] * s2


# ---------------------------------------------------------------- splines
def bspl(p, t, h):
    """values, first and second slopes; shape (p + 1, n)."""
    o = np.ones_like(t)
    if p == 1:
        return np.array([1 - t, t]), np.array([-o, o]) / h, np.zeros((2, len(t)))
    if p == 2:
        return (np.array([(1 - t) ** 2 / 2, 0.5 + t - t * t, t * t / 2]), np.array([t - 1, 1 - 2 * t, t]) / h,
                np.array([o, -2 * o, o]) / h ** 2)
    return (np.array([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3]) / 6,
            np.array([-(1 - t) ** 2 / 2, 1.5 * t * t - 2 * t, -1.5 * t * t + t + 0.5, t * t / 2]) / h,
            np.array([1 - t, 3 * t - 2, 1 - 3 * t, t]) / h ** 2)


def tensor(deg, T, h, second=True):
    """tensor splines at points (n, 3): N (n, m), N1 (n, 3, m), N2 (n, 3, 3, m)."""
    B = [bspl(deg[i], T[:, i], h) for i in range(3)]
    n = len(T)

    def pr(a, b, c):
        return np.einsum("in,jn,kn->nijk", B[0][a], B[1][b], B[2][c], optimize=True).reshape(n, -1)
    N = pr(0, 0, 0)
    N1 = np.stack([pr(1, 0, 0), pr(0, 1, 0), pr(0, 0, 1)], 1)
    if not second:
        return N, N1, None
    N2 = np.empty((n, 3, 3, N.shape[1]))
    N2[:, 0, 0] = pr(2, 0, 0)
    N2[:, 1, 1] = pr(0, 2, 0)
    N2[:, 2, 2] = pr(0, 0, 2)
    N2[:, 0, 1] = N2[:, 1, 0] = pr(1, 1, 0)
    N2[:, 0, 2] = N2[:, 2, 0] = pr(1, 0, 1)
    N2[:, 1, 2] = N2[:, 2, 1] = pr(0, 1, 1)
    return N, N1, N2


# ---------------------------------------------------------------- the space
class Space:
    """Functions of one pose. fields: 'a' (chi), 'w' (own shape of the room), 'b' (own shape of the body), 'p' (film scalar)."""

    def __init__(self, room, body, h, off=(0.0, 0.0, 0.0), reach=2.0, power=2, fields="ap", layers=(), split=True, gs=True, near=False, nk=4):
        self.split, self.gs, self.near, self.nk = split, gs, near, nk    # near: nearest-point distance instead (comparison)
        self.room, self.body, self.h = room, body, float(h)
        self.o = room.lo - np.array(off) * h - 1e-12
        self.nc = np.ceil((room.hi - self.o) / h - 1e-9).astype(int)
        self.D, self.p, self.layers = reach * h, power, tuple(layers)
        self.fields = fields = list(fields) + [f for j in range(len(layers)) for f in ["w%d" % j] + (["b%d_%d" % (j, q) for q in range(self.nk)] if split else ["b%d" % j])]
        if split and gs:
            self.fields = fields = fields + ["g_%d" % q for q in range(self.nk)]
        g = self.nc + 3
        self.g = g
        self.m = int(np.prod(g))
        self.far = self.D * 3 ** .5     # true way beyond which d_b > D
        self.half = np.ceil((np.asarray(getattr(body, "half", getattr(body, "a", 0.0))) * np.ones(3) + self.far) / h + 1e-9).astype(int)
        self.gb = 2 * self.half + 3                    # the carried lattice: body axes, a knot at the centre
        self.start = {}
        n = 0
        for f in fields:
            self.start[f] = n
            n += self.m if f == "p" else 3 * (int(np.prod(self.gb)) if self.carried(f) else self.m)
        if HOLE and getattr(body, "hole", 0):          # one number for the net flow through the hole
            self.start["h"] = n
            n += 1
        self.nf = n
        self.n = n + 6
        self.deg = [tuple(1 if i == k else 2 for i in range(3)) for k in range(3)]

    def carried(self, f):
        return self.split and (f[0] == "g" or f[0] == "b" and len(f) > 1)

    def own(self, X):
        """place in the carried lattice: cell numbers and the way inside the cell."""
        y = (X - self.body.c) @ self.body.R / self.h
        k = np.clip(np.floor(y).astype(int), -self.half, self.half - 1)
        return k + self.half, y - k

    def groups(self, X):
        """points that see the same functions: one cell of the carried lattice."""
        if not self.split or not len(X):
            return [np.arange(len(X))]
        k = self.own(X)[0]
        key = (k[:, 0] * 1000 + k[:, 1]) * 1000 + k[:, 2]
        far = self.body.dist(X)[0] >= self.far
        key[far] = -1
        o = np.argsort(key, kind="stable")
        return np.split(o, np.nonzero(np.diff(key[o]))[0] + 1)

    def cuts(self):
        """planes of the carried lattice within the reach (n, value)."""
        if not self.split:
            return []
        b = self.body
        return [[*b.R[:, i], b.R[:, i] @ b.c + k * self.h] for i in range(3) for k in range(1 - self.half[i], self.half[i])]

    def cells(self):
        return itertools.product(*[range(n) for n in self.nc])

    def box(self, c):
        lo = self.o + np.array(c) * self.h
        return np.maximum(lo, self.room.lo), np.minimum(lo + self.h, self.room.hi)

    def ids(self, c, deg, own=False):
        r = [np.arange(c[i], c[i] + deg[i] + 1) for i in range(3)]
        g = self.gb if own else self.g
        return (((r[0][:, None, None] * g[1]) + r[1][None, :, None]) * g[2] + r[2][None, None, :]).ravel()

    def shares(self, X):
        n = len(X)
        Ww = solidweight(self.room.walls(X), self.D, self.p, n)
        if self.near:
            d, m, H = self.body.dist(X)
            G3 = nearthird(self.body, X)
        else:
            d, m, H, G3 = dist.slopes(self.body.smooth(X))
            R = self.body.R
            m, H = m @ R.T, np.matmul(R, np.matmul(H, R.T))
            G3 = np.einsum("ia,nkab,jb->nkij", R, G3, R, optimize=True)          # first place: body axes
        self.nn = (m @ self.body.R, np.einsum("ik,nij->nkj", self.body.R, H), G3)
        Wb = solidweight([(d, m, H)], self.D, self.p, n)
        self.W = (Ww, Wb)
        T = 1 / self.D + Ww[0] + Wb[0]
        T1, T2 = Ww[1] + Wb[1], Ww[2] + Wb[2]
        S = []
        for W in (Ww, Wb):
            s = W[0] / T
            s1 = (W[1] - s[:, None] * T1) / T[:, None]
            a = s1[:, :, None] * T1[:, None, :]
            s2 = (W[2] - a - a.transpose(0, 2, 1) - s[:, None, None] * T2) / T[:, None, None]
            S.append((s, s1, s2))
        return S

    def factors(self, X):
        S = self.shares(X)
        H = [chain(*s, s[0] ** 2 * (3 - 2 * s[0]), 6 * s[0] * (1 - s[0]), 6 - 12 * s[0]) for s in S]
        F = {}
        cut = None
        if self.split and np.any(S[1][0]):
            m, m1, m2 = self.nn
            cut = [(np.ones(len(X)), np.zeros((len(X), 3)), np.zeros((len(X), 3, 3)))] + [(m[:, k], m1[:, k], m2[:, k]) for k in range(3)]
        for f, s, Q, W in zip("wb", S, H, self.W):
            if self.layers and np.any(s[0]):
                d = 1 / (W[0] + 2 / self.D)
                d1 = -d[:, None] ** 2 * W[1]
                d2 = -d[:, None, None] ** 2 * W[2] + 2 * d[:, None, None] ** 3 * W[1][:, :, None] * W[1][:, None, :]
                for j, L in enumerate(self.layers):
                    e = -np.expm1(-d / L)
                    P = chain(None, d1, d2, d - L * e, e, (1 - e) / L)
                    x = Q[1][:, :, None] * P[1][:, None, :]
                    F[f + str(j)] = (Q[0] * P[0], Q[1] * P[0][:, None] + Q[0][:, None] * P[1],
                                     Q[2] * P[0][:, None, None] + x + x.transpose(0, 2, 1) + Q[0][:, None, None] * P[2])
                    if f == "b" and cut is not None:
                        q = F.pop(f + str(j))
                        for g in range(self.nk):
                            F["b%d_%d" % (j, g)] = times(q, cut[g])
        F["a"] = (1 - H[0][0] - H[1][0], -H[0][1] - H[1][1], -H[0][2] - H[1][2])
        if self.gs and cut is not None:
            q = times(F["a"], H[1] if self.gs == 2 else S[1])          # 2: the lifted share, one slope smoother where the reach ends
            for g in range(self.nk):
                F["g_%d" % g] = times(q, cut[g])
        for f, s in zip("wb", S):
            q = s[0]
            F[f] = chain(*s, q ** 2 * (1 - q) ** 2, 2 * q - 6 * q ** 2 + 4 * q ** 3, 2 - 12 * q + 12 * q ** 2)
        return F, H[1]

    def rigid(self, X, H, grad=True):
        """flow of the six unit motions through H_b L: U (3, n, 6), G (3, 3, n, 6)."""
        n = len(X)
        r = X - self.body.c
        U = np.zeros((3, n, 6))
        G = np.zeros((3, 3, n, 6)) if grad else None
        E = np.eye(3)
        for q in range(6):
            if q < 3:
                L = 0.5 * np.cross(E[q], r)
                L1 = np.repeat(0.5 * np.cross(E[q], E).T[None], n, 0)     # [n, k, l] = slope l of L_k
                V = np.repeat(E[q][None], n, 0)
            else:
                L = -0.5 * (r * r).sum(1)[:, None] * E[q - 3]
                L1 = -E[q - 3][None, :, None] * r[:, None, :]
                V = np.cross(E[q - 3], r)
            U[:, :, q] = (np.cross(H[1], L) + H[0][:, None] * V).T
            if grad:
                for i in range(3):
                    for l in range(3):
                        G[i, l, :, q] = H[1][:, l] * V[:, i]
                        if q >= 3:
                            G[i, l, :, q] += H[0] * np.cross(E[q - 3], E[l])[i]
                for i, j, k, e in CROSS:
                    for l in range(3):
                        G[i, l, :, q] += e * (H[2][:, j, l] * L[:, k] + H[1][:, j] * L1[:, k, l])
        return U, G

    def fieldlists(self, c, X):
        """factors at the points of one group: edge fields on the room's lattice, film, rigid share, edge fields on the carried
        lattice (in the body's axes); and the numbers of the fields alive (order: room, film, carried)."""
        F, H = self.factors(X)
        n, R = len(X), self.body.R
        S, ids = ([], []), ([], [])
        kb = self.own(X[:1])[0][0]
        for f in self.fields:
            q = F.get(f)
            if f == "p" or q is None or not np.any(q[0]):
                continue
            o = self.carried(f)
            if o:
                q = (q[0], q[1] @ R, np.matmul(R.T, np.matmul(q[2], R)))
            S[o].append(q)
            m = int(np.prod(self.gb)) if o else self.m
            ids[o].extend(self.start[f] + k * m + self.ids(kb if o else c, self.deg[k], o) for k in range(3))
        film = "p" in self.fields and bool(np.any(H[1]))
        if film:
            ids[0].append(self.start["p"] + self.ids(c, (3, 3, 3)))
        S = [(np.array([q[0] for q in Q]).reshape(-1, n), np.array([q[1] for q in Q]).reshape(-1, n, 3),
              np.array([q[2] for q in Q]).reshape(-1, n, 3, 3)) for Q in S]
        return S, film, H, ids

    def velocity(self, c, X, x):
        out = np.empty((len(X), 3))
        for q in self.groups(X):
            out[q] = self.speeds(c, X[q], x)
        return out

    def speeds(self, c, X, x):
        """flow at points of cell c; rigid inside the body."""
        out = np.empty((len(X), 3))
        i = self.body.inside(X)
        V = x[-6:]
        out[i] = V[:3] + np.cross(V[3:], X[i] - self.body.c)
        o = ~i
        if o.any():
            Y = X[o]
            (S, Q), film, H, ids = self.fieldlists(c, Y)
            u = fast.speed((Y - self.o) / self.h - np.array(c), self.h, S[0], S[1], film, H[1], x[np.concatenate(ids[0])])
            if len(Q[0]):
                u = u + fast.speed(self.own(Y)[1], self.h, Q[0], Q[1], False, H[1], x[np.concatenate(ids[1])]) @ self.body.R.T
            if np.any(H[0]):
                r = Y - self.body.c
                w = V[3:]
                L = 0.5 * np.cross(V[:3], r) - 0.5 * (r * r).sum(1)[:, None] * w
                u = u + np.cross(H[1], L) + H[0][:, None] * (V[:3] + np.cross(w, r))
            out[o] = u
        return out


def turn(R):
    """how the six strain rows (11, 22, 33 times root 2, then twice 23, 31, 12) turn with the axes."""
    E = np.zeros((6, 3, 3))
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        E[i, i, i] = 1.0
        E[3 + i, j, k] = E[3 + i, k, j] = np.sqrt(0.5)
    return np.einsum("aij,ik,bkl,jl->ab", E, R, E, R)


def local(sp_, c, X, w, uo=None, chunk=1500):
    """K, M and the push of the old flow for the points of one cell."""
    parts = []
    R = sp_.body.R
    Q6 = turn(R)
    for g in sp_.groups(X):
        for a in range(0, len(g), chunk):
            o = g[a:a + chunk]
            x, v = X[o], w[o]
            (S, Z), film, H, ids = sp_.fieldlists(c, x)
            body = bool(np.any(H[0]))
            if body:
                ids[1].append(sp_.nf + np.arange(6))
            q = np.sqrt(v)
            B, C = fast.rows((x - sp_.o) / sp_.h - np.array(c), sp_.h, *S, film, H[1], H[2], q, 0)
            Bs, Cs = [B], [C]
            if len(Z[0]):
                B, C = fast.rows(sp_.own(x)[1], sp_.h, *Z, False, H[1], H[2], q, 0)
                Bs.append(np.matmul(Q6, B))
                Cs.append(np.matmul(R, C))
            if body and "h" in sp_.start:
                ids[1].insert(len(ids[1]) - 1, np.array([sp_.start["h"]]))
                U, G = sp_.body.swirl(x, H)
                r2 = np.sqrt(2.0)
                C = (U * q[:, None])[:, :, None]
                B = (np.stack([r2 * G[:, 0, 0], r2 * G[:, 1, 1], r2 * G[:, 2, 2], G[:, 1, 2] + G[:, 2, 1], G[:, 2, 0] + G[:, 0, 2], G[:, 0, 1] + G[:, 1, 0]], 1) * q[:, None])[:, :, None]
                Bs.append(B)
                Cs.append(C)
            if body:
                U, G = sp_.rigid(x, H)
                r2 = np.sqrt(2.0)
                B, C = np.empty((len(x), 6, 6)), np.empty((len(x), 3, 6))
                for i in range(3):
                    j, k = (i + 1) % 3, (i + 2) % 3
                    C[:, i] = U[i] * q[:, None]
                    B[:, i] = r2 * G[i, i] * q[:, None]
                    B[:, 3 + i] = (G[j, k] + G[k, j]) * q[:, None]
                Bs.append(B)
                Cs.append(C)
            B, C = np.concatenate(Bs, 2), np.concatenate(Cs, 2)
            B, C = B.reshape(-1, B.shape[2]), C.reshape(-1, C.shape[2])
            parts.append([np.concatenate(ids[0] + ids[1]), B.T @ B, C.T @ C, None if uo is None else C.T @ (uo[o] * q[:, None]).ravel()])
    if len(parts) == 1:
        return parts[0]
    al = np.unique(np.concatenate([p[0] for p in parts]))
    whole = [al, np.zeros((len(al),) * 2), np.zeros((len(al),) * 2), None if uo is None else np.zeros(len(al))]
    for p in parts:
        k = np.searchsorted(al, p[0])
        ix = np.ix_(k, k)
        whole[1][ix] += p[1]
        whole[2][ix] += p[2]
        if uo is not None:
            whole[3][k] += p[3]
    return whole


_tri = {}


def TRI(n):
    if n not in _tri:
        _tri[n] = np.triu_indices(n)
    return _tri[n]


# ---------------------------------------------------------------- one body, steps
class March:
    """viscosity mu, fluid density rho. Extra mass of the body over the fluid it displaces: extra = (density ratio - 1) * rho."""

    def __init__(self, room, body, h, off=(0, 0, 0), mu=1.0, rho=0.0, extra=0.0, n=6, ntet=4, reach=2.0, power=2, fields="ap",
                 ridge=1e-13, layers=(), nang=48, refine=1, oldcut=0.0, tensor=False, split=True, gs=True, near=False, nk=4, fine=(), inward=False, rise=4,
                 carry='stand', sub=1, ends=False):
        quad.INWARD, quad.RISE = inward, rise
        self.arg = dict(h=h, off=off, reach=reach, power=power, fields=fields, layers=layers, split=split, gs=gs, near=near, nk=nk)
        self.shells = sorted([2 * L for L in layers] + [2 * min(layers) * f for f in fine] if layers else [])
        self.basic = sorted(self.shells + ([reach * h] if ends else []))      # ends: pieces also cut where the walls' reach ends
        self.shells = list(self.basic)
        self.room, self.body, self.h, self.mu, self.rho, self.extra = room, body, h, mu, rho, extra
        self.n, self.ntet, self.ridge, self.nang, self.refine, self.oldcut, self.tensor = n, ntet, ridge, nang, refine, oldcut, tensor
        self.space = Space(room, body, **self.arg)
        self.x = np.zeros(self.space.n)
        self.cache, self.pool = {}, None
        self.info = {}
        self.carry, self.sub = carry, sub               # stand: old flow read where it stood; look: one straight look back in the flow as it
        self.path = None                                # stood; way: back along the flow with the solid on its way, sub pieces of a step
        self.dt = self.last = self.source = None        # source: what brings the old speed to a point, if a time rule gives it (rule.py)

    def fluid(self, old, x):
        """what the matter around the solid held when the step began; at its edges it has the edge's own speed."""
        b, room, rho = old.body, self.room, self.rho
        inroom = (lambda Y: room.ball.inside(Y)) if room.round else (lambda Y: np.all((Y >= room.lo) & (Y <= room.hi), 1))

        def speed(Y):
            i, r = b.inside(Y), inroom(Y)
            u = x[-6:-3] + np.cross(x[-3:], Y - b.c)
            u[~i & ~r] = 0.0
            f = ~i & r
            if f.any():
                u[f] = old.look(Y[f], x)
            return u
        return travel.Material(lambda Y: inroom(Y) & ~b.inside(Y), dict(momentum=lambda Y: rho * speed(Y), speed=speed))

    def back(self, old, x):
        """the flow along which matter is asked back."""
        if self.carry == "look":
            u = self.fluid(old, x).holds["speed"]
            return lambda X, t: u(X)
        return None                                     # stand: no way back; `way` is in rule.py

    def former(self, X, old, x):
        """speed the matter now at X had when the step began; share of points astray."""
        sub, order = dict(stand=(0, 1), look=(1, 1), way=(self.sub, 4))[self.carry]
        q, _, off = travel.carried(X, self.fluid(old, x), ("speed",), self.back(old, x), self.dt, sub, order)
        return q["speed"], off[:, None].astype(float)

    def ask(self, X, inb, old, x):
        """the same for all points; the solid's own matter needs none (its motion is known exactly), but for the old rule."""
        if self.carry == "stand":
            return self.former(X, old, x)
        ask = self.source or (lambda Y: self.former(Y, old, x))
        u, off = np.zeros(X.shape), np.zeros((len(X), 1))
        if not inb.all():
            v, z = ask(X[~inb])
            off = np.zeros((len(X), z.shape[1]))
            u[~inb], off[~inb] = v, z
        return u, off

    def pushfar(self, new, c, X, w, uo):
        """push of the matter in a cell out of the solid's reach: numbers, push."""
        S, film, H, ids = new.fieldlists(c, X)
        C = fast.rows((X - new.o) / new.h - np.array(c), new.h, *S[0], film, H[1], H[2], w, 0)[1]
        return np.concatenate(ids[0]), C.reshape(-1, C.shape[2]).T @ uo.ravel()

    def narrow(self, body):
        """cuts of the points for the narrowest gap: shells a factor 4 apart until under half of it. Returns the gap."""
        room = self.room
        if room.round:
            q = body.c + (getattr(body, "mesh", [np.zeros((1, 3))])[0]) @ body.R.T
            gap = room.ball.a - np.linalg.norm(q - room.ball.c, axis=1).max() - (0 if hasattr(body, "mesh") else body.a)
        else:
            gap = min((body.c - body.reach() - room.lo).min(), (room.hi - body.c - body.reach()).min())
        s = min(self.basic, default=self.h / 4)
        self.shells = list(self.basic)
        while gap > 0 and s >= gap / 2:
            s /= 4
            self.shells.insert(0, s)
        self.info["gap"] = float(gap)
        return gap

    def points(self, new, old):
        """yields cell, X, w, inside-new flag, far flag (far cells never change while the body stays away)."""
        room, h = self.room, self.h
        self.narrow(new.body)
        if room.round:
            X, w, inn = quad.ballpoints(room, self.shells, new.body, None if old is None else old.body, new.o, h, self.nang, self.ntet, new.cuts())
            k = np.clip(np.floor((X - new.o) / h).astype(int), 0, new.nc - 1)
            key = (k[:, 0] * new.nc[1] + k[:, 1]) * new.nc[2] + k[:, 2]
            o = np.argsort(key, kind="stable")
            cut = np.nonzero(np.diff(key[o]))[0] + 1
            for q in np.split(o, cut):
                yield tuple(int(v) for v in k[q[0]]), X[q], w[q], inn[q], False
            return
        solids = [new.body] + ([old.body] if old is not None else [])
        top = max(self.shells, default=0.0)
        near, tags = [], []
        own = new.cuts()
        block = None
        if hasattr(new.body, "a"):                      # a ball in a box room: rays in the box of cells it reaches
            Q = np.array([c for c in new.cells() if np.linalg.norm(np.maximum(np.maximum(new.box(c)[0] - new.body.c, new.body.c - new.box(c)[1]), 0)) < new.far + new.body.a])
            block = Q.min(0), Q.max(0)
            size = min(h, np.sqrt(new.body.a * max(self.info["gap"], 0.)))        # a film between ball and wall is sqrt(radius x gap) wide
            X, w, inn = quad.ballblock(new.box(block[0])[0], new.box(block[1])[1], room, self.shells, new.body, None if old is None else old.body, new.o, h, self.n, size)
            k = np.clip(np.floor((X - new.o) / h).astype(int), block[0], block[1])
            key = (k[:, 0] * new.nc[1] + k[:, 1]) * new.nc[2] + k[:, 2]
            o = np.argsort(key, kind="stable")
            for q in np.split(o, np.nonzero(np.diff(key[o]))[0] + 1):
                yield tuple(int(v) for v in k[q[0]]), X[q], w[q], inn[q], False
        up = self.tensor == 2 and quad.upright(solids)
        level = self.tensor and not up and all(np.abs(np.abs(s.R).max(1) - 1).max() < 1e-14 for s in solids)
        if level:
            faces = [[s.c[i] + e * (s.reach()[i] + q) for s in solids for q in [0.0] + self.shells for e in (-1, 1)]
                     + [q[3] / q[i] for q in own if abs(q[i]) > .5] for i in range(3)]
            for s in solids:                            # a ring: cuts at the hole's walls too; and rings on both sides of each edge
                q0 = [0.0] + self.shells
                for i in range(2):
                    faces[i] += [s.c[i] + e * (s.hole + z * v) for v in q0 if v < s.hole for z in (-1, 1) for e in (-1, 1)] if getattr(s, "hole", 0) else []
                for i in range(3):
                    faces[i] += [s.c[i] + e * (s.half[i] - v) for v in q0 if v < s.half[i] for e in (-1, 1)] if getattr(s, "hole", 0) else []
        for c in new.cells():
            lo, hi = new.box(c)
            if np.any(hi - lo < 1e-9 * h) or block and np.all(np.array(c) >= block[0]) and np.all(np.array(c) <= block[1]):
                continue
            g = min(np.linalg.norm(np.maximum(np.maximum(lo - s.c - s.reach(), s.c - s.reach() - hi), 0)) for s in solids)
            if g >= new.far or block:
                if c in self.cache:
                    yield c, *self.cache[c][4:], None, True
                else:
                    X, w = quad.tensorpoints(lo, hi, room, self.shells, self.n, h)
                    yield c, X, w, np.zeros(len(X), bool), True
            elif up:
                near.append((lo, hi))
                tags.append(c)
            elif level:
                X, w = quad.tensorpoints(lo, hi, room, self.shells, self.n, h, faces)
                yield c, X, w, new.body.inside(X), False
            elif g > top and not (new.near and any(quad.crossed(lo, hi, s) for s in solids)) and not quad.crosses(lo, hi, own):
                X, w = quad.tensorpoints(lo, hi, room, self.shells, self.n, h)
                yield c, X, w, np.zeros(len(X), bool), False
            else:
                near.append((lo, hi))
                tags.append(c)
        if near and up:
            for c, X, w, inn in quad.columnpoints(tags, near, room, self.shells, new.body, None if old is None else old.body, self.n, h, own):
                yield c, X, w, inn, False
        elif near:
            X, w, g, inn = quad.boxpoints(near, range(len(near)), room, self.shells, new.body, None if old is None else old.body, self.ntet, h,
                                         [q for q in self.shells if q <= self.oldcut * self.h], own, new.near)
            o = np.argsort(g, kind="stable")
            for q in np.split(o, np.nonzero(np.diff(g[o]))[0] + 1):
                yield tags[g[q[0]]], X[q], w[q], inn[q], False

    def assemble(self, new, old=None, xold=None):
        """K, M in upper form, right side from the old flow, the old flow's push on the body's own volume, and its square."""
        rhs = np.zeros(new.n)
        I, J, VK, VM = [], [], [], []
        nb = np.zeros(6)
        sq = vol = volb = 0.0
        npt = size = 0
        tot = [0, 0]

        def flush():
            nonlocal I, J, VK, VM, size
            if I:
                ij = (np.concatenate(I), np.concatenate(J))
                for k, v in enumerate((VK, VM)):
                    tot[k] = sp.csr_matrix((np.concatenate(v), ij), (new.n, new.n)) + tot[k]
            I, J, VK, VM, size = [], [], [], [], 0
        stray = np.zeros(1)

        space = new

        def work(c, X, w, inb, far):
            """all shares of one lot of points: only reads, so lots run side by side."""
            new = copy.copy(space)                      # a space keeps scratch of its last points: one copy a lot
            z = dict(sq=0., vol=0., volb=0., npt=0, stray=0., nb=np.zeros(6), ids=None, r=None, far=None, keep=None)
            uo = None
            if inb is None:
                z["ids"], z["K"], z["M"], z["vol"] = self.cache[c][:4]
                if old is not None and self.carry != "stand":
                    uo, off = self.ask(X, np.zeros(len(X), bool), old, xold)
                    z["stray"] = w @ off
                    z["sq"] = w @ (uo ** 2).sum(1)
                    z["far"] = self.pushfar(new, c, X, w, uo)
                elif old is not None:
                    a, b = TRI(len(z["ids"]))
                    M, y = z["M"], xold[z["ids"]]
                    z["r"] = np.bincount(a, M * y[b], len(y)) + np.bincount(b, M * y[a], len(y)) - M[a == b] * y
                    z["sq"] = y @ z["r"]
                return z
            if old is not None:
                uo, off = self.ask(X, inb, old, xold)
                z["stray"] = (w * ~inb) @ off
                if inb.any():
                    a = uo[inb] * w[inb][:, None]
                    z["nb"] = np.concatenate([a.sum(0), np.cross(X[inb] - new.body.c, a).sum(0)])
            f = ~inb
            z.update(volb=w[inb].sum(), vol=w[f].sum(), npt=len(X))
            if f.any():
                if uo is not None:
                    z["sq"] = w[f] @ (uo[f] ** 2).sum(1)
                z["ids"], K, M, z["r"] = local(new, c, X[f], w[f], None if uo is None else uo[f])
                a, b = TRI(len(z["ids"]))
                z["K"], z["M"] = K[a, b], M[a, b]
                if far:
                    z["keep"] = X, w
            return z

        def lots():
            """a lot at most of 6000 points, a few lots waiting: the sums are added in the same order whatever the number of threads."""
            line = collections.deque()
            for c, X, w, inb, far in self.points(new, None if self.carry == "way" else old):
                for s in [slice(None)] if inb is None or far or len(X) <= 6000 else [slice(k, k + 6000) for k in range(0, len(X), 6000)]:
                    if self.pool is None:
                        yield c, work(c, X[s], w[s], None if inb is None else inb[s], far)
                        continue
                    line.append((c, self.pool.submit(work, c, X[s], w[s], None if inb is None else inb[s], far)))
                    if len(line) > 12:
                        q = line.popleft()
                        yield q[0], q[1].result()
            for q in line:
                yield q[0], q[1].result()
        new.scal(new.room.lo + .0137 * (new.room.hi - new.room.lo)[None]) if hasattr(new, "scal") else None      # tables made before the threads start
        for c, z in lots():
            stray = stray + z["stray"]
            nb, sq, vol, volb, npt = nb + z["nb"], sq + z["sq"], vol + z["vol"], volb + z["volb"], npt + z["npt"]
            if z["far"]:
                rhs[z["far"][0]] += z["far"][1]
            ids, r = z["ids"], z["r"]
            if ids is None:
                continue
            a, b = TRI(len(ids))
            K, M = z["K"], z["M"]
            if z["keep"]:
                X, w = z["keep"]
                if len(ids) == 54 and abs(w.sum() - self.h ** 3) < 1e-12 * self.h ** 3:      # open water: all alike
                    K, M = self.open = getattr(self, "open", (K, M))
                self.cache[c] = (ids, K, M, w.sum(), X, w)
            if r is not None:
                rhs[ids] += r
            ia, ib = ids[a], ids[b]
            I.append(np.minimum(ia, ib).astype(np.int32))
            J.append(np.maximum(ia, ib).astype(np.int32))
            VK.append(K)
            VM.append(M)
            size += len(K)
            if size > 5e6:
                flush()
        flush()
        K, M = tot
        b = new.body
        S = b.inertia()
        MB = np.zeros((6, 6))
        MB[:3, :3] = np.eye(3) * b.vol
        MB[3:, 3:] = np.trace(S) * np.eye(3) - S
        self.info.update(points=npt, volume=vol, volume_body=volb, stray=float(stray[0]))
        self.tally = stray[1:]                          # sums the rule asked for beside
        return K, M, rhs, MB, nb, sq

    def solve(self, new, A, B):
        """free part for right sides B (n, k), rigid part prescribed by the caller; A upper csr."""
        nf = new.nf
        d = A.diagonal()[:nf]
        use = np.nonzero(d > 1e-26 * d.max())[0]
        s = 1 / np.sqrt(d[use])
        Q = sp.diags(s) @ A[use][:, use] @ sp.diags(s)
        top = np.zeros(nf)
        cut = sorted(new.start.values()) + [nf]
        for u, v in zip(cut[:-1], cut[1:]):
            top[u:v] = d[u:v].max(initial=0)
        Q = sp.csr_matrix(Q + self.ridge * sp.diags(np.maximum(1, top[use] / d[use])))      # a share of the largest of the kind
        Q.sort_indices()
        t = time.time()
        import pypardiso
        ps = pypardiso.PyPardisoSolver(mtype=2)
        ps.factorize(Q)
        R = np.asfortranarray(s[:, None] * B[use])
        y = ps.solve(Q, R).reshape(len(use), -1)
        diag, QT = Q.diagonal()[:, None], Q.T            # the whole matrix from its upper half, no second copy
        for _ in range(self.refine):
            y = y + ps.solve(Q, np.asfortranarray(R - (Q @ y + QT @ y - diag * y))).reshape(len(use), -1)
        try:
            self.info["factor_GB"] = 8e-9 * ps.get_iparm(18)
        except Exception:
            pass
        ps.free_memory(everything=True)
        X = np.zeros((nf, B.shape[1]))
        X[use] = s[:, None] * y
        self.info.update(unknowns=len(use), nnz=Q.nnz, t_solve=time.time() - t)
        return X

    def witness(self, add=1):
        """R7PTS's second reading: loss and motion energy of the solved flow, read with `add` more points a way. Returns their relative changes and that of
        the solve's energy (loss + density/step x motion energy x 2): large when mixes of functions hide between the points. No carried flow is needed: only the present flow is read again."""
        keep = self.n, self.ntet, self.nang, self.cache, self.info
        x = self.x
        sym = lambda Z: float(2 * (x @ (Z @ x)) - Z.diagonal() @ (x * x))
        self.n, self.ntet, self.nang, self.cache, self.info = keep[0] + add, keep[1] + add, keep[2] + 8 * add, {}, dict(self.info)
        q, self.cacheq = getattr(self, "cacheq", {}), {}
        K, M = self.assemble(self.space, None)[:2]
        self.n, self.ntet, self.nang, self.cache, self.info = keep
        self.cacheq = q
        a, b, was = self.mu * sym(K), self.al * sym(M), self.lost + self.al * self.last
        return a / self.lost - 1, sym(M) / self.last - 1 if self.last else 0., (a + b) / was - 1

    def step(self, body, dt, V=None, F=None):
        """One implicit step to the pose `body` with rigid velocity V prescribed, or load F given (6 numbers: force, torque).
        dt None: flow at rest state (no inertia). Returns a dict."""
        t0 = time.time()
        old, xo = self.space, self.x
        steady = dt is None
        if not steady:
            self.path = travel.Told(old.body, body, dt)
        self.dt = dt
        new = Space(self.room, body, **self.arg)
        al = 0.0 if steady else self.rho / dt
        ae = 0.0 if steady else self.extra / dt
        K, M, r, MB, nb, sq = self.assemble(new, None if steady or not self.rho else old, xo)
        t1 = time.time() - t0
        nf = new.nf
        A = sp.csr_matrix(self.mu * K + al * M)
        rf = al * r[:nf]
        KR = A[:nf][:, nf:].toarray()
        KK = A[nf:][:, nf:].toarray()
        KK = KK + np.triu(KK, 1).T
        full = np.concatenate([rf[:, None], -KR], 1)
        Y = self.solve(new, A, full)
        S = KK + KR.T @ Y[:, 1:]                       # resistance of the fluid outside the body
        g = al * r[nf:] - KR.T @ Y[:, 0]               # push of the old flow
        Vo = xo[-6:]
        # body filled with fluid (al) + extra mass (ae)
        gb = al * nb + ae * (MB @ Vo)
        if self.carry != "stand" and not steady:        # the solid's matter goes with it: speed and turning momentum about its centre
            J = old.body.inertia()
            gb = (al + ae) * np.concatenate([body.vol * Vo[:3], (np.trace(J) * np.eye(3) - J) @ Vo[3:]])
        if V is None:
            V = np.linalg.solve(S + (al + ae) * MB, np.asarray(F, float) + g + gb)
        V = np.asarray(V, float)
        fluid = S @ V - g                              # force the body must give the outer fluid
        total = fluid + (al + ae) * (MB @ V) - gb
        x = np.concatenate([Y[:, 0] + Y[:, 1:] @ V, V])
        sym = lambda Z: float(2 * (x @ (Z @ x)) - Z.diagonal() @ (x * x))
        ek = 0.5 * self.rho * (sym(M) + V @ MB @ V) + 0.5 * self.extra * V @ MB @ V
        loss = self.mu * sym(K)
        kf = 0.5 * self.rho * sym(M)
        ko = 0.5 * self.rho * sq
        kd = kf + ko - self.rho * float(r @ x)
        self.space, self.x, self.y, self.body = new, x, Y[:, 1:], body
        self.info["T"] = None if steady or self.last is None else ko - 0.5 * self.rho * self.last     # false gain or loss by carrying alone
        self.last, self.lost, self.al = sym(M), loss, al
        self.info["t_setup"] = t1
        self.info["t_step"] = time.time() - t0
        return dict(V=V.tolist(), fluid=fluid.tolist(), total=total.tolist(), kinetic=ek, loss=loss, K=kf, Kold=ko, Kdiff=kd, S=S.tolist(), **self.info)


def nearthird(body, X, e=1e-5):
    """third slopes of the nearest-point distance (first place in the body's axes), by differences; comparison only."""
    o = np.empty((len(X), 3, 3, 3))
    for j in range(3):
        s = e * np.eye(3)[j]
        o[..., j] = (body.dist(X + s)[2] - body.dist(X - s)[2]) / 2 / e
    return np.einsum("ik,nilj->nklj", body.R, o)


def rot(axis, ang):
    k = np.array(axis, float)
    k /= np.linalg.norm(k)
    Q = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * Q + (1 - np.cos(ang)) * Q @ Q


def lengths(mu, alpha, h, ratio=4.0, least=None):
    """lengths of the near-wall profiles, a factor `ratio` apart, up to half a cell. The smallest is that of the layer one step
    makes, sqrt(mu dt / rho) (alpha = rho / dt), and never larger than `least` cells (None: no such bound)."""
    L = np.sqrt(mu / alpha) if alpha else np.inf
    if least:
        L = min(L, least * h)
    out = []
    while L < h / 2:
        out.append(float(L))
        L *= ratio
    return tuple(out)


def least(body, h):
    """upper bound of the smallest length, in cells: 1/16, or the body's own thickness (volume over surface) if that is less."""
    return min(1 / 16, body.vol / body.area / h)
