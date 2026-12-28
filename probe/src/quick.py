"""The same integrals as lean.local, summed in another order; no other rule, no other points.
Every function is curl(S p e_k): S one of a few scalars of the place (shares, layers), p a polynomial of the cell.
1. at a point only the products of the S and their slopes are formed (10 x 10 a pair of scalars), not of the functions;
2. points stand in columns along z: sums times z^n first, then times x^i y^j;
3. the polynomials are put in at the end, from tables that do not know the points.
Points not in columns: lean.local."""
import copy
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from numba import njit

import dist
import distq
import fast
import lean
import quad
from lean import EPS

JET = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
JX = {j: i for i, j in enumerate(JET)}


# ---------------------------------------------------------------- the scalars S with their slopes (10 numbers, order JET)
@njit(cache=False, nogil=True)
def jm(a, b, o):
    o[0] = a[0] * b[0]
    for i in range(1, 4):
        o[i] = a[i] * b[0] + a[0] * b[i]
        o[3 + i] = a[3 + i] * b[0] + 2 * a[i] * b[i] + a[0] * b[3 + i]
    o[7] = a[7] * b[0] + a[1] * b[2] + a[2] * b[1] + a[0] * b[7]
    o[8] = a[8] * b[0] + a[1] * b[3] + a[3] * b[1] + a[0] * b[8]
    o[9] = a[9] * b[0] + a[2] * b[3] + a[3] * b[2] + a[0] * b[9]


@njit(cache=False, nogil=True)
def jc(a, f, f1, f2, o):
    o[0] = f
    for i in range(1, 4):
        o[i] = f1 * a[i]
        o[3 + i] = f2 * a[i] * a[i] + f1 * a[3 + i]
    o[7] = f2 * a[1] * a[2] + f1 * a[7]
    o[8] = f2 * a[1] * a[3] + f1 * a[8]
    o[9] = f2 * a[2] * a[3] + f1 * a[9]


@njit(cache=False, nogil=True)
def jrot(a, R, o):
    """slopes along axes e_i = sum_j R[i, j] a_j."""
    o[0] = a[0]
    H = np.array([[a[4], a[7], a[8]], [a[7], a[5], a[9]], [a[8], a[9], a[6]]])
    for i in range(3):
        o[1 + i] = R[i, 0] * a[1] + R[i, 1] * a[2] + R[i, 2] * a[3]
    q = 4
    for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        s = 0.0
        for k in range(3):
            for l in range(3):
                s += R[i, k] * R[j, l] * H[k, l]
        o[q] = s
        q += 1


@njit(cache=False, nogil=True)
def wgt(d, D, p):
    if d >= D:
        return 0.0, 0.0, 0.0
    t = 1 - d / D
    f, f1, f2 = t ** p, -p * t ** (p - 1) / D, p * (p - 1) * t ** (p - 2) / D ** 2
    return f / d, f1 / d - f / d ** 2, f2 / d - 2 * f1 / d ** 2 + 2 * f / d ** 3


@njit(cache=False, nogil=True)
def scalars(X, P, lo, hi, D, p, R, layers, gs, h, ball):
    """X: places; P: Taylor numbers of the body's distance, body axes. Out (n, 2, F, 10): in the room's axes, in the body's;
    F: a, w by layer, H of the body, then (b by layer, g) times 1 and the three parts of the direction. Slopes times h^order."""
    n, nl = len(X), len(layers)
    nF = 2 + nl + 4 * (nl + 1)
    out = np.empty((n, 2, nF, 10))
    Rt = R.T.copy()
    T, iT, z, d = np.empty(10), np.empty(10), np.empty(10), np.empty(10)
    Pj, a, m = np.empty(10), np.empty(10), np.empty(10)
    W, S, H, B = np.empty((2, 10)), np.empty((2, 10)), np.empty((2, 10)), np.empty((nl + 1, 10))
    cut = np.zeros((4, 10))
    cut[0, 0] = 1.0
    dj = np.empty(10)
    flat = np.abs(R - np.eye(3)).max() < 1e-15
    fac = np.array([1., h, h, h, h * h, h * h, h * h, h * h, h * h, h * h])
    for q in range(n):
        z[:] = 0.0
        if ball[3] > 0:                                 # a round room: centre, radius
            r0, r1, r2 = X[q, 0] - ball[0], X[q, 1] - ball[1], X[q, 2] - ball[2]
            y = max(math.sqrt(r0 * r0 + r1 * r1 + r2 * r2), 1e-300)
            r0, r1, r2 = r0 / y, r1 / y, r2 / y
            m[0], m[1], m[2], m[3] = ball[3] - y, -r0, -r1, -r2
            m[4], m[5], m[6] = (r0 * r0 - 1) / y, (r1 * r1 - 1) / y, (r2 * r2 - 1) / y
            m[7], m[8], m[9] = r0 * r1 / y, r0 * r2 / y, r1 * r2 / y
            f, f1, f2 = wgt(m[0], D, p)
            jc(m, f, f1, f2, z)
        for i in range(0 if ball[3] > 0 else 3):
            for v, sg in ((X[q, i] - lo[i], 1.0), (hi[i] - X[q, i], -1.0)):
                f, f1, f2 = wgt(v, D, p)
                z[0] += f
                z[1 + i] += sg * f1
                z[4 + i] += f2
        jrot(z, Rt, W[0])
        t = P[q]
        dj[0], dj[1], dj[2], dj[3], dj[4], dj[5], dj[6], dj[7], dj[8], dj[9] = t[0], t[1], t[2], t[3], 2 * t[4], 2 * t[7], 2 * t[9], t[5], t[6], t[8]
        f, f1, f2 = wgt(t[0], D, p)
        jc(dj, f, f1, f2, W[1])
        # the direction: d_k, its slopes and second slopes from the Taylor numbers of degree 3
        cut[1, 0], cut[1, 1], cut[1, 2], cut[1, 3] = t[1], 2 * t[4], t[5], t[6]
        cut[1, 4], cut[1, 5], cut[1, 6], cut[1, 7], cut[1, 8], cut[1, 9] = 6 * t[10], 2 * t[13], 2 * t[15], 2 * t[11], 2 * t[12], t[14]
        cut[2, 0], cut[2, 1], cut[2, 2], cut[2, 3] = t[2], t[5], 2 * t[7], t[8]
        cut[2, 4], cut[2, 5], cut[2, 6], cut[2, 7], cut[2, 8], cut[2, 9] = 2 * t[11], 6 * t[16], 2 * t[18], 2 * t[13], t[14], 2 * t[17]
        cut[3, 0], cut[3, 1], cut[3, 2], cut[3, 3] = t[3], t[6], t[8], 2 * t[9]
        cut[3, 4], cut[3, 5], cut[3, 6], cut[3, 7], cut[3, 8], cut[3, 9] = 2 * t[12], 2 * t[17], 6 * t[19], t[14], 2 * t[15], 2 * t[18]
        for i in range(10):
            T[i] = W[0, i] + W[1, i]
        T[0] += 1 / D
        y = 1 / T[0]
        jc(T, y, -y * y, 2 * y ** 3, iT)
        for b in range(2):
            jm(W[b], iT, S[b])
            v = S[b, 0]
            jc(S[b], v * v * (3 - 2 * v), 6 * v * (1 - v), 6 - 12 * v, H[b])
        O = out[q, 1]
        for i in range(10):
            a[i] = -H[0, i] - H[1, i]
        a[0] += 1.0
        O[0] = a
        O[1 + nl] = H[1]
        for b in range(2):
            y = 1 / (W[b, 0] + 2 / D)
            jc(W[b], y, -y * y, 2 * y ** 3, d)
            for j in range(nl):
                L = layers[j]
                g = -math.expm1(-d[0] / L)
                jc(d, d[0] - L * g, g, (1 - g) / L, Pj)
                jm(H[b], Pj, O[1 + j] if b == 0 else B[j])
        jm(a, H[1] if gs == 2 else S[1], B[nl])
        for j in range(nl + 1):
            for k in range(4):
                jm(B[j], cut[k], O[2 + nl + 4 * j + k])
        for f in range(nF):
            if flat:
                m[:] = O[f]
            else:
                jrot(O[f], R, m)
            for i in range(10):
                out[q, 0, f, i] = m[i] * fac[i]
                O[f, i] *= fac[i]
    return out


@njit(cache=False, nogil=True)
def pm(a, b, o):
    """product: value and first slopes."""
    o[0] = a[0] * b[0]
    for i in range(1, 4):
        o[i] = a[i] * b[0] + a[0] * b[i]


@njit(cache=False, nogil=True)
def pc(a, f, f1, o):
    o[0] = f
    for i in range(1, 4):
        o[i] = f1 * a[i]


@njit(cache=False, nogil=True)
def scalars1(X, P, lo, hi, D, p, R, layers, gs, h, ball):
    """scalars, values and first slopes only (n, 2, F, 4): what reading a flow needs. Shares that are nought are left at nought."""
    n, nl = len(X), len(layers)
    nF = 2 + nl + 4 * (nl + 1)
    out = np.zeros((n, 2, nF, 4))
    T, iT, z, d, Pj, a = np.empty(4), np.empty(4), np.empty(4), np.empty(4), np.empty(4), np.empty(4)
    W, S, H, B = np.zeros((2, 4)), np.zeros((2, 4)), np.zeros((2, 4)), np.empty((nl + 1, 4))
    cut = np.zeros((4, 4))
    cut[0, 0] = 1.0
    for q in range(n):
        z[:] = 0.0
        if ball[3] > 0:
            r0, r1, r2 = X[q, 0] - ball[0], X[q, 1] - ball[1], X[q, 2] - ball[2]
            y = max(math.sqrt(r0 * r0 + r1 * r1 + r2 * r2), 1e-300)
            f, f1, _ = wgt(ball[3] - y, D, p)
            z[0], z[1], z[2], z[3] = f, -f1 * r0 / y, -f1 * r1 / y, -f1 * r2 / y
        else:
            for i in range(3):
                for v, sg in ((X[q, i] - lo[i], 1.0), (hi[i] - X[q, i], -1.0)):
                    f, f1, _ = wgt(v, D, p)
                    z[0] += f
                    z[1 + i] += sg * f1
        W[0, 0] = z[0]
        for i in range(3):
            W[0, 1 + i] = R[0, i] * z[1] + R[1, i] * z[2] + R[2, i] * z[3]
        t = P[q]
        f, f1, _ = wgt(t[0], D, p)
        pc(t, f, f1, W[1])
        for i in range(4):
            T[i] = W[0, i] + W[1, i]
        T[0] += 1 / D
        y = 1 / T[0]
        pc(T, y, -y * y, iT)
        for b in range(2):
            pm(W[b], iT, S[b])
            v = S[b, 0]
            pc(S[b], v * v * (3 - 2 * v), 6 * v * (1 - v), H[b])
        O = out[q, 1]
        for i in range(4):
            a[i] = -H[0, i] - H[1, i]
        a[0] += 1.0
        O[0] = a
        O[1 + nl] = H[1]
        for b in range(2):
            if W[b, 0] == 0.0:
                continue
            y = 1 / (W[b, 0] + 2 / D)
            pc(W[b], y, -y * y, d)
            for j in range(nl):
                g = -math.expm1(-d[0] / layers[j])
                pc(d, d[0] - layers[j] * g, g, Pj)
                pm(H[b], Pj, O[1 + j] if b == 0 else B[j])
        if W[1, 0] != 0.0:
            pm(a, H[1] if gs == 2 else S[1], B[nl])
            cut[1, 0], cut[1, 1], cut[1, 2], cut[1, 3] = t[1], 2 * t[4], t[5], t[6]
            cut[2, 0], cut[2, 1], cut[2, 2], cut[2, 3] = t[2], t[5], 2 * t[7], t[8]
            cut[3, 0], cut[3, 1], cut[3, 2], cut[3, 3] = t[3], t[6], t[8], 2 * t[9]
            for j in range(nl + 1):
                for k in range(4):
                    pm(B[j], cut[k], O[2 + nl + 4 * j + k])
        for f in range(nF):
            m = out[q, 0, f]
            m[0] = O[f, 0]
            for i in range(3):
                m[1 + i] = h * (R[i, 0] * O[f, 1] + R[i, 1] * O[f, 2] + R[i, 2] * O[f, 3])
            for i in range(1, 4):
                O[f, i] *= h
    return out


# ---------------------------------------------------------------- polynomials: tables
def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def unit(*q):
    return tuple(sum(int(i == j) for i in q) for j in range(3))


def second(k, s):
    """strain rows of curl(P e_k): list per row of (which second slope, factor)."""
    i, j = (k + 1) % 3, (k + 2) % 3
    r = np.sqrt(2.0)
    return {i: [(unit(i, j), r)], j: [(unit(i, j), -r)], 3 + k: [(unit(j, j), 1.0), (unit(i, i), -1.0)], 3 + j: [(unit(j, k), 1.0)], 3 + i: [(unit(i, k), -1.0)]}


def first(k, s):
    i, j = (k + 1) % 3, (k + 2) % 3
    return {i: [(unit(j), 1.0)], j: [(unit(i), -1.0)]}


class Table:
    """rows (monomial function of side A) x (of side B) from the sums over the points. A, B: lists of (k, exponents)."""

    def __init__(self, A, B, sym=False):
        self.nA, self.nB = len(A), len(B)
        kA, kB = np.array([k for k, _ in A]), np.array([k for k, _ in B])
        eA, eB = np.array([m for _, m in A]), np.array([m for _, m in B])
        self.nz = int(eA[:, 2].max() + eB[:, 2].max()) + 1
        top = int(max(eA[:, :2].max() + eB[:, :2].max(), 0)) + 1
        parts = {}
        for name, rule, order in (("K", second, 2), ("M", first, 1)):
            rows, keys, vals = [], [], []
            for k in range(3):
                for l in range(3):
                    P, Q = rule(k, 0), rule(l, 0)
                    ia, ib = np.nonzero(kA == k)[0], np.nonzero(kB == l)[0]
                    if not len(ia) or not len(ib):
                        continue
                    ga, gb = np.meshgrid(ia, ib, indexing="ij")
                    ga, gb = ga.ravel(), gb.ravel()
                    for r in set(P) & set(Q):
                        for s, u in P[r]:
                            for t, v in Q[r]:
                                for al, ca, fa in split(s):
                                    for be, cb, fb in split(t):
                                        a, b = eA[ga], eB[gb]
                                        c = u * v * ca * cb * fall(a, fa) * fall(b, fb)
                                        e = a - fa + b - fb
                                        o = c != 0
                                        rows.append((ga * self.nB + gb)[o])
                                        keys.append((((JX[al] * 10 + JX[be]) * 16 + e[o, 2]) * 16 + e[o, 0]) * 16 + e[o, 1])
                                        vals.append(c[o])
            parts[name] = [np.concatenate(x) for x in (rows, keys, vals)]
        xy = sorted({(int(q) // 16 % 16, int(q) % 16) for p in parts.values() for q in np.unique(p[1])})
        self.xy = np.array(xy)
        ix = np.full(256, -1)
        for i, (a, b) in enumerate(xy):
            ix[a * 16 + b] = i
        nE = len(xy)
        self.size = 100 * self.nz * nE
        for name, (r, q, v) in parts.items():
            col = (q // 4096 * self.nz + q // 256 % 16) * nE + ix[q % 256]
            m = sp.csr_matrix((v, (r, col)), (self.nA * self.nB, self.size))
            m.sum_duplicates()
            m.data[np.abs(m.data) < 1e-14] = 0
            m.eliminate_zeros()
            setattr(self, name, (m.indptr.astype(np.int64), m.indices.astype(np.int32), m.data))


def split(s):
    """second or first slope s of S p: (slope on S, factor, slope on p)."""
    out = []
    for a in np.ndindex(*(v + 1 for v in s)):
        c = np.prod([math.comb(s[i], a[i]) for i in range(3)])
        out.append((tuple(int(v) for v in a), float(c), np.array(s) - np.array(a)))
    return out


def fall(e, m):
    c = np.ones(len(e))
    for i in range(3):
        for j in range(int(m[i])):
            c = c * np.maximum(e[:, i] - j, 0)
    return c


EDGE = [(k, m) for k in range(3) for m in np.ndindex(*(2 if i == k else 3 for i in range(3)))]
FILM = [(k, m) for k in range(3) for m in np.ndindex(*(3 if i == k else 4 for i in range(3)))]
TURN = [(k, (a, b, c)) for k in range(3) for a in range(5) for b in range(5) for c in range(3 if k < 2 else 2) if a + b <= (3 if k < 2 else 4)]
ONE = {1: np.array([[.5, -1], [.5, 1]]), 2: np.array([[.125, -.5, .5], [.75, 0, -1], [.125, .5, .5]]),
       3: np.array([[1 / 48, -1 / 8, 1 / 4, -1 / 6], [23 / 48, -5 / 8, -1 / 4, 1 / 2], [23 / 48, 5 / 8, -1 / 4, -1 / 2], [1 / 48, 1 / 8, 1 / 4, 1 / 6]])}   # splines in t - 1/2


def shift(s, n):
    """(t + s)^i in powers of t."""
    return np.array([[math.comb(i, j) * s ** (i - j) if j <= i else 0.0 for j in range(n)] for i in range(n)])


def edgemap(s=(0., 0., 0.)):
    """columns: the 54 edge splines of a cell, rows: EDGE monomials; the splines' own middle at -s."""
    C = np.zeros((54, 54))
    for k in range(3):
        M = np.ones((1, 1))
        for i in range(3):
            p = 1 if i == k else 2
            M = np.kron(M, ONE[p] @ shift(s[i], p + 1))
        C[18 * k:18 * k + 18, 18 * k:18 * k + 18] = M.T
    return C


def turnmap(R, s):
    """body edge splines (axes turned about z) in the room's monomials TURN; their own place is T = R^T t + s."""
    ix = {q: i for i, q in enumerate(TURN)}
    C = np.zeros((len(TURN), 54))
    from numpy.polynomial import polynomial as pl
    lin = [np.array([[s[i], R[1, i]], [R[0, i], 0.0]]) for i in range(2)]

    def mul(a, b):
        o = np.zeros((a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1))
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                if a[i, j]:
                    o[i:i + b.shape[0], j:j + b.shape[1]] += a[i, j] * b
        return o
    pw = []
    for i in range(2):
        q = [np.ones((1, 1))]
        for _ in range(2):
            q.append(mul(q[-1], lin[i]))
        pw.append(q)
    n = 0
    for k in range(3):
        d = [1 if i == k else 2 for i in range(3)]
        Z = ONE[d[2]] @ shift(s[2], d[2] + 1)
        f = []
        for i in range(2):
            f.append([sum(np.pad(c * pw[i][e], (0, 2 - e)) for e, c in enumerate(row)) for row in ONE[d[i]]])
        for a in range(d[0] + 1):
            for b in range(d[1] + 1):
                P = mul(f[0][a], f[1][b])
                for g in range(d[2] + 1):
                    for l in ((0, 1) if k < 2 else (2,)):
                        for i, j in np.argwhere(np.abs(P) > 0):
                            if i + j <= (3 if k < 2 else 4):
                                for e in range(d[2] + 1):
                                    C[ix[l, (int(i), int(j), e)], n] += R[l, k] * P[i, j] * Z[g, e]
                    n += 1
    del pl
    return C


def filmmap(h, mid):
    """columns: 64 film splines phi (function - curl(H grad phi)), then six unit motions curl(H L); rows FILM. mid: middle of the
    cell from the body's centre. Slopes carry 1/h, H's own slopes h: the common factor is taken out in `scale`."""
    ix = {q: i for i, q in enumerate(FILM)}
    C = np.zeros((len(FILM), 70))
    B = ONE[3]
    n = 0
    for a in range(4):
        for b in range(4):
            for c in range(4):
                P = np.einsum("i,j,k->ijk", B[a], B[b], B[c])
                for i, j, l in np.ndindex(4, 4, 4):
                    e = (i, j, l)
                    for k in range(3):
                        if e[k]:
                            m = list(e)
                            m[k] -= 1
                            C[ix[k, tuple(m)], n] -= P[i, j, l] * e[k] / h
                n += 1
    I = np.eye(3)
    for q in range(3):
        for k in range(3):                              # L = e x r / 2, r = mid + h t
            for j in range(3):
                w = 0.5 * EPS[k, q, j]
                if w:
                    C[ix[k, (0, 0, 0)], 64 + q] += w * mid[j]
                    C[ix[k, unit(j)], 64 + q] += w * h
        for j in range(3):                              # L = - r^2 e / 2
            C[ix[q, (0, 0, 0)], 67 + q] -= .5 * mid[j] ** 2
            C[ix[q, unit(j)], 67 + q] -= mid[j] * h
            C[ix[q, unit(j, j)], 67 + q] -= .5 * h * h
    del I
    return C


# ---------------------------------------------------------------- sums over the points
NB = 32


@njit(cache=False, nogil=True, fastmath=True)
def raw(A, B, w, z, nz, xy, sym, out, line, top):
    """A (n2, m, FA, 10), B likewise: scalars in columns; w (n2, m); z (m,); xy (n2, nE): powers of the place.
    Added to out: for each f of A a run nE x (g from f or 0) x 10 (slopes of g) x nz x 10 (of f).
    line: where the columns' first place changes; if the columns stand in lines, y^j is summed along the lines first (top powers)."""
    n2, m, FA, FB, nE = A.shape[0], A.shape[1], A.shape[2], B.shape[2], xy.shape[1]
    lines = top > 0
    zp = np.ones((nz, m))
    for i in range(1, nz):
        zp[i] = zp[i - 1] * z
    # blocks of columns
    cut = [0]
    lcut = [0]
    if lines:
        l0 = 0
        while l0 < len(line) - 1:
            l1 = l0 + 1
            while l1 < len(line) - 1 and line[l1 + 1] - line[l0] <= NB:
                l1 += 1
            cut.append(line[l1])
            lcut.append(l1)
            l0 = l1
    else:
        while cut[-1] < n2:
            cut.append(min(n2, cut[-1] + NB))
    big = 0
    for i in range(len(cut) - 1):
        big = max(big, cut[i + 1] - cut[i])
    BT = np.empty((n2, FB * 10, m))
    for v in range(n2):
        for i in range(m):
            for g in range(FB):
                for b in range(10):
                    BT[v, g * 10 + b, i] = B[v, i, g, b]
    if lines:
        Ey = np.empty((top, n2))
        for e in range(top):
            Ey[e] = xy[:, e]
        Ex = np.empty((len(line) - 1, top))
        for l in range(len(line) - 1):
            for e in range(top):
                Ex[l, e] = xy[line[l], e * top]
    aw = np.empty((m, nz * 10))
    buf = np.empty(big * FB * nz * 100)
    bu2 = np.empty((big if lines else 0) * max(top, 1) * FB * nz * 100)
    res = np.empty(nE * FB * nz * 100)
    at = 0
    for f in range(FA):
        g0 = f if sym else 0
        k = (FB - g0) * nz * 100
        o = res[:nE * k].reshape(nE, k)
        for s in range(len(cut) - 1):
            q0 = cut[s]
            c = cut[s + 1] - q0
            Z = buf[:c * k].reshape(c, k)
            for v in range(c):
                for i in range(m):
                    y = w[q0 + v, i]
                    for n in range(nz):
                        x = y * zp[n, i]
                        for a in range(10):
                            aw[i, n * 10 + a] = A[q0 + v, i, f, a] * x
                np.dot(BT[q0 + v, g0 * 10:], aw, Z[v].reshape(k // (10 * nz), 10 * nz))
            if lines:
                l0, l1 = lcut[s], lcut[s + 1]
                Y = bu2[:(l1 - l0) * top * k].reshape(l1 - l0, top * k)
                for l in range(l0, l1):
                    u, v = line[l], line[l + 1]
                    np.dot(np.ascontiguousarray(Ey[:, u:v]), Z[u - q0:v - q0], Y[l - l0].reshape(top, k))
                np.dot(Ex[l0:l1].T, Y, res[:nE * k].reshape(top, top * k))
            else:
                np.dot(xy[q0:q0 + c].T, Z, o)
            for i in range(nE * k):
                out[at + i] += res[i]
        at += nE * k


def lined(xy, T):
    """lines of columns with the same first place, if they stand so and the powers are a full square."""
    n = int(round(len(T.xy) ** .5))
    if n * n != len(T.xy):
        return np.zeros(1, np.int64), 0
    d = np.nonzero(np.abs(np.diff(xy[:, 0])) > 1e-13)[0] + 1
    if len(xy) < 2.5 * (len(d) + 1):
        return np.zeros(1, np.int64), 0
    return np.r_[0, d, len(xy)].astype(np.int64), n


def room_for(FA, FB, nz, nE, sym):
    return np.zeros((FA * (FA + 1) // 2 if sym else FA * FB) * nz * nE * 100)


def ordered(out, FA, FB, nz, nE, sym):
    """to (100 nz nE, pairs), first slope of A then of B."""
    P, at = [], 0
    for f in range(FA):
        k = FB - (f if sym else 0)
        P.append(out[at:at + nE * k * nz * 100].reshape(nE, k, 10, nz, 10).transpose(4, 2, 3, 0, 1).reshape(-1, k))
        at += nE * k * nz * 100
    return np.concatenate(P, 1)


def sums(A, B, w, z, nz, xy, sym, out=None):
    FA, FB, nE = A.shape[2], B.shape[2], xy.shape[1]
    o = room_for(FA, FB, nz, nE, sym)
    raw(A, B, w, z, nz, np.ascontiguousarray(xy), sym, o, np.zeros(1, np.int64), 0)
    return ordered(o, FA, FB, nz, nE, sym)


@njit(cache=False, nogil=True, fastmath=True)
def put(ptr, idx, val, I, out):
    """out (pairs, rows) = table times sums I (size, pairs)."""
    n = I.shape[1]
    y = np.empty(n)
    for r in range(len(ptr) - 1):
        for v in range(n):
            y[v] = 0.0
        for q in range(ptr[r], ptr[r + 1]):
            k, x = idx[q], val[q]
            for v in range(n):
                y[v] += x * I[k, v]
        for v in range(n):
            out[v, r] = y[v]


@njit(cache=False, nogil=True, fastmath=True)
def flow(J, nR, tr, sh, own, to, h, x, sR, idr, sO, gb, sP, idp, nO, R, V, r, film):
    """flow at the points of one room cell from all numbers x. J (n, 2, F, 10), slopes times h^order; own cell and place in it.
    sR, sO: first number of each field and direction; idr (3, 18), idp (64): places of the room's first cell; sh (n): from there to each point's own cell."""
    n = len(tr)
    U = np.empty((n, 3))
    f4 = 1 / h
    L = np.empty((3, 4, 4, 3))
    P = np.empty(3)
    for q in range(n):
        u = np.zeros(3)
        uo = np.zeros(3)
        for side in range(2):
            t = tr[q] if side == 0 else to[q]
            for d in range(3):
                for p in (1, 2, 3):
                    fast.spl(p, t[d], h, L[d, p])
            v = u if side == 0 else uo
            for f in range(nR if side == 0 else nO):
                S = J[q, side, f if side == 0 else nR + 1 + f]
                if S[0] == 0.0 and S[1] == 0.0 and S[2] == 0.0 and S[3] == 0.0:
                    continue
                for k in range(3):
                    i, j = (k + 1) % 3, (k + 2) % 3
                    d0, d1, d2 = (1 if k == 0 else 2), (1 if k == 1 else 2), (1 if k == 2 else 2)
                    N = g0 = g1 = g2 = 0.0
                    c = 0
                    base = sR[f, k] if side == 0 else sO[f, k]
                    for a in range(d0 + 1):
                        for b in range(d1 + 1):
                            s0 = s1 = 0.0
                            row = 0 if side == 0 else base + ((own[q, 0] + a) * gb[1] + own[q, 1] + b) * gb[2] + own[q, 2]
                            for g in range(d2 + 1):
                                y = x[base + idr[k, c] + sh[q]] if side == 0 else x[row + g]
                                c += 1
                                s0 += y * L[2, d2, g, 0]
                                s1 += y * L[2, d2, g, 1]
                            N += s0 * L[0, d0, a, 0] * L[1, d1, b, 0]
                            g0 += s0 * L[0, d0, a, 1] * L[1, d1, b, 0]
                            g1 += s0 * L[0, d0, a, 0] * L[1, d1, b, 1]
                            g2 += s1 * L[0, d0, a, 0] * L[1, d1, b, 0]
                    P[0], P[1], P[2] = S[1] * f4 * N + S[0] * g0, S[2] * f4 * N + S[0] * g1, S[3] * f4 * N + S[0] * g2
                    v[i] += P[j]
                    v[j] -= P[i]
        H = J[q, 0, nR]
        h0, h1, h2, h3 = H[0], H[1] * f4, H[2] * f4, H[3] * f4
        if h1 != 0.0 or h2 != 0.0 or h3 != 0.0:
            for d in range(3):
                fast.spl(3, tr[q, d], h, L[d, 3])
            g0 = g1 = g2 = 0.0
            c = 0
            for a in range(4):
                for b in range(4):
                    for d in range(4):
                        y = x[sP + idp[c] + sh[q]]
                        c += 1
                        g0 += y * L[0, 3, a, 1] * L[1, 3, b, 0] * L[2, 3, d, 0]
                        g1 += y * L[0, 3, a, 0] * L[1, 3, b, 1] * L[2, 3, d, 0]
                        g2 += y * L[0, 3, a, 0] * L[1, 3, b, 0] * L[2, 3, d, 1]
            u[0] += g1 * h3 - g2 * h2
            u[1] += g2 * h1 - g0 * h3
            u[2] += g0 * h2 - g1 * h1
        if h0 != 0.0:
            a0, a1, a2 = r[q, 0], r[q, 1], r[q, 2]
            s2 = .5 * (a0 * a0 + a1 * a1 + a2 * a2)
            l0 = .5 * (V[1] * a2 - V[2] * a1) - s2 * V[3]
            l1 = .5 * (V[2] * a0 - V[0] * a2) - s2 * V[4]
            l2 = .5 * (V[0] * a1 - V[1] * a0) - s2 * V[5]
            u[0] += h2 * l2 - h3 * l1 + h0 * (V[0] + V[4] * a2 - V[5] * a1)
            u[1] += h3 * l0 - h1 * l2 + h0 * (V[1] + V[5] * a0 - V[3] * a2)
            u[2] += h1 * l1 - h2 * l0 + h0 * (V[2] + V[3] * a1 - V[4] * a0)
        for i in range(3):
            U[q, i] = u[i] + R[i, 0] * uo[0] + R[i, 1] * uo[1] + R[i, 2] * uo[2]
    return U


@njit(cache=False, nogil=True, fastmath=True)
def pushsum(A, w, u, z, nz, xy):
    """old flow u (n2, m, 3) against the scalars and first slopes: out (F, 3, 4, nz, nE)."""
    n2, m, F, nE = A.shape[0], A.shape[1], A.shape[2], xy.shape[1]
    out = np.zeros((F, 3, 4, nz, nE))
    t = np.empty((F, 3, 4, nz))
    for q in range(n2):
        t[:] = 0.0
        for i in range(m):
            for f in range(F):
                for c in range(3):
                    for a in range(4):
                        y = A[q, i, f, a] * w[q, i] * u[q, i, c]
                        for n in range(nz):
                            t[f, c, a, n] += y
                            y *= z[i]
        for f in range(F):
            for c in range(3):
                for a in range(4):
                    for n in range(nz):
                        for e in range(nE):
                            out[f, c, a, n, e] += t[f, c, a, n] * xy[q, e]
    return out


class PushTable:
    """integral of u . curl(S p e_k) from pushsum."""

    def __init__(self, A):
        self.nz = max(m[2] for _, m in A) + 1
        n = max(max(m[:2]) for _, m in A) + 1
        self.xy = np.array([(a, b) for a in range(n) for b in range(n)])
        r, c, v = [], [], []
        for i, (k, m) in enumerate(A):
            for u, L in first(k, 0).items():
                for s, f in L:
                    for al, ca, mu in split(s):
                        w = fall(np.array([m]), mu)[0] * ca * f
                        if w:
                            e = np.array(m) - mu
                            r.append(i)
                            c.append(((u * 4 + JX[al]) * self.nz + e[2]) * len(self.xy) + e[0] * n + e[1])
                            v.append(w)
        self.T = sp.csr_matrix((v, (r, c)), (len(A), 12 * self.nz * len(self.xy)))


_tab = {}


def table(name):
    if name not in _tab:
        S = dict(E=EDGE, F=FILM, T=TURN)
        _tab[name] = PushTable(S[name]) if len(name) == 1 else Table(S[name[0]], S[name[1]])
    return _tab[name]


CR = edgemap()


# ---------------------------------------------------------------- the space with quicker factors
CLK = dict(scalars=0.0, sums=0.0, tables=0.0, maps=0.0, push=0.0, write=0.0)


class Space(lean.Space):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if self.quick():                                # the room's functions first, then the film, then the body's: rows before columns
            R, O = self.names()
            n = 0
            for f in R + ["p"] + O:
                self.start[f] = n
                n += self.m if f == "p" else 3 * (int(np.prod(self.gb)) if self.carried(f) else self.m)

    def scal(self, X, low=False):
        """the scalars at the points; low: values and first slopes only (reading a flow)."""
        b, D = self.body, self.D
        if hasattr(b, "mesh"):
            if not hasattr(self, "_e"):
                self._e = distq.edges(b.mesh[1])
            Y = (X - b.c) @ b.R
            near = b.dist(X)[0] < self.far              # beyond: the body's share is nought
            P = np.zeros((len(X), 20))
            P[:, 0] = 2 * D
            if near.any():
                P[near] = (distq.low if low else distq.surface)(Y[near], *b.mesh, *self._e)
        else:
            P = b.smooth(X)
        q = self.room.ball if self.room.round else None
        ball = np.zeros(4) if q is None else np.array([*q.c, q.a])
        return (scalars1 if low else scalars)(X, P, self.room.lo, self.room.hi, D, self.p, b.R, np.array(self.layers, float), self.gs, self.h, ball)

    def names(self):
        nl = len(self.layers)
        return ["a"] + ["w%d" % j for j in range(nl)], ["b%d_%d" % (j, k) for j in range(nl) for k in range(4)] + ["g_%d" % k for k in range(4)]

    def quick(self):
        return self.split and self.gs and self.nk == 4 and not self.near and "p" in self.fields and "a" in self.fields and not self.room.round and hasattr(self.body, "mesh")

    def fieldids(self, f, c, kb):
        o = self.carried(f)
        m = int(np.prod(self.gb)) if o else self.m
        return np.concatenate([self.start[f] + k * m + self.ids(kb if o else c, self.deg[k], o) for k in range(3)])

    def look(self, X, x):
        """flow at any points outside the body and inside the room, from the numbers x."""
        if len(X) > 30000:                              # memory
            return np.concatenate([self.look(q, x) for q in np.array_split(X, len(X) // 20000 + 1)])
        b, h = self.body, self.h
        J = self.scal(X, True)
        NR, NO = self.names()
        mr, mo, g = self.m, int(np.prod(self.gb)), self.g
        y = (X - self.o) / h
        k = np.clip(np.floor(y).astype(int), 0, self.nc - 1)
        kb, to = self.own(X)
        sR = np.array([[self.start[f] + i * mr for i in range(3)] for f in NR])
        sO = np.array([[self.start[f] + i * mo for i in range(3)] for f in NO])
        z = (0, 0, 0)
        more = 0.0
        if "h" in self.start and x[self.start["h"]]:
            q = J[:, 0, len(NR)]
            more = x[self.start["h"]] * b.swirl(X, (q[:, 0], q[:, 1:4] / h), False)[0]
        return more + flow(J, len(NR), y - k, (k[:, 0] * g[1] + k[:, 1]) * g[2] + k[:, 2], kb, to, h, np.asarray(x), sR, np.array([self.ids(z, self.deg[i]) for i in range(3)]),
                    sO, self.gb, self.start["p"], self.ids(z, (3, 3, 3)), len(NO), b.R, x[-6:], X - b.c, True)

    def pulled(self, X, x, Y, body, V):
        """the flow x of this place with the solid now at `body` and moving with V, at points outside it.
        The whole old flow is read at M(x) = x - H(x) (way of the solid's matter so far), A -> (grad M)^T A(M), so speeds -> adj(grad M) u(M):
        volume kept, solid and walls fitted, nothing large is ever split from what cancels it. Where the solid's speed changed on the
        way, the old flow is first given the solved answer Y (numbers per unit motion) to that change, at its own place."""
        if len(X) > 30000:
            return np.concatenate([self.pulled(q, x, Y, body, V) for q in np.array_split(X, len(X) // 20000 + 1)])
        Q = self.body.R @ body.R.T                      # directions now -> then
        U = np.concatenate([Q @ V[:3], Q @ V[3:]])
        y = np.concatenate([x[:-6] + Y @ (U - x[-6:]), U])
        M, G = X.copy(), None
        near = np.nonzero(body.dist(X)[0] < self.far)[0]
        if len(near):
            S = copy.copy(self)
            S.body = body
            Z = X[near]
            q = S.scal(Z, True)[:, 0, len(self.names()[0])]
            H, H1 = q[:, 0], q[:, 1:4] / self.h
            d = Z - (self.body.c + (Z - body.c) @ Q.T)  # way of the solid's matter
            M[near] = Z - H[:, None] * d
            J = np.eye(3) - H[:, None, None] * (np.eye(3) - Q) - d[:, :, None] * H1[:, None, :]
            G = np.stack([np.cross(J[:, 1], J[:, 2]), np.cross(J[:, 2], J[:, 0]), np.cross(J[:, 0], J[:, 1])], 2)
        v = self.velocity(None, M, y)
        if G is not None:
            v[near] = np.einsum("nij,nj->ni", G, v[near])
        return v

    def lifted(self, X, x, body, V):
        """control only (false near walls: R7ATR): the flow x of this place with the solid now at `body` and moving with V, at points outside it: V through its lift at the new
        place, and the rest of the old potential read at M(x) = x - H(x) (way of the solid's matter so far), A -> (grad M)^T A(M), so
        speeds -> adj(grad M) u(M). Keeps volume, fits solid and walls; the old numbers are only ever read at their own place."""
        if len(X) > 30000:
            return np.concatenate([self.lifted(q, x, body, V) for q in np.array_split(X, len(X) // 20000 + 1)])
        y = x.copy()
        y[-6:] = 0.0
        M, u, G = X.copy(), np.zeros(X.shape), None
        near = np.nonzero(body.dist(X)[0] < self.far)[0]
        if len(near):
            S = copy.copy(self)
            S.body = body
            Z = X[near]
            q = S.scal(Z, True)[:, 0, len(self.names()[0])]
            H, H1 = q[:, 0], q[:, 1:4] / self.h
            r = Z - body.c
            Q = self.body.R @ body.R.T                  # new directions -> old
            d = Z - (self.body.c + r @ Q.T)             # way of the solid's matter
            M[near] = Z - H[:, None] * d
            J = np.eye(3) - H[:, None, None] * (np.eye(3) - Q) - d[:, :, None] * H1[:, None, :]
            G = np.stack([np.cross(J[:, 1], J[:, 2]), np.cross(J[:, 2], J[:, 0]), np.cross(J[:, 0], J[:, 1])], 2)
            w = V[3:]
            L = 0.5 * np.cross(V[:3], r) - 0.5 * (r * r).sum(1)[:, None] * w
            u[near] = np.cross(H1, L) + H[:, None] * (V[:3] + np.cross(w, r))
        f = ~self.body.inside(M)
        v = np.zeros(X.shape)
        if f.any():
            v[f] = self.look(M[f], y)
        if G is not None:
            v[near] = np.einsum("nij,nj->ni", G, v[near])
        return u + v

    def velocity(self, c, X, x):
        i = self.body.inside(X)
        V = x[-6:]
        out = V[:3] + np.cross(V[3:], X - self.body.c)
        if not i.all():
            out[~i] = self.look(X[~i], x)
        return out


def powers(t, xy):
    n = int(xy.max()) + 1
    P = t[:, :, None] ** np.arange(n)
    return P[:, 0, xy[:, 0]] * P[:, 1, xy[:, 1]]


def local(S, c, X, w, uo=None):
    """lean.local for points in columns along z."""
    if not S.quick():
        return lean.local(S, c, X, w, uo)
    d = np.nonzero(np.any(X[1:, :2] != X[:-1, :2], 1))[0]
    X2 = X[np.r_[0, d + 1], :2] if len(d) else X[:1, :2]
    cut = np.r_[0, d + 1, len(X)] if len(d) else np.array([0, len(X)])
    count = np.diff(cut)
    b, h, R = S.body, S.h, S.body.R
    level = np.abs(R - np.eye(3)).max() < 1e-14
    k2 = S.own(np.column_stack([X2, np.zeros(len(X2))]))[0][:, :2]
    parts = []
    # columns of one kind: the same own cell across and the same places along z
    col = {}
    for i, a in enumerate(cut[:-1]):
        z = X[a:a + count[i], 2]
        col.setdefault((k2[i, 0], k2[i, 1], len(z), z[0], z[-1], z[len(z) // 2]), []).append(i)
    nl = len(S.layers)
    NR, NO = S.names()
    farthest = S.far
    for key, L in col.items():
        a0 = cut[L[0]]
        zz = X[a0:a0 + key[2], 2]
        kz = S.own(np.column_stack([np.repeat(X2[L[:1]], len(zz), 0), zz]))[0]
        ix = cut[L][:, None] + np.arange(key[2])
        if len(L) * key[2] and not np.array_equal(X[ix, 2], np.repeat(zz[None], len(L), 0)):
            return lean.local(S, c, X, w, uo)
        for k in np.unique(kz[:, 2]):
            s = kz[:, 2] == k
            I = ix[:, s]
            kb = np.array([key[0], key[1], k])
            Y = X[I]
            n2, m = I.shape
            t0 = time.perf_counter()
            J = S.scal(Y.reshape(-1, 3)).reshape(n2, m, 2, -1, 10)
            t1 = time.perf_counter()
            CLK["scalars"] += t1 - t0
            on = lambda q: np.any(J[:, :, 0, q, 0])
            fr = [f for f in range(1 + nl) if on(f)]
            fo = [f for f in range(4 * nl + 4) if on(2 + nl + f)]
            body = on(1 + nl)
            W = w[I]
            tr = (Y[:, 0] - S.o) / h - np.array(c) - .5
            to = (Y[:, 0] - b.c) @ R / h + S.half - kb - .5
            zr, zo = (Y[0, :, 2] - S.o[2]) / h - c[2] - .5, (Y[0, :, 2] - b.c[2]) / h + S.half[2] - kb[2] - .5
            # own place = R^T (room place) + s
            s0 = (S.o + (np.array(c) + .5) * h - b.c) @ R / h + S.half - kb - .5
            Jr, Jo, Jh, Jx = J[:, :, 0][:, :, fr], J[:, :, 1][:, :, [2 + nl + f for f in fo]], J[:, :, 0][:, :, [1 + nl]], J[:, :, 0][:, :, [2 + nl + f for f in fo]]
            fam = [("E", Jr, tr, zr, CR, 54)]
            ids = [np.concatenate([S.fieldids(NR[f], c, None) for f in fr])] if fr else [np.zeros(0, int)]
            if fo:
                ids.append(np.concatenate([S.fieldids(NO[f], None, kb) for f in fo]))
                fam.append(("E" if level else "T", Jx, tr, zr, edgemap(s0) if level else turnmap(R, s0), 54))
            if body:
                ids.append(np.concatenate([S.start["p"] + S.ids(c, (3, 3, 3)), S.nf + np.arange(6)]))
                fam.append(("F", Jh, tr, zr, filmmap(h, S.o + (np.array(c) + .5) * h - b.c), 70))
            st = np.cumsum([0] + [len(q) for q in ids])
            n = st[-1]
            KK, MM = np.zeros((n, n)), np.zeros((n, n))
            for i in range(len(fam)):
                for j in range(i, len(fam)):
                    A, B = fam[i], fam[j]
                    if not A[1].shape[2] or not B[1].shape[2]:
                        continue
                    sym = i == j
                    own = sym and i == 1 and fo
                    if own:                             # the body's own functions among themselves: in its own axes
                        A = B = ("E", Jo, to, zo, CR, 54)
                    T = table(A[0] + B[0])
                    t2 = time.perf_counter()
                    FA, FB = A[1].shape[2], B[1].shape[2]
                    Q = sums(np.ascontiguousarray(A[1]), np.ascontiguousarray(B[1]), W, A[3], T.nz, powers(A[2], T.xy), sym)
                    t3 = time.perf_counter()
                    CLK["sums"] += t3 - t2
                    for (ptr, idx, val), Z, sc in ((T.K, KK, h ** -4), (T.M, MM, h ** -2)):
                        t4 = time.perf_counter()
                        P = np.empty((Q.shape[1], len(ptr) - 1))
                        put(ptr, idx, val, Q, P)
                        t5 = time.perf_counter()
                        CLK["tables"] += t5 - t4
                        P = np.matmul(np.matmul(A[4].T, P.reshape(-1, T.nA, T.nB)), B[4]) * sc
                        na, nb = A[5], B[5]
                        if sym:
                            q = 0
                            for f in range(FA):
                                for g in range(f, FB):
                                    Z[st[i] + f * na:st[i] + (f + 1) * na, st[j] + g * nb:st[j] + (g + 1) * nb] = P[q]
                                    if g > f:
                                        Z[st[i] + g * na:st[i] + (g + 1) * na, st[j] + f * nb:st[j] + (f + 1) * nb] = P[q].T
                                    q += 1
                        else:
                            P = P.reshape(FA, FB, na, nb).transpose(0, 2, 1, 3).reshape(FA * na, FB * nb)
                            Z[st[i]:st[i + 1], st[j]:st[j + 1]] = P
                            Z[st[j]:st[j + 1], st[i]:st[i + 1]] = P.T
                        CLK["maps"] += time.perf_counter() - t5
            r = None
            if uo is not None:
                t6 = time.perf_counter()
                r = np.zeros(n)
                for i, A in enumerate(fam):
                    if A[1].shape[2]:
                        T = table(A[0])
                        q = pushsum(np.ascontiguousarray(A[1]), W, uo[I], A[3], T.nz, powers(A[2], T.xy))
                        r[st[i]:st[i + 1]] = ((T.T @ q.reshape(len(q), -1).T).T @ A[4]).ravel() / h
                CLK["push"] += time.perf_counter() - t6
            parts.append([np.concatenate(ids), KK, MM, r])
    del farthest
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


# ---------------------------------------------------------------- writing: the pattern first, then the numbers
@njit(cache=False, nogil=True)
def unions(ptr, blk, cp, cols, n):
    """sorted columns met by each set of blocks."""
    mark = np.full(n, -1)
    out, op = np.empty(1 << 20, np.int32), np.zeros(len(ptr), np.int64)
    t = np.empty(n, np.int32)
    for s in range(len(ptr) - 1):
        c = 0
        for q in range(ptr[s], ptr[s + 1]):
            for k in range(cp[blk[q]], cp[blk[q] + 1]):
                if mark[cols[k]] != s:
                    mark[cols[k]] = s
                    t[c] = cols[k]
                    c += 1
        while op[s] + c > len(out):
            o = np.empty(2 * len(out), np.int32)
            o[:op[s]] = out[:op[s]]
            out = o
        out[op[s]:op[s] + c] = np.sort(t[:c])
        op[s + 1] = op[s] + c
    return op, out[:op[-1]]


@njit(cache=False, nogil=True)
def fillpat(rowset, op, cols, n):
    ptr = np.zeros(n + 1, np.int64)
    first = np.zeros(n, np.int64)
    for i in range(n):
        s = rowset[i]
        if s >= 0:
            k = np.searchsorted(cols[op[s]:op[s + 1]], i)
            first[i] = op[s] + k
            ptr[i + 1] = op[s + 1] - first[i]
    ptr = np.cumsum(ptr)
    ix = np.empty(ptr[-1], np.int32)
    for i in range(n):
        ix[ptr[i]:ptr[i + 1]] = cols[first[i]:first[i] + ptr[i + 1] - ptr[i]]
    return ptr, ix


@njit(cache=False, nogil=True)
def scatter(ptr, ix, r, c, K, M, vk, vm, pos):
    for a in range(len(r)):
        i = r[a]
        for q in range(ptr[i], ptr[i + 1]):
            pos[ix[q]] = q
        for b in range(len(c)):
            if c[b] >= i:
                q = pos[c[b]]
                vk[q] += K[a, b]
                vm[q] += M[a, b]


class Writer:
    def __init__(self, blocks, n):
        """blocks: list of (row numbers, column numbers)."""
        rows = np.concatenate([r for r, _ in blocks])
        num = np.repeat(np.arange(len(blocks)), [len(r) for r, _ in blocks])
        o = np.argsort(rows, kind="stable")
        rows, num = rows[o], num[o]
        cut = np.r_[0, np.nonzero(np.diff(rows))[0] + 1, len(rows)]
        sets, rowset, ptr, blk = {}, np.full(n, -1), [0], []
        for a, b in zip(cut[:-1], cut[1:]):
            key = num[a:b].tobytes()
            if key not in sets:
                sets[key] = len(sets)
                blk.append(num[a:b])
                ptr.append(ptr[-1] + b - a)
            rowset[rows[a]] = sets[key]
        cp = np.r_[0, np.cumsum([len(c) for _, c in blocks])]
        op, cols = unions(np.array(ptr), np.concatenate(blk), cp, np.concatenate([c for _, c in blocks]), n)
        self.ptr, self.ix = fillpat(rowset, op, cols, n)
        self.K, self.M, self.pos, self.n = np.zeros(len(self.ix)), np.zeros(len(self.ix)), np.zeros(n, np.int64), n

    def add(self, r, c, K, M):
        scatter(self.ptr, self.ix, r, c, K, M, self.K, self.M, self.pos)

    def done(self):
        return [sp.csr_matrix((v, self.ix, self.ptr), (self.n, self.n)) for v in (self.K, self.M)]


def holecolumn(S, c, X, w, uo):
    """products of the hole's one function with every function (rubbing, motion energy) and with the old flow: 3 x n."""
    S = copy.copy(S)                                    # it keeps scratch
    out, h = np.zeros((3, S.n)), S.start["h"]
    r2 = np.sqrt(2.0)
    Q6 = lean.turn(S.body.R)
    for g in S.groups(X):
        for a in range(0, len(g), 1000):
            o = g[a:a + 1000]
            x, v = X[o], w[o]
            (A, Z), film, H, ids = S.fieldlists(c, x)
            if not np.any(H[0]):
                continue
            U, D = S.body.swirl(x, H)
            two = lambda G: np.stack([r2 * G[:, 0, 0], r2 * G[:, 1, 1], r2 * G[:, 2, 2], G[:, 1, 2] + G[:, 2, 1], G[:, 2, 0] + G[:, 0, 2], G[:, 0, 1] + G[:, 1, 0]], 1)
            b, u, one = (two(D) * v[:, None]).ravel(), (U * v[:, None]).ravel(), np.ones(len(x))
            B, C = fast.rows((x - S.o) / S.h - np.array(c), S.h, *A, film, H[1], H[2], one, 0)
            i = np.concatenate(ids[0])
            np.add.at(out[0], i, b @ B.reshape(-1, B.shape[2]))
            np.add.at(out[1], i, u @ C.reshape(-1, C.shape[2]))
            if len(Z[0]):
                B, C = fast.rows(S.own(x)[1], S.h, *Z, False, H[1], H[2], one, 0)
                i = np.concatenate(ids[1])
                np.add.at(out[0], i, b @ np.matmul(Q6, B).reshape(-1, B.shape[2]))
                np.add.at(out[1], i, u @ np.matmul(S.body.R, C).reshape(-1, C.shape[2]))
            V, G = S.rigid(x, H)
            out[0, S.nf:] += b @ np.stack([r2 * G[0, 0], r2 * G[1, 1], r2 * G[2, 2], G[1, 2] + G[2, 1], G[2, 0] + G[0, 2], G[0, 1] + G[1, 0]], 1).reshape(-1, 6)
            out[1, S.nf:] += u @ V.transpose(1, 0, 2).reshape(-1, 6)
            out[0, h] += b @ two(D).ravel()
            out[1, h] += u @ U.ravel()
            if uo is not None:
                out[2, h] += u @ uo[o].ravel()
    return out


def columns(S, X, w, uo):
    """groups of points of one cell: (own cell, numbers of the points (n2, m)); None if they do not stand in columns."""
    d = np.nonzero(np.any(X[1:, :2] != X[:-1, :2], 1))[0]
    cut = np.r_[0, d + 1, len(X)]
    top, count = X[cut[:-1]], np.diff(cut)
    k2 = S.own(top)[0]
    col = {}
    for i, a in enumerate(cut[:-1]):
        z = X[a:a + count[i], 2]
        col.setdefault((k2[i, 0], k2[i, 1], len(z), z[0], z[-1], z[len(z) // 2]), []).append(a)
    out = []
    for key, L in col.items():
        L = np.array(L)
        L = L[np.lexsort((X[L, 1], np.round(X[L, 0], 13)))]
        ix = L[:, None] + np.arange(key[2])
        if (X[ix, 2] != X[ix[:1], 2]).any():
            return None
        kz = S.own(X[ix[0]])[0][:, 2]
        for k in np.unique(kz):
            out.append(((int(key[0]), int(key[1]), int(k)), ix[:, kz == k]))
    return out


class March(lean.March):
    def __init__(self, *a, thin=False, one=False, workers=1, **k):
        super().__init__(*a, **k)
        self.pool = ThreadPoolExecutor(workers)
        self.cacheq = {}
        self.one = one                                  # one lattice for all, carried by the (level) body; a knot at its centre
        quad.THIN = min(self.shells) / 2 if thin else 0.0
        quad.SLIM = 4 if thin is True else int(thin)

    def step(self, body, dt, V=None, F=None):
        if self.one:
            self.arg["off"] = tuple(1 - (body.c - self.room.lo) / self.h % 1)
            self.cacheq = {}
        return super().step(body, dt, V, F)

    def blockof(self, name, Q, CA, CB, sym, na, nb):
        """from sums to the block of the functions: K and M."""
        T, h = table(name), self.h
        t = time.perf_counter()
        Q = np.ascontiguousarray(ordered(Q, na, nb, T.nz, len(T.xy), sym))
        CLK["order"] = CLK.get("order", 0) + time.perf_counter() - t
        res = []
        for (ptr, idx, val), sc in ((T.K, h ** -4), (T.M, h ** -2)):
            t0 = time.perf_counter()
            P = np.empty((Q.shape[1], len(ptr) - 1))
            put(ptr, idx, val, Q, P)
            t1 = time.perf_counter()
            CLK["tables"] += t1 - t0
            P = np.matmul(np.matmul(CA.T, P.reshape(-1, T.nA, T.nB)), CB) * sc
            a, b = CA.shape[1], CB.shape[1]
            if sym:
                Z = np.zeros((na * a, nb * b))
                q = 0
                for f in range(na):
                    for g in range(f, nb):
                        Z[f * a:f * a + a, g * b:g * b + b] = P[q]
                        q += 1
            else:
                Z = P.reshape(na, nb, a, b).transpose(0, 2, 1, 3).reshape(na * a, nb * b)
            res.append(np.ascontiguousarray(Z))
            CLK["maps"] += time.perf_counter() - t1
        return res

    def assemble(self, new, old=None, xold=None):
        if not new.quick() or not quad.upright([new.body, *([old.body] if old is not None else [])]):       # points not in columns: the old order of sums
            return super().assemble(new, old, xold)
        S, h, b = new, self.h, new.body
        R = b.R
        level = np.abs(R - np.eye(3)).max() < 1e-14
        nl = len(S.layers)
        NR, NO = S.names()
        nR, nO = len(NR), len(NO)
        rhs, nbd = np.zeros(S.n), np.zeros(6)
        sq = vol = volb = 0.0
        npt = 0
        far, G = [], {}
        holes = []
        clk = time.perf_counter
        t = clk()
        def oldflow(c, X, inb):
            t1 = clk()
            if old is None:
                uo = None
            elif not self.one:
                uo = self.ask(X, inb, old, xold)
            else:                                       # the old lattice stood elsewhere: its own cells
                uo = np.empty(X.shape)
                ko = np.clip(np.floor((X - old.o) / h).astype(int), 0, old.nc - 1)
                for k in np.unique(ko, axis=0):
                    i = np.nonzero((ko == k).all(1))[0]
                    uo[i] = old.velocity(tuple(int(v) for v in k), X[i], xold)
            CLK["old"] = CLK.get("old", 0) + clk() - t1
            return uo
        if old is not None:
            old.scal(old.room.lo + .0137 * (old.room.hi - old.room.lo)[None])   # tables made before the threads start
        S.scal(S.room.lo + .0137 * (S.room.hi - S.room.lo)[None])
        items = [(q, self.pool.submit(oldflow, q[0], q[1], np.zeros(len(q[1]), bool) if q[3] is None else q[3]) if self.one or not q[4] or self.carry != "stand" else None)
                 for q in self.points(new, None if self.carry == "way" else old)]
        stray = np.zeros(1)
        for (c, X, w, inb, away), late in items:
            CLK["points"] = CLK.get("points", 0) + clk() - t
            if away and not self.one:
                if inb is not None:
                    npt += len(X)
                    ids, K, M, _ = local(S, c, X, w)
                    if len(ids) == 54 and abs(w.sum() - h ** 3) < 1e-12 * h ** 3:
                        K, M = self.openq = getattr(self, "openq", (K, M))
                    self.cacheq[c] = (ids, K, M, w.sum(), X, w)
                ids, K, M, v = self.cacheq[c][:4]
                vol += v
                far.append(c)
                if old is not None and self.carry != "stand":
                    uo, off = late.result()
                    stray = stray + w @ off
                    sq += w @ (uo ** 2).sum(1)
                    i2, r2 = self.pushfar(S, c, X, w, uo)
                    rhs[i2] += r2
                elif old is not None:
                    r = M @ xold[ids]
                    rhs[ids] += r
                    sq += xold[ids] @ r
                t = clk()
                continue
            npt += len(X)
            uo = late.result()
            f = ~inb
            if uo is not None and not self.one:
                uo, off = uo
                stray = stray + (w * f) @ off
            if uo is not None and inb.any():
                a = uo[inb] * w[inb][:, None]
                nbd += np.concatenate([a.sum(0), np.cross(X[inb] - b.c, a).sum(0)])
            volb += w[inb].sum()
            X, w = X[f], w[f]
            vol += w.sum()
            if len(X):
                if uo is not None:
                    uo = uo[f]
                    sq += w @ (uo ** 2).sum(1)
                if "h" in S.start:
                    holes.append(self.pool.submit(holecolumn, S, c, X, w, uo))
                q = columns(S, X, w, uo)
                if q is None:
                    raise ValueError("points not in columns")
                for kb, ix in q:
                    G.setdefault(kb, []).append((c, X[ix], w[ix], None if uo is None else uo[ix]))
            t = clk()
        CLK["points"] = CLK.get("points", 0) + clk() - t
        # which blocks there are
        t = clk()
        zone = {}
        idR = lambda c: np.concatenate([S.fieldids(f, c, None) for f in NR])
        idH = lambda c: np.concatenate([S.start["p"] + S.ids(c, (3, 3, 3)), S.nf + np.arange(6)])
        idO = lambda k: np.concatenate([S.fieldids(f, None, np.array(k)) for f in NO])
        near = sorted({g[0] for L in G.values() for g in L})
        gate = {}
        for kb, L in G.items():                         # does the group feel the body at all?
            for c, X, _, _ in L:
                gate[kb, c] = gate.get((kb, c), False) or bool((b.dist(X.reshape(-1, 3))[0] < S.far).any())
        IR, IH = {c: idR(c) for c in near}, {c: idH(c) for c in near}
        IO = {kb: idO(kb) for kb, L in G.items() if any(gate[kb, g[0]] for g in L)}
        felt = {c for (kb, c), v in gate.items() if v}
        blocks = [(self.cacheq[c][0],) * 2 for c in far] + [(IR[c],) * 2 for c in near] + [(IR[c], IH[c]) for c in felt] + [(IH[c],) * 2 for c in felt]
        blocks += [(i, i) for i in IO.values()] + [(IR[c], IO[kb]) for (kb, c), v in gate.items() if v]
        # the film and the rigid part come on both sides of the body's functions: cut in two
        blocks += [(IH[c][:64], IO[kb]) for (kb, c), v in gate.items() if v] + [(IO[kb], IH[c][64:]) for (kb, c), v in gate.items() if v]
        W = Writer(blocks, S.n)
        CLK["pattern"] = CLK.get("pattern", 0) + clk() - t

        lock = threading.Lock()

        def add(r, c, K, M):
            K, M = np.ascontiguousarray(K), np.ascontiguousarray(M)
            with lock:
                t = clk()
                W.add(r, c, K, M)
                CLK["write"] += clk() - t
        for c in far:
            ids, K, M, _ = self.cacheq[c][:4]
            add(ids, ids, K, M)
        room = {c: [None, None, None] for c in near}
        push = {c: [None, None] for c in near}
        CF = {c: filmmap(h, S.o + (np.array(c) + .5) * h - b.c) for c in near}

        def summed(Q, name, A, B, w, z, xy, sym):
            T = table(name)
            t = clk()
            if Q is None:
                Q = room_for(A.shape[2], B.shape[2], T.nz, len(T.xy), sym)
            raw(A, B, w, z, T.nz, C_(powers(xy, T.xy)), sym, Q, *lined(xy, T))
            CLK["sums"] += clk() - t
            return Q

        def pushed(p, name, A, w, u, z, xy):
            T = table(name)
            t = clk()
            q = pushsum(A, w, u, z, T.nz, powers(xy, T.xy))
            CLK["push"] += clk() - t
            return q if p is None else p + q

        def pushout(p, name, C, ids):
            v = ((table(name).T @ p.reshape(len(p), -1).T).T @ C).ravel() / h
            with lock:
                rhs[ids] += v
        C_ = np.ascontiguousarray
        for q in ("EE", "EF", "FF", "E", "F") + (() if level else ("ET", "TF")):
            table(q)

        def work(kb, L):
            kb_ = np.array(kb)
            QO = pO = None
            by = {}
            for g in L:
                by.setdefault(g[0], []).append(g)
            for c, gs in by.items():
                on = gate[kb, c]
                QX = QF = None
                r, p = [None] * 3, [None] * 2
                for _, Y, w, uo in gs:
                    n2, m = w.shape
                    w = C_(w)
                    t = clk()
                    J = S.scal(Y.reshape(-1, 3)).reshape(n2, m, 2, -1, 10)
                    CLK["scalars"] += clk() - t
                    tr = (Y[:, 0] - S.o) / h - np.array(c) - .5
                    zr = (Y[0, :, 2] - S.o[2]) / h - c[2] - .5
                    JR = C_(J[:, :, 0, :1 + nl])
                    r[0] = summed(r[0], "EE", JR, JR, w, zr, tr, True)
                    if uo is not None:
                        uo = C_(uo)
                        p[0] = pushed(p[0], "E", JR, w, uo, zr, tr)
                    if on:
                        to = (Y[:, 0] - b.c) @ R / h + S.half - kb_ - .5
                        zo = (Y[0, :, 2] - b.c[2]) / h + S.half[2] - kb_[2] - .5
                        JH, JX, JO = C_(J[:, :, 0, 1 + nl:2 + nl]), C_(J[:, :, 0, 2 + nl:]), C_(J[:, :, 1, 2 + nl:])
                        r[1] = summed(r[1], "EF", JR, JH, w, zr, tr, False)
                        r[2] = summed(r[2], "FF", JH, JH, w, zr, tr, True)
                        QO = summed(QO, "EE", JO, JO, w, zo, to, True)
                        QX = summed(QX, "EE" if level else "ET", JR, JX, w, zr, tr, False)
                        QF = summed(QF, "EF" if level else "TF", JX, JH, w, zr, tr, False)
                        if uo is not None:
                            p[1] = pushed(p[1], "F", JH, w, uo, zr, tr)
                            pO = pushed(pO, "E", JO, w, uo @ R, zo, to)
                with lock:
                    for new_, all_ in ((r, room[c]), (p, push[c])):
                        for i, q in enumerate(new_):
                            if q is not None:
                                all_[i] = q if all_[i] is None else all_[i] + q
                if on:
                    s0 = (S.o + (np.array(c) + .5) * h - b.c) @ R / h + S.half - kb_ - .5
                    CX = edgemap(s0) if level else turnmap(R, s0)
                    add(IR[c], IO[kb], *self.blockof("EE" if level else "ET", QX, CR, CX, False, nR, nO))
                    K, M = self.blockof("EF" if level else "TF", QF, CX, CF[c], False, nO, 1)
                    add(IH[c][:64], IO[kb], K[:, :64].T, M[:, :64].T)
                    add(IO[kb], IH[c][64:], K[:, 64:], M[:, 64:])
            if QO is not None:
                add(IO[kb], IO[kb], *self.blockof("EE", QO, CR, CR, True, nO, nO))
                if pO is not None:
                    pushout(pO, "E", CR, IO[kb])
        list(self.pool.map(lambda q: work(*q), list(G.items())))

        def last(c):
            r, p = room[c], push[c]
            add(IR[c], IR[c], *self.blockof("EE", r[0], CR, CR, True, nR, nR))
            if p[0] is not None:
                pushout(p[0], "E", CR, IR[c])
            if r[1] is not None:
                add(IR[c], IH[c], *self.blockof("EF", r[1], CR, CF[c], False, nR, 1))
                add(IH[c], IH[c], *self.blockof("FF", r[2], CF[c], CF[c], True, 1, 1))
                if p[1] is not None:
                    pushout(p[1], "F", CF[c], IH[c])
        list(self.pool.map(last, near))
        K, M = W.done()
        if "h" in S.start:
            q = sum(v.result() for v in holes)
            i, hh = np.arange(S.n), S.start["h"]
            rhs[hh] += q[2, hh]
            at = (np.minimum(i, hh), np.maximum(i, hh))
            K, M = (sp.csr_matrix(A + sp.csr_matrix((v, at), (S.n, S.n))) for A, v in ((K, q[0]), (M, q[1])))
        J = b.inertia()
        MB = np.zeros((6, 6))
        MB[:3, :3] = np.eye(3) * b.vol
        MB[3:, 3:] = np.trace(J) * np.eye(3) - J
        self.info.update(points=npt, volume=vol, volume_body=volb, stray=float(stray[0]))
        self.tally = stray[1:]
        return K, M, rhs, MB, nbd, sq

    least = 1e-14

    def solve(self, new, A, B):
        """free part for right sides B (n, k), rigid part prescribed by the caller; A upper csr."""
        nf = new.nf
        d = A.diagonal()[:nf]
        kind = np.zeros(nf)
        edge = sorted(new.start.values()) + [nf]
        for u, v in zip(edge[:-1], edge[1:]):
            kind[u:v] = d[u:v].max(initial=0)
        use = np.nonzero(d > self.least * kind)[0]      # below: far under the ridge, and under the roundoff of the sums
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


def use():
    """from here on every space made by lean.March.step is the quick one."""
    lean.Space = Space
    return March
