"""Smooth distance to a closed surface of triangles: d^2 = (integral of 1/r^3) / (3 x integral of 1/r^5) over it. Beside a flat wall it is the
true distance; far off, or round a thin body, it grows like the true way (r / root 3; beside a rod r / root 2). Integral of 1/r^3 over a triangle = solid angle / height;
that of 1/r^5 = its slope along the triangle's normal / (-3 x height), written without small divisors.
Exact beside a flat wall, slope 1 there, no bend anywhere outside, and near an edge or a corner its slope turns at every scale.
Everything is carried as a Taylor polynomial of degree 3 in the point: 20 numbers (monomials below)."""
import math

import numpy as np
from numba import njit, prange

MONO = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2),
        (3, 0, 0), (2, 1, 0), (2, 0, 1), (1, 2, 0), (1, 1, 1), (1, 0, 2), (0, 3, 0), (0, 2, 1), (0, 1, 2), (0, 0, 3)]
_ix = {m: i for i, m in enumerate(MONO)}
_p = [(i, j, _ix[tuple(a + b for a, b in zip(u, v))]) for i, u in enumerate(MONO) for j, v in enumerate(MONO) if sum(u) + sum(v) <= 3]
PI, PJ, PK = (np.array(v) for v in zip(*_p))


@njit(cache=False)
def mul(a, b, o):
    o[:] = 0.0
    for q in range(len(PI)):
        o[PK[q]] += a[PI[q]] * b[PJ[q]]


@njit(cache=False)
def comp(a, f0, f1, f2, f3, o, u, v):
    """o = f(a), from the slopes of f at a[0]."""
    a0 = a[0]
    a[0] = 0.0
    mul(a, a, u)
    mul(u, a, v)
    for i in range(20):
        o[i] = f1 * a[i] + f2 / 2 * u[i] + f3 / 6 * v[i]
    o[0] = f0
    a[0] = a0


@njit(cache=False)
def corner(x, v, o):
    """Taylor numbers of |x - v|."""
    p, q, r = x[0] - v[0], x[1] - v[1], x[2] - v[2]
    s = np.zeros(20)
    s[0], s[1], s[2], s[3], s[4], s[7], s[9] = p * p + q * q + r * r, 2 * p, 2 * q, 2 * r, 1.0, 1.0, 1.0
    R = math.sqrt(s[0])
    comp(s, R, .5 / R, -.25 / R ** 3, .375 / R ** 5, o, np.empty(20), np.empty(20))


@njit(cache=False)
def atanc(t):
    """atan(t) / t and three slopes, small t."""
    a = b = c = d = 0.0
    for k in range(24, -1, -1):
        w = (-1.0) ** k / (2 * k + 1)
        n = 2 * k
        a += w * t ** n
        if k:
            b += w * n * t ** (n - 1)
            c += w * n * (n - 1) * t ** (n - 2)
        if k > 1:
            d += w * n * (n - 1) * (n - 2) * t ** (n - 3)
    return a, b, c, d


@njit(cache=False)
def bslope(u):
    """b(u) = atanc'(t) / t, u = t^2, and three slopes, small u."""
    a = b = c = d = 0.0
    for k in range(24, 0, -1):
        w = (-1.0) ** k * 2 * k / (2 * k + 1)
        n = k - 1
        a += w * u ** n
        if n:
            b += w * n * u ** (n - 1)
        if n > 1:
            c += w * n * (n - 1) * u ** (n - 2)
        if n > 2:
            d += w * n * (n - 1) * (n - 2) * u ** (n - 3)
    return a, b, c, d


@njit(parallel=True, cache=False)
def surface(X, V, F):
    """d as Taylor numbers (n, 20) at the points X. V: corners, F: triangles."""
    n = len(X)
    out = np.empty((n, 20))
    N = np.empty((len(F), 4))
    for f in range(len(F)):
        a, b = V[F[f, 1]] - V[F[f, 0]], V[F[f, 2]] - V[F[f, 0]]
        c = np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
        m = math.sqrt((c * c).sum())
        N[f, :3], N[f, 3] = c / m, m
    for q in prange(n):
        x = X[q]
        r = np.empty((len(V), 20))
        for i in range(len(V)):
            corner(x, V[i], r[i])
        W, Z = np.zeros(20), np.zeros(20)               # integrals of 1/r^3 and 1/r^5
        ri = np.empty((len(V), 20))
        w1, w2, w3, E, QJ, HJ, FJ = np.empty(20), np.empty(20), np.empty(20), np.empty(20), np.empty(20), np.empty(20), np.empty(20)
        for i in range(len(V)):
            R = r[i, 0]
            comp(r[i], 1 / R, -1 / R ** 2, 2 / R ** 3, -6 / R ** 4, ri[i], w1, w2)
        D, s, o, u, v = np.empty(20), np.empty(20), np.empty(20), np.empty(20), np.empty(20)
        for f in range(len(F)):
            D[:] = 0.0
            E[:] = 0.0
            for e in range(3):
                i, j, k = F[f, e], F[f, (e + 1) % 3], F[f, (e + 2) % 3]
                if e == 0:
                    mul(r[i], r[j], s)
                else:
                    s[:] = 0.0
                for d in range(3):                      # dot of the two ways to the corners
                    p, w = x[d] - V[i, d], x[d] - V[j, d]
                    s[0] += p * w
                    s[1 + d] += p + w
                s[4] += 1.0
                s[7] += 1.0
                s[9] += 1.0
                mul(s, r[k], o)
                D += o
                # E = (slope of D along the normal) / height
                mul(s, ri[k], o)                        # for e = 0 s holds r_i r_j + the dot
                E += o
                E += 2 * r[k]
                if e:
                    mul(r[i], r[j], w1)
                    mul(w1, ri[k], o)
                    E += o
            y = 0.0
            for d in range(3):
                y += (x[d] - V[F[f, 0], d]) * N[f, d]
            c = N[f, 3]
            D0 = D[0]
            t = c * y / D0 if D0 != 0 else 1e9
            Q = 1 / (D0 * D0 + c * c * y * y)
            if D0 > 0 and abs(t) < .3:
                a, b, g, h = atanc(t)
                z = c / D0
                g0, g1, g2, g3 = 2 * z * a, 2 * z ** 2 * b, 2 * z ** 3 * g, 2 * z ** 4 * h
            else:
                th = math.atan2(c * y, D0)
                P = c * D0 * Q
                P1 = -2 * c ** 3 * y * D0 * Q * Q
                P2 = -2 * c ** 3 * D0 * Q * Q * (1 - 4 * c * c * y * y * Q)
                g0 = 2 * th / y
                g1 = 2 * (P / y - th / y ** 2)
                g2 = 2 * (P1 / y - 2 * P / y ** 2 + 2 * th / y ** 3)
                g3 = 2 * (P2 / y - 3 * P1 / y ** 2 + 6 * P / y ** 3 - 6 * th / y ** 4)
            h1, h2, h3 = -2 * c * Q, 4 * c * D0 * Q * Q, 4 * c * Q * Q - 16 * c * D0 * D0 * Q ** 3
            m11 = 4 * c ** 3 * y * Q * Q
            m12 = 4 * c ** 3 * Q * Q - 16 * c ** 5 * y * y * Q ** 3
            m21 = -16 * c ** 3 * y * D0 * Q ** 3
            # 1/r^5: (2 c Q E - g_h / h) / 3 with Q = 1 / (D^2 + c^2 h^2)
            HJ[:] = 0.0
            HJ[0], HJ[1], HJ[2], HJ[3] = y, N[f, 0], N[f, 1], N[f, 2]
            mul(D, D, w1)
            mul(HJ, HJ, w2)
            w3[:] = w1 + c * c * w2
            comp(w3, Q, -Q ** 2, 2 * Q ** 3, -6 * Q ** 4, QJ, o, u)
            mul(QJ, E, o)
            Z += 2 * c / 3 * o
            if D0 > 0 and abs(t) < .3:
                comp(D, 1 / D0, -1 / D0 ** 2, 2 / D0 ** 3, -6 / D0 ** 4, w1, o, u)      # 1 / D
                mul(w1, w1, w3)
                mul(w3, w2, o)
                o *= c * c                              # t^2
                b0, b1, b2, b3 = bslope(o[0])
                comp(o, b0, b1, b2, b3, FJ, u, v)
                mul(w3, w1, o)                          # 1 / D^3
                mul(o, FJ, u)
                Z -= 2 * c ** 3 / 3 * u
            else:
                mul(D, QJ, w1)
                w1 *= 2 * c
                FJ[:] = 0.0                             # filled below with this triangle's 1/r^3 part
            keep = W.copy()
            D[0] = 0.0
            s[:] = 0.0
            s[1], s[2], s[3] = N[f, 0], N[f, 1], N[f, 2]
            mul(D, D, u)
            mul(s, s, o)
            W[0] += g0
            for i in range(1, 20):
                W[i] += h1 * D[i] + g1 * s[i] + h2 / 2 * u[i] + g2 / 2 * o[i]
            mul(u, D, v)
            for i in range(10, 20):
                W[i] += h3 / 6 * v[i]
            mul(o, s, v)
            for i in range(10, 20):
                W[i] += g3 / 6 * v[i]
            mul(D, s, v)
            for i in range(4, 20):
                W[i] += m11 * v[i]
            mul(u, s, v)
            for i in range(10, 20):
                W[i] += m21 / 2 * v[i]
            mul(o, D, v)
            for i in range(10, 20):
                W[i] += m12 / 2 * v[i]
            if not (D0 > 0 and abs(t) < .3):
                w1 -= W - keep                          # 2 c D Q - (1/r^3 part), over h^2
                z = w2[0]
                comp(w2, 1 / z, -1 / z ** 2, 2 / z ** 3, -6 / z ** 4, w3, u, v)
                mul(w1, w3, o)
                Z -= o / 3
        z = Z[0]
        comp(Z, 1 / z, -1 / z ** 2, 2 / z ** 3, -6 / z ** 4, w3, u, v)
        mul(W, w3, o)
        o /= 3
        z = math.sqrt(o[0])
        comp(o, z, .5 / z, -.25 / z ** 3, .375 / z ** 5, out[q], u, v)
    return out


@njit(parallel=True, cache=False)
def sphere(X, a):
    """the same over a ball about 0: d^2 = (R^2 - a^2)^2 / (3 R^2 + a^2)."""
    out = np.empty((len(X), 20))
    for q in prange(len(X)):
        r, u, v, w, p = np.empty(20), np.empty(20), np.empty(20), np.empty(20), np.empty(20)
        corner(X[q], np.zeros(3), r)
        mul(r, r, p)
        w[:] = 3 * p
        w[0] += a * a
        z = w[0]
        comp(w, z ** -.5, -.5 * z ** -1.5, .75 * z ** -2.5, -1.875 * z ** -3.5, r, u, v)
        p[0] -= a * a
        mul(p, r, out[q])
    return out


def slopes(P):
    """Taylor numbers (n, 20) -> d, gradient, second slopes, third slopes."""
    n = len(P)
    G2, G3 = np.empty((n, 3, 3)), np.empty((n, 3, 3, 3))
    fac = [1, 1, 2, 6]
    for i in range(3):
        for j in range(3):
            m = [0, 0, 0]
            m[i] += 1
            m[j] += 1
            G2[:, i, j] = P[:, _ix[tuple(m)]] * np.prod([fac[v] for v in m])
            for k in range(3):
                w = list(m)
                w[k] += 1
                G3[:, i, j, k] = P[:, _ix[tuple(w)]] * np.prod([fac[v] for v in w])
    return P[:, 0], P[:, 1:4], G2, G3


def box(half):
    s = np.array([[(i >> k & 1) * 2 - 1 for k in range(3)] for i in range(8)], float)
    F = []
    for d in range(3):
        a, b = 1 << (d + 1) % 3, 1 << (d + 2) % 3
        for e in (0, 1 << d):
            F += [(e, e + a, e + a + b), (e, e + a + b, e + b)]
    return s * np.asarray(half), np.array(F)


if __name__ == "__main__":
    V, F = box((1, .8, .6))
    g = np.random.default_rng(0)
    X = np.concatenate([g.uniform(-2, 2, (4000, 3)), [[1.0001, .3, .2], [1.0001, 1.2, .1], [1.3, 1e-7 + .8, .6], [1 + 1e-4, .8 + 1e-4, .1], [1 + 1e-6, .3, .1], [1 + 1e-7, 2, .1]]])
    X = X[(np.abs(X) > [1, .8, .6]).any(1)]
    P = slopes(surface(X, V, F))
    e = 1e-4
    for i in range(3):
        a, b = (slopes(surface(X + s * e * np.eye(3)[i], V, F)) for s in (1, -1))
        for o in range(3):
            D = (a[o] - b[o]) / 2 / e
            ex = P[o + 1][..., i] if o else P[1][:, i]
            q = np.abs(D - ex).reshape(len(X), -1).max(1) / (1 + np.abs(ex).reshape(len(X), -1).max(1))
            de = np.linalg.norm(np.maximum(np.abs(X) - [1, .8, .6], 0), axis=1)
            print(i, o + 1, "median %.1e, worst where over .05 away %.1e" % (np.median(q), q[de > .05].max()))
    print(P[0][-6:], P[1][-6:].round(4))
    # against a sum over the surface
    t, w = np.polynomial.legendre.leggauss(200)
    x = np.array([1.7, 1.3, .2]); I = 0
    for d in range(3):
        i, j = (d + 1) % 3, (d + 2) % 3; h = np.array([1, .8, .6])
        for s in (-1, 1):
            y = np.zeros((200, 200, 3)); y[..., d] = s * h[d]; y[..., i] = h[i] * t[:, None]; y[..., j] = h[j] * t
            I += np.array([(w[:, None] * w * h[i] * h[j] / np.linalg.norm(y - x, axis=2) ** m).sum() for m in (3, 5)])
    print(np.sqrt(I[0] / 3 / I[1]), surface(x[None], V, F)[0, 0])
