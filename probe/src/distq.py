"""dist.surface (form 2's smooth distance), the same numbers, 32 points at a time. `low`: Taylor numbers up to the second slopes only
(10 of 20; the rest nought): all that reading a flow needs."""
import math

import numpy as np
from numba import njit

import dist

BLK = 32


def _pairs(top):
    by = {}
    for i, j, k in zip(dist.PI, dist.PJ, dist.PK):
        if k < top:
            by.setdefault((int(i), int(j)), int(k))
    return [(i, j, k) for (i, j), k in by.items()]


def product(pairs, top):
    by = {}
    for i, j, k in pairs:
        by.setdefault(k, []).append("a[%d, v] * b[%d, v]" % (i, j))
    L = ["def f(a, b, o):", "    for v in range(BLK):"]
    L += ["        o[%d, v] = %s" % (k, " + ".join(by[k]) if k in by else "0.0") for k in range(top)]
    d = dict(BLK=BLK)
    exec("\n".join(L), d)
    return njit(cache=False, nogil=True, fastmath=True)(d["f"])


def make(top):
    P = _pairs(top)
    full = product(P, top)                                                    # any two
    rest = product([q for q in P if q[0] and q[1]], top)                      # neither with a constant
    thin = product([q for q in P if q[1] in (0, 1, 2, 3, 4, 7, 9)], top)      # b: constant, linear, pure squares
    line = product([q for q in P if q[1] < 4], top)                           # b: constant, linear

    @njit(cache=False, nogil=True, fastmath=True)
    def comp(a, f0, f1, f2, f3, o, u, v):
        """o = f(a); a's constant is not read. f1, f2/2, f3/6 given."""
        rest(a, a, u)
        rest(u, a, v)
        for i in range(1, top):
            for q in range(BLK):
                o[i, q] = f1[q] * a[i, q] + f2[q] * u[i, q] + f3[q] * v[i, q]
        for q in range(BLK):
            o[0, q] = f0[q]

    @njit(cache=False, nogil=True, fastmath=True)
    def inverse(a, o, u, v, f):
        for q in range(BLK):
            y = 1 / a[0, q]
            f[0, q], f[1, q], f[2, q], f[3, q] = y, -y * y, y ** 3, -y ** 4
        comp(a, f[0], f[1], f[2], f[3], o, u, v)

    @njit(cache=False, nogil=True)
    def surface(X, V, F, E, FE):
        n, nv, nf, ne = len(X), len(V), len(F), len(E)
        out = np.zeros((n, 20))
        N = np.empty((nf, 4))
        for f in range(nf):
            a, b = V[F[f, 1]] - V[F[f, 0]], V[F[f, 2]] - V[F[f, 0]]
            c = np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
            m = math.sqrt((c * c).sum())
            N[f, :3], N[f, 3] = c / m, m
        r, ri = np.zeros((nv, top, BLK)), np.zeros((nv, top, BLK))
        dt, qe = np.zeros((ne, top, BLK)), np.zeros((ne, top, BLK))
        x = np.empty((3, BLK))
        s, t, u, o, w, D, W, Z, EE, H, H2, D2, QJ, A, B, C = [np.zeros((top, BLK)) for _ in range(16)]
        g = np.zeros((4, BLK))
        G = np.empty((12, BLK))
        near = np.empty(BLK, np.bool_)
        for q0 in range(0, n, BLK):
            for v in range(BLK):
                for d in range(3):
                    x[d, v] = X[min(q0 + v, n - 1), d]
            s[:] = 0.0
            for i in range(nv):
                for v in range(BLK):
                    p, q, e = x[0, v] - V[i, 0], x[1, v] - V[i, 1], x[2, v] - V[i, 2]
                    R2 = p * p + q * q + e * e
                    s[0, v], s[1, v], s[2, v], s[3, v], s[4, v], s[7, v], s[9, v] = R2, 2 * p, 2 * q, 2 * e, 1.0, 1.0, 1.0
                    R = math.sqrt(R2)
                    y = 1 / R
                    g[0, v], g[1, v], g[2, v], g[3, v] = R, .5 * y, -.125 * y ** 3, .0625 * y ** 5
                comp(s, g[0], g[1], g[2], g[3], r[i], u, w)
                for v in range(BLK):
                    y = 1 / r[i, 0, v]
                    g[0, v], g[1, v], g[2, v], g[3, v] = y, -.5 * y ** 3, .375 * y ** 5, -.3125 * y ** 7
                comp(s, g[0], g[1], g[2], g[3], ri[i], u, w)
            for e in range(ne):
                a, b = E[e, 0], E[e, 1]
                z = dt[e]
                for v in range(BLK):
                    z[0, v] = 0.0
                    for d in range(3):
                        p, y = x[d, v] - V[a, d], x[d, v] - V[b, d]
                        z[0, v] += p * y
                        z[1 + d, v] = p + y
                    z[4, v] = z[7, v] = z[9, v] = 1.0
                full(r[a], r[b], o)
                for k in range(top):
                    for v in range(BLK):
                        qe[e, k, v] = z[k, v] + o[k, v]
            W[:] = 0.0
            Z[:] = 0.0
            for f in range(nf):
                EE[:] = 0.0
                for e in range(3):
                    k, ed = F[f, (e + 2) % 3], FE[f, (e + 2) % 3]
                    if e == 0:
                        full(qe[ed], r[k], D)
                    else:
                        thin(r[k], dt[ed], o)
                        for a in range(top):
                            for v in range(BLK):
                                D[a, v] += o[a, v]
                    full(qe[ed], ri[k], o)
                    rk = r[k]
                    for a in range(top):
                        for v in range(BLK):
                            EE[a, v] += o[a, v] + 2 * rk[a, v]
                c = N[f, 3]
                some_near = some_far = False
                for v in range(BLK):
                    y = 0.0
                    for d in range(3):
                        y += (x[d, v] - V[F[f, 0], d]) * N[f, d]
                        H[1 + d, v] = N[f, d]
                    H[0, v] = y
                    D0 = D[0, v]
                    near[v] = D0 > 0 and abs(c * y) < .3 * D0
                    if near[v]:
                        some_near = True
                    else:
                        some_far = True
                # H^2 and D^2
                for v in range(BLK):
                    H2[0, v] = H[0, v] * H[0, v]
                    for d in range(3):
                        H2[1 + d, v] = 2 * H[0, v] * N[f, d]
                    H2[4, v], H2[7, v], H2[9, v] = N[f, 0] ** 2, N[f, 1] ** 2, N[f, 2] ** 2
                    H2[5, v], H2[6, v], H2[8, v] = 2 * N[f, 0] * N[f, 1], 2 * N[f, 0] * N[f, 2], 2 * N[f, 1] * N[f, 2]
                full(D, D, D2)
                for k in range(top):
                    for v in range(BLK):
                        t[k, v] = D2[k, v] + c * c * H2[k, v]
                inverse(t, QJ, u, w, g)                                       # Q = 1 / (D^2 + c^2 h^2)
                full(QJ, EE, o)
                for k in range(top):
                    for v in range(BLK):
                        Z[k, v] += 2 * c / 3 * o[k, v]
                # the triangle's 1/r^3 part: slopes 2 c (D dh - h dD) Q ... as f(h, D), Taylor numbers from t = c h / D or h / D swapped
                if some_near:
                    for v in range(BLK):
                        A[0, v] = D[0, v] if near[v] else 1.0
                    for k in range(1, top):
                        for v in range(BLK):
                            A[k, v] = D[k, v]
                    inverse(A, B, u, w, g)                                    # 1 / D
                    full(B, B, A)                                             # 1 / D^2
                    full(A, H2, C)
                    for k in range(top):
                        for v in range(BLK):
                            C[k, v] *= c * c                                  # t^2
                    full(A, B, s)                                             # 1 / D^3
                    for v in range(BLK):
                        a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = 0.0
                        y = C[0, v] if near[v] else 0.0
                        for k in range(17, -1, -1):                           # atan(t) / t and its slope over t, in t^2: both with three slopes / n!
                            z = (1.0 if k % 2 == 0 else -1.0) / (2 * k + 1)
                            a3 = a3 * y + a2
                            a2 = a2 * y + a1
                            a1 = a1 * y + a0
                            a0 = a0 * y + z
                        for k in range(17, 0, -1):
                            z = (1.0 if k % 2 == 0 else -1.0) * 2 * k / (2 * k + 1)
                            b3 = b3 * y + b2
                            b2 = b2 * y + b1
                            b1 = b1 * y + b0
                            b0 = b0 * y + z
                        G[0, v], G[1, v], G[2, v], G[3, v] = a0, a1, a2, a3
                        G[4, v], G[5, v], G[6, v], G[7, v] = b0, b1, b2, b3
                    comp(C, G[4], G[5], G[6], G[7], A, u, w)
                    full(s, A, o)
                    comp(C, G[0], G[1], G[2], G[3], A, u, w)
                    full(B, A, t)
                    for k in range(top):
                        for v in range(BLK):
                            if near[v]:
                                Z[k, v] -= 2 * c ** 3 / 3 * o[k, v]
                                W[k, v] += 2 * c * t[k, v]
                if some_far:
                    # w = 2 atan2(c h, D): slopes are those of 2 c (D dh - h dD) Q; integrate the Taylor numbers degree by degree
                    # through the function of (h, D) at the point
                    for v in range(BLK):
                        y, D0 = H[0, v], D[0, v]
                        if near[v]:
                            y, D0 = 1.0, 1.0
                        Q = 1 / (D0 * D0 + c * c * y * y)
                        th = math.atan2(c * y, D0)
                        G[0, v] = 2 * th
                        a, b = 2 * c * D0 * Q, -2 * c * y * Q                 # slopes along h and along D
                        G[1, v], G[2, v] = a, b
                        cQ = 2 * c * Q * Q
                        G[3, v] = -2 * c * c * y * D0 * cQ / 2                # hh / 2
                        G[4, v] = cQ * (c * c * y * y - D0 * D0)              # hD
                        G[5, v] = 2 * y * D0 * cQ / 2                         # DD / 2
                        # third slopes over n!: from the complex logarithm: z = D + i c h, 2 Im log z
                        # d^3 log = 2 / z^3; 1/z^3 = conj(z)^3 Q^3
                        re = (D0 ** 3 - 3 * D0 * c * c * y * y) * Q ** 3
                        im = -(3 * D0 * D0 * c * y - c ** 3 * y ** 3) * Q ** 3
                        # along DDD: Im 2*2/z^3; each h brings a factor i c
                        G[6, v] = 4 * im / 6                                  # DDD / 6
                        G[7, v] = 4 * c * re / 2                              # DDh / 2
                        G[8, v] = -4 * c * c * im / 2                         # Dhh / 2
                        G[9, v] = -4 * c ** 3 * re / 6                        # hhh / 6
                        A[0, v] = y
                        B[0, v] = D0
                    # t = (2 atan2)(H, D) as a Taylor polynomial: linear + pairs + triples
                    rest(D, D, u)
                    line(D, H, s)                                             # D H with constants: take the constants out
                    for k in range(1, top):
                        for v in range(BLK):
                            s[k, v] -= D[k, v] * H[0, v] + (D[0, v] * H[k, v] if k < 4 else 0.0)
                    for k in range(1, top):
                        for v in range(BLK):
                            h1 = H[k, v] if k < 4 else 0.0
                            hh = H2[k, v] if k >= 4 and k < 10 else 0.0
                            t[k, v] = G[1, v] * h1 + G[2, v] * D[k, v] + G[3, v] * hh + G[4, v] * s[k, v] + G[5, v] * u[k, v]
                    if top > 10:
                        rest(u, D, w)                                         # D D D
                        rest(u, H, o)                                         # D D h
                        for k in range(10, top):
                            for v in range(BLK):
                                t[k, v] += G[6, v] * w[k, v] + G[7, v] * o[k, v]
                        rest(s, H, o)                                         # D h h
                        for k in range(4, 10):
                            for v in range(BLK):
                                C[k, v] = H2[k, v]
                        for k in range(4):
                            C[k] = 0.0
                        for k in range(10, top):
                            C[k] = 0.0
                        rest(C, H, w)
                        for k in range(10, top):
                            for v in range(BLK):
                                t[k, v] += G[8, v] * o[k, v] + G[9, v] * w[k, v]
                    for v in range(BLK):
                        t[0, v] = G[0, v]
                    # 1/r^3 part = t / h; 1/r^5 part = -(2 c D Q - t / h) / (3 h^2)
                    for k in range(top):
                        for v in range(BLK):
                            A[k, v] = H[k, v] if k < 4 else 0.0
                    for v in range(BLK):
                        if near[v]:
                            A[0, v] = 1.0
                    inverse(A, B, u, w, g)
                    full(B, t, s)
                    full(D, QJ, o)
                    full(B, B, C)
                    for k in range(top):
                        for v in range(BLK):
                            o[k, v] = 2 * c * o[k, v] - s[k, v]
                    full(C, o, A)
                    for k in range(top):
                        for v in range(BLK):
                            if not near[v]:
                                W[k, v] += s[k, v]
                                Z[k, v] -= A[k, v] / 3
            inverse(Z, o, u, w, g)
            full(W, o, t)
            for k in range(top):
                for v in range(BLK):
                    t[k, v] /= 3
            for v in range(BLK):
                y = math.sqrt(t[0, v])
                z = 1 / y
                g[0, v], g[1, v], g[2, v], g[3, v] = y, .5 * z, -.125 * z ** 3, .0625 * z ** 5
            comp(t, g[0], g[1], g[2], g[3], o, u, w)
            for v in range(min(BLK, n - q0)):
                for k in range(top):
                    out[q0 + v, k] = o[k, v]
        return out
    return surface


surface = make(20)
low = make(10)


def edges(F):
    ix, E, FE = {}, [], np.empty((len(F), 3), int)
    for f, t in enumerate(F):
        for e in range(3):
            a, b = sorted((int(t[(e + 1) % 3]), int(t[(e + 2) % 3])))
            if (a, b) not in ix:
                ix[a, b] = len(E)
                E.append((a, b))
            FE[f, e] = ix[a, b]
    return np.array(E), FE


if __name__ == "__main__":
    import time
    for half in ((1, .8, .6), (1, .03, .03), (1, .8, .05)):
        V, F = dist.box(half)
        half = np.array(half)
        g = np.random.default_rng(1)
        X = np.concatenate([g.uniform(-2, 2, (20000, 3)), np.sign(g.uniform(-1, 1, (4000, 3))) * half + g.normal(size=(4000, 3)) * 10. ** g.uniform(-6, 0, (4000, 1))])
        X = X[(np.abs(X) > half + 1e-9).any(1)]
        E, FE = edges(F)
        A = dist.surface(X, V, F)
        for f in (surface, low):
            f(X[:3], V, F, E, FE)
            t = time.time()
            B = f(X, V, F, E, FE)
            t = time.time() - t
            top = 20 if f is surface else 10
            for a, b in ((0, 1), (1, 4), (4, 10), (10, 20)):
                if b > top:
                    break
                q = np.abs(A - B)[:, a:b].max(1) / (np.abs(A)[:, a:b].max(1) + 1e-300)
                print(half, top, a, "worst %.1e at way %.1e, 99.9 %% %.1e" % (q.max(), A[q.argmax(), 0], np.quantile(q, .999)))
            print("microseconds a point %.2f" % (1e6 * t / len(X)))
