"""Curl-of-potential functions with line-integral ties to anchors on the walls: rows of velocity and strain, assembly."""
import time
import numpy as np, numba as nb, scipy.sparse as sp
from concurrent.futures import ThreadPoolExecutor
SY = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])
G4x, G4w = np.polynomial.legendre.leggauss(3); G4x = (G4x + 1) / 2; G4w = G4w / 2
def blas(n):
    """Threads of numpy's own matrix products."""
    import glob, os, ctypes
    for p in glob.glob(os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs", "*openblas*")):
        l = ctypes.CDLL(p)
        for q in ("scipy_openblas_set_num_threads64_", "openblas_set_num_threads64_", "openblas_set_num_threads"):
            if hasattr(l, q): getattr(l, q)(n); return True
    return False


LC = np.zeros((3, 3, 3))
for i, j, k, s in [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]: LC[i, j, k] = s
J = dict(nogil=True, cache=True, fastmath=False)


@nb.njit(**J)
def ev(x, h, M, cel, ids, com, g, dg, hg):
    """The 54 edge functions that live in cell cel, at x."""
    bv = np.empty((3, 3, 3)); mv = np.empty((3, 2, 2))
    for a in range(3):
        f = x[a] / h - cel[a]
        bv[a, 0, 0] = .5 * (1 - f) ** 2; bv[a, 1, 0] = .5 + f - f * f; bv[a, 2, 0] = .5 * f * f
        bv[a, 0, 1] = (f - 1) / h; bv[a, 1, 1] = (1 - 2 * f) / h; bv[a, 2, 1] = f / h
        bv[a, 0, 2] = 1 / h / h; bv[a, 1, 2] = -2 / h / h; bv[a, 2, 2] = 1 / h / h
        mv[a, 0, 0] = 1 - f; mv[a, 1, 0] = f; mv[a, 0, 1] = -1 / h; mv[a, 1, 1] = 1 / h
    n = 0
    for c in range(3):
        p, q = (c + 1) % 3, (c + 2) % 3
        spq = 3 if p + q == 1 else (4 if p + q == 2 else 5)
        scp = 3 if c + p == 1 else (4 if c + p == 2 else 5)
        scq = 3 if c + q == 1 else (4 if c + q == 2 else 5)
        for i in range(2):
            for j in range(3):
                for k in range(3):
                    I = np.empty(3, np.int64); I[c] = cel[c] + 1 + i; I[p] = cel[p] + j; I[q] = cel[q] + k
                    ids[n] = ((c * M + I[0]) * M + I[1]) * M + I[2]; com[n] = c
                    m0, m1 = mv[c, i, 0], mv[c, i, 1]; b0, b1, b2 = bv[p, j, 0], bv[p, j, 1], bv[p, j, 2]; d0, d1, d2 = bv[q, k, 0], bv[q, k, 1], bv[q, k, 2]
                    g[n] = m0 * b0 * d0
                    dg[n, c] = m1 * b0 * d0; dg[n, p] = m0 * b1 * d0; dg[n, q] = m0 * b0 * d1
                    hg[n, c] = 0.; hg[n, p] = m0 * b2 * d0; hg[n, q] = m0 * b0 * d2
                    hg[n, spq] = m0 * b1 * d1; hg[n, scp] = m1 * b1 * d0; hg[n, scq] = m1 * b0 * d1
                    n += 1


@nb.njit(**J)
def cuts(y, x, h, ts):
    n = 1; ts[0] = 0.
    for a in range(3):
        lo, hi = min(y[a], x[a]) / h, max(y[a], x[a]) / h
        k = np.floor(lo) + 1
        while k < hi:
            t = (k * h - y[a]) / (x[a] - y[a])
            if t > 1e-12 and t < 1 - 1e-12: ts[n] = t; n += 1
            k += 1
    ts[n] = 1.; n += 1
    ts[:n].sort()
    return n


@nb.njit(**J)
def jm(a, b, o):
    o[0] = a[0] * b[0]
    for i in range(3): o[1 + i] = a[0] * b[1 + i] + b[0] * a[1 + i]
    for i in range(3):
        for j in range(i, 3):
            s = 4 + (i if i == j else i + j + 2)
            o[s] = a[0] * b[s] + b[0] * a[s] + a[1 + i] * b[1 + j] + a[1 + j] * b[1 + i]


@nb.njit(**J)
def jf(a, f0, f1, f2, o):
    g = (a[1], a[2], a[3]); o[0] = f0
    for i in range(3): o[1 + i] = f1 * g[i]
    for i in range(3):
        for j in range(i, 3):
            s = 4 + (i if i == j else i + j + 2)
            o[s] = f1 * a[s] + f2 * g[i] * g[j]


@nb.njit(**J)
def jrot(a, Q):
    g = np.zeros(3); H = np.empty((3, 3)); K = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            H[i, j] = a[4 + (i if i == j else i + j + 2)]; g[i] += Q[i, j] * a[1 + j]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3): K[i, j] += Q[i, k] * H[k, l] * Q[j, l]
    for i in range(3):
        a[1 + i] = g[i]
        for j in range(i, 3): a[4 + (i if i == j else i + j + 2)] = K[i, j]

MONO = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2), (3, 0, 0), (2, 1, 0), (2, 0, 1), (1, 2, 0), (1, 1, 1), (1, 0, 2), (0, 3, 0), (0, 2, 1), (0, 1, 2), (0, 0, 3)]
_ix = {m: i for i, m in enumerate(MONO)}; _p = [(i, j, _ix[tuple(a + b for a, b in zip(u, v))]) for i, u in enumerate(MONO) for j, v in enumerate(MONO) if sum(u) + sum(v) <= 3]; PI, PJ, PK = (np.array(v) for v in zip(*_p))
T3 = np.array([[[_ix[tuple(int(i == q) + int(j == q) + int(k == q) for q in range(3))] for k in range(3)] for j in range(3)] for i in range(3)]); FA = np.array([np.prod([[1, 1, 2, 6][v] for v in m]) for m in MONO], float)


@nb.njit(**J)
def tmul(a, b, o):
    o[:] = 0.
    for q in range(len(PI)): o[PK[q]] += a[PI[q]] * b[PJ[q]]


@nb.njit(**J)
def tcomp(a, f0, f1, f2, f3, o, u, v):
    a0 = a[0]; a[0] = 0.; tmul(a, a, u); tmul(u, a, v)
    for i in range(20): o[i] = f1 * a[i] + f2 / 2 * u[i] + f3 / 6 * v[i]
    o[0] = f0; a[0] = a0


@nb.njit(**J)
def atanc(t):
    a = b = c = d = 0.
    for k in range(24, -1, -1):
        w = (-1.) ** k / (2 * k + 1); n = 2 * k; a += w * t ** n
        if k: b += w * n * t ** (n - 1); c += w * n * (n - 1) * t ** (n - 2)
        if k > 1: d += w * n * (n - 1) * (n - 2) * t ** (n - 3)
    return a, b, c, d


@nb.njit(**J)
def smooth(x, bx, out):
    """2 pi / (integral of 1/r^3 over the box's surface) as Taylor numbers to degree 3: solid angle over height, twelve triangles."""
    V = np.empty((8, 3)); r = np.empty((8, 20)); s = np.zeros(20); u = np.empty(20); v = np.empty(20); D = np.empty(20); o = np.empty(20); W = np.zeros(20); N = np.empty(3); F = np.empty(3, np.int64)
    for i in range(8):
        for k in range(3): V[i, k] = bx[3 + k] if i >> k & 1 else bx[k]
        p, q, w = x[0] - V[i, 0], x[1] - V[i, 1], x[2] - V[i, 2]; s[:] = 0; s[0] = p * p + q * q + w * w; s[1] = 2 * p; s[2] = 2 * q; s[3] = 2 * w; s[4] = s[7] = s[9] = 1.
        R = np.sqrt(s[0]); tcomp(s, R, .5 / R, -.25 / R ** 3, .375 / R ** 5, r[i], u, v)
    for d in range(3):
        a, b = 1 << (d + 1) % 3, 1 << (d + 2) % 3; c = (bx[3 + (d + 1) % 3] - bx[(d + 1) % 3]) * (bx[3 + (d + 2) % 3] - bx[(d + 2) % 3])
        for e0 in (0, 1 << d):
            for h in range(2):
                F[0] = e0; F[1] = e0 + a if h == 0 else e0 + a + b; F[2] = e0 + a + b if h == 0 else e0 + b; N[:] = 0; N[d] = 1.; y = x[d] - V[e0, d]; D[:] = 0
                for e in range(3):
                    i, j, k = F[e], F[(e + 1) % 3], F[(e + 2) % 3]
                    if e == 0: tmul(r[i], r[j], s)
                    else: s[:] = 0
                    for g in range(3): p, w = x[g] - V[i, g], x[g] - V[j, g]; s[0] += p * w; s[1 + g] += p + w
                    s[4] += 1; s[7] += 1; s[9] += 1; tmul(s, r[k], o); D += o
                D0 = D[0]; t = c * y / D0 if D0 != 0 else 1e9; Q = 1 / (D0 * D0 + c * c * y * y)
                if D0 > 0 and abs(t) < .3: a1, b1, g_, h_ = atanc(t); z = c / D0; g0, g1, g2, g3 = 2 * z * a1, 2 * z ** 2 * b1, 2 * z ** 3 * g_, 2 * z ** 4 * h_
                else:
                    th = np.arctan2(c * y, D0); P = c * D0 * Q; P1 = -2 * c ** 3 * y * D0 * Q * Q; P2 = -2 * c ** 3 * D0 * Q * Q * (1 - 4 * c * c * y * y * Q)
                    g0 = 2 * th / y; g1 = 2 * (P / y - th / y ** 2); g2 = 2 * (P1 / y - 2 * P / y ** 2 + 2 * th / y ** 3); g3 = 2 * (P2 / y - 3 * P1 / y ** 2 + 6 * P / y ** 3 - 6 * th / y ** 4)
                h1, h2, h3 = -2 * c * Q, 4 * c * D0 * Q * Q, 4 * c * Q * Q - 16 * c * D0 * D0 * Q ** 3; m11 = 4 * c ** 3 * y * Q * Q; m12 = 4 * c ** 3 * Q * Q - 16 * c ** 5 * y * y * Q ** 3; m21 = -16 * c ** 3 * y * D0 * Q ** 3
                D[0] = 0; s[:] = 0; s[1 + d] = 1.; tmul(D, D, u); tmul(s, s, o); W[0] += g0
                for i in range(1, 20): W[i] += h1 * D[i] + g1 * s[i] + h2 / 2 * u[i] + g2 / 2 * o[i]
                tmul(u, D, v)
                for i in range(10, 20): W[i] += h3 / 6 * v[i]
                tmul(o, s, v)
                for i in range(10, 20): W[i] += g3 / 6 * v[i]
                tmul(D, s, v)
                for i in range(4, 20): W[i] += m11 * v[i]
                tmul(u, s, v)
                for i in range(10, 20): W[i] += m21 / 2 * v[i]
                tmul(o, D, v)
                for i in range(10, 20): W[i] += m12 / 2 * v[i]
    w = W[0]; k = 2 * np.pi; tcomp(W, k / w, -k / w ** 2, 2 * k / w ** 3, -6 * k / w ** 4, out, u, v)


@nb.njit(**J)
def inner(x, room, out):
    """(sum of 1/d^2 over the six walls)^(-1/2) as Taylor numbers."""
    W = np.zeros(20); e = (1, 2, 3); q2 = (4, 7, 9); q3 = (10, 16, 19)
    for a in range(3):
        for s in range(2): d = x[a] - room[a] if s == 0 else x[a] - room[3 + a]; W[0] += d ** -2; W[e[a]] -= 2 * d ** -3; W[q2[a]] += 3 * d ** -4; W[q3[a]] -= 4 * d ** -5
    w = W[0]; tcomp(W, w ** -.5, -.5 * w ** -1.5, .75 * w ** -2.5, -1.875 * w ** -3.5, out, np.empty(20), np.empty(20))


@nb.njit(**J)
def tojets(t, d, n):
    """Taylor numbers -> jets of the distance and of its three slopes."""
    d[0] = t[0]
    for i in range(3):
        d[1 + i] = t[1 + i]
        for j in range(i, 3): d[4 + (i if i == j else i + j + 2)] = t[SS[i, j]] * FA[SS[i, j]]
    for k in range(3):
        n[k, 0] = d[1 + k]
        for i in range(3):
            n[k, 1 + i] = t[SS[k, i]] * FA[SS[k, i]]
            for j in range(i, 3): n[k, 4 + (i if i == j else i + j + 2)] = t[T3[i, j, k]] * FA[T3[i, j, k]]


SS = np.array([[_ix[tuple(int(i == q) + int(j == q) for q in range(3))] for j in range(3)] for i in range(3)])


@nb.njit(**J)
def geom(x, ball, room, boxes, bsol, ns, D, Q, H, ds, act, nj):
    """H_b (jets), distance d_b (jets), act: solid within reach."""
    e = np.zeros((ns, 10)); t = np.empty(10); t2 = np.empty(10); E = np.zeros(10)
    if ball == 2:
        ty = np.empty(20)
        for b in range(ns):
            if b == 0: inner(x, room, ty)
            else: smooth(x, boxes[b - 1], ty)
            tojets(ty, ds[b], nj[b]); v = ds[b, 0]; jf(ds[b], v ** -2, -2 * v ** -3, 6 * v ** -4, e[b])
    elif ball:
        for b in range(ns):
            c = room if b == 0 else boxes[b - 1]; t[:] = 0
            for a in range(3): t[0] += (x[a] - c[a]) ** 2; t[1 + a] = 2 * (x[a] - c[a]); t[4 + a] = 2.
            q = t[0]; jf(t, q ** .5, .5 * q ** -.5, -.25 * q ** -1.5, t2); sg = -1. if b == 0 else 1.; g = sg * (t2[0] - c[3])
            jf(t2, g ** -2, -2 * sg * g ** -3, 6 * g ** -4, e[b])
    for a in range(0 if ball else 3):
        for s in range(2):
            d = x[a] - room[a] if s == 0 else room[3 + a] - x[a]; sg = 1. if s == 0 else -1.
            e[0, 0] += 1 / d ** 2; e[0, 1 + a] += -2 * sg / d ** 3; e[0, 4 + a] += 6 / d ** 4
    for i in range(0 if ball else len(boxes)):
        t[:] = 0
        for a in range(3):
            de = 0.
            if x[a] < boxes[i, a]: de = x[a] - boxes[i, a]
            elif x[a] > boxes[i, 3 + a]: de = x[a] - boxes[i, 3 + a]
            if de != 0: t[0] += de * de; t[1 + a] = 2 * de; t[4 + a] = 2.
        jf(t, 1 / t[0], -1 / t[0] ** 2, 2 / t[0] ** 3, t2); e[bsol[i]] += t2
    for b in range(ns):
        v = e[b, 0]; jf(e[b], v ** -.5, -.5 * v ** -1.5, .75 * v ** -2.5, ds[b])
        jf(e[b], v ** .5, .5 * v ** -.5, -.25 * v ** -1.5, t); E += t
    jf(E, 1 / E[0], -1 / E[0] ** 2, 2 / E[0] ** 3, t2); E[:] = t2
    for b in range(ns):
        v = e[b, 0]; act[b] = 1 / v < D * D; H[b] = 0
        if act[b]:
            jf(e[b], v ** .5, .5 * v ** -.5, -.25 * v ** -1.5, t); jm(t, E, t2); r = t2[0]
            jf(t2, r * r * (3 - 2 * r), 6 * r * (1 - r), 6 - 12 * r, t)
            jm(ds[b], ds[b], t2); u = 1 - t2[0] / D ** 2; r2 = t2.copy()
            jf(r2, u ** 3, -3 * u * u / D ** 2, 6 * u / D ** 4, t2); jm(t, t2, H[b])
        jrot(H[b], Q); jrot(ds[b], Q)
        if ball == 2:
            for k in range(3): jrot(nj[b, k], Q)


@nb.njit(**J)
def face(x, bx, f, Q, o):
    """Share of side f (axis f // 2, high side if odd) of a box, as jets: fourth power of the way from the nearest point."""
    s = np.zeros(10); t = np.zeros(10); t2 = np.empty(10); o[:] = 0
    for a in range(3):
        de = x[a] - bx[a] if x[a] < bx[a] else (x[a] - bx[3 + a] if x[a] > bx[3 + a] else 0.)
        s[0] += de ** 4; s[1 + a] = 4 * de ** 3; s[4 + a] = 12 * de * de
        if a == f // 2 and (de > 0) == (f % 2 == 1) and de != 0: t[0] = de ** 4; t[1 + a] = 4 * de ** 3; t[4 + a] = 12 * de * de
    if t[0] == 0: return
    jf(s, 1 / s[0], -1 / s[0] ** 2, 2 / s[0] ** 3, t2); jm(t, t2, o); jrot(o, Q)


@nb.njit(**J)
def rho(x, b, go, gd, gn, goff, ganc, an, W, amap):
    """Anchors of solid b that see x (scene frame) and their weights as jets; amap: scratch, -1."""
    v = np.empty((3, 3, 3)); m = np.empty(3, np.int64); n = 0; c = np.zeros(10)
    for a in range(3):
        u = (x[a] - go[b, a]) / gd[b, a]; m[a] = int(np.floor(u + .5)); f = u - m[a]; q = 1 / gd[b, a]
        v[a, 0, 0] = .5 * (.5 - f) ** 2; v[a, 1, 0] = .75 - f * f; v[a, 2, 0] = .5 * (.5 + f) ** 2
        v[a, 0, 1] = -(.5 - f) * q; v[a, 1, 1] = -2 * f * q; v[a, 2, 1] = (.5 + f) * q
        v[a, 0, 2] = q * q; v[a, 1, 2] = -2 * q * q; v[a, 2, 2] = q * q
    for i in range(3):
        for j in range(3):
            for k in range(3):
                A = ganc[goff[b] + ((m[0] + i - 1) * gn[b, 1] + m[1] + j - 1) * gn[b, 2] + m[2] + k - 1]
                if amap[A] < 0: amap[A] = n; an[n] = A; W[n] = 0; n += 1
                w = W[amap[A]]; X, Y, Z = v[0, i], v[1, j], v[2, k]
                w[0] += X[0] * Y[0] * Z[0]; w[1] += X[1] * Y[0] * Z[0]; w[2] += X[0] * Y[1] * Z[0]; w[3] += X[0] * Y[0] * Z[1]
                w[4] += X[2] * Y[0] * Z[0]; w[5] += X[0] * Y[2] * Z[0]; w[6] += X[0] * Y[0] * Z[2]
                w[7] += X[1] * Y[1] * Z[0]; w[8] += X[1] * Y[0] * Z[1]; w[9] += X[0] * Y[1] * Z[1]
    for i in range(n): amap[an[i]] = -1
    return n


@nb.njit(**J)
def touch(P, Ps, h, M, tie, ball, room, boxes, bsol, ns, D, Q, go, gd, gn, goff, ganc, ya, na, fm, cm, fl, cl, al, am, two, s2):
    """Lattice functions, cells and anchors met by a group of points. Masks: bit 0 the point, bit b+1 the lines of solid b."""
    H = np.empty((ns, 10)); ds = np.empty((ns, 10)); nj = np.empty((ns, 3, 10)); act = np.zeros(ns, np.bool_); amap = np.full(na, -1); an = np.empty(27, np.int64); W = np.empty((27, 10))
    ts = np.empty(200); cel = np.empty(3, np.int64); I = np.empty(3, np.int64); nf = nc = nA = 0; any_ = 0; mid = np.empty(3); xg = np.empty(3); yg = np.empty(3)
    for p in range(len(P)):
        geom(Ps[p], ball, room, boxes, bsol, ns, D, Q, H, ds, act, nj)
        for b in range(-1, ns):
            if b >= 0:
                if not act[b]: continue
                any_ |= 1 << b; n = rho(Ps[p], b, go, gd, gn, goff, ganc, an, W, amap)
            else: n = 1
            for i in range(n):
                ncut = 2
                if b >= 0:
                    if not am[an[i]]: am[an[i]] = True; al[nA] = an[i]; nA += 1
                    if not tie: continue
                for gi in range(2 if two and (b == 1 or b < 0 and act[1]) else 1):
                    if gi == 1 and b < 0: ncut = 2
                    for a in range(3): xg[a] = P[p, a] + gi * s2[a]
                    if b >= 0:
                        for a in range(3): yg[a] = ya[an[i], a] + gi * s2[a]
                        ncut = cuts(yg, xg, h, ts)
                    for s in range(ncut - 1):
                        for a in range(3):
                            mid[a] = xg[a] if b < 0 else yg[a] + .5 * (ts[s] + ts[s + 1]) * (xg[a] - yg[a])
                            cel[a] = int(np.floor(mid[a] / h))
                        ci = (cel[0] * M + cel[1]) * M + cel[2] + gi * M ** 3; bit = 1 << (b + 1)
                        if cm[ci] & bit: continue
                        if cm[ci] == 0: cl[nc] = ci; nc += 1
                        cm[ci] |= bit
                        for c in range(3):
                            for i0 in range(27):
                                I[0] = i0 // 9; I[1] = i0 // 3 % 3; I[2] = i0 % 3
                                if I[c] == 0: continue
                                q = ((c * M + cel[0] + I[0]) * M + cel[1] + I[1]) * M + cel[2] + I[2] + gi * 3 * M ** 3
                                if fm[q] == 0: fl[nf] = q; nf += 1
                                fm[q] |= bit
    return nf, nc, nA, any_


@nb.njit(**J)
def rows(P, Ps, w, h, M, tie, ball, room, boxes, bsol, ns, D, Q, go, gd, gn, goff, ganc, ya, na, ftyp, fsol, fL, ffc, loc, nL, aloc, nA, colL, colA, mu, rd, cen, vel, R, R0, lift, two, s2):
    """R: 9 rows a point (3 speeds times root density, 6 strains) by local columns; R0: the same for the six rigid motions of solid 1."""
    H = np.empty((ns, 10)); ds = np.empty((ns, 10)); nj = np.empty((ns, 3, 10)); act = np.zeros(ns, np.bool_); amap = np.full(na, -1); an = np.empty(27, np.int64); W = np.empty((27, 10)); ts = np.empty(200)
    ids = np.empty(54, np.int64); com = np.empty(54, np.int64); g = np.empty(54); dg = np.empty((54, 3)); hg = np.empty((54, 6)); cel = np.empty(3, np.int64); z = np.empty(3); r = np.empty(3)
    xg = np.empty(3); yg = np.empty(3); ids2 = np.empty(54, np.int64); com2 = np.empty(54, np.int64); g2 = np.empty(54); dg2 = np.empty((54, 3)); hg2 = np.empty((54, 6)); gp = np.zeros((ns + 1, nL, 3)); hp = np.zeros((ns + 1, nL, 6)); ga = np.zeros((ns, nA, 3)); ha = np.zeros((ns, nA, 6)); I0 = np.empty(nL); I1 = np.empty((nL, 3)); I2 = np.empty((nL, 6)); used = np.zeros(nL, np.bool_); ul = np.empty(nL, np.int64)
    nf = len(ftyp); S = np.empty(10); T = np.empty(10); t1 = np.empty(10); t2 = np.empty(10); du = np.zeros((3, 3)); u = np.zeros(3); hs = np.empty((3, 3)); HP = np.empty((3, 3)); TT = np.empty((3, 3))
    LG = np.zeros((6, 3)); LH = np.zeros((6, 3, 3)); aa = np.empty((6, 3)); da = np.empty((6, 3, 3)); om = np.empty((6, 3)); dom = np.zeros((6, 3, 3)); I6 = np.empty(6); G6 = np.empty((6, 3)); H6 = np.empty((6, 3, 3))
    r2_ = np.sqrt(2.)
    for p in range(len(P)):
        x = P[p]; geom(Ps[p], ball, room, boxes, bsol, ns, D, Q, H, ds, act, nj)
        for b in range(ns):
            if not act[b]: continue
            gp[b] = 0; hp[b] = 0; ga[b] = 0; ha[b] = 0
            if b == 1: gp[ns] = 0; hp[ns] = 0
            n = rho(Ps[p], b, go, gd, gn, goff, ganc, an, W, amap)
            if b == 1: LG[:] = 0; LH[:] = 0
            for i in range(n):
                wj = W[i]; jrot(wj, Q); la = aloc[an[i]]; y = ya[an[i]]
                for k in range(3): ga[b, la, k] = wj[1 + k]; r[k] = x[k] - y[k]
                for k in range(6): ha[b, la, k] = wj[4 + k]
                if b == 1 and lift:
                    I6[:] = 0; G6[:] = 0; H6[:] = 0
                    for q in range(len(G4x)):
                        t = G4x[q]
                        for k in range(3): z[k] = y[k] + t * r[k]
                        rigid(z, cen, vel, aa, da, om, dom)
                        for m in range(6):
                            for i1 in range(3):
                                I6[m] += G4w[q] * r[i1] * aa[m, i1]
                                for j1 in range(3):
                                    for k1 in range(3):
                                        if LC[i1, j1, k1] == 0: continue
                                        G6[m, i1] += G4w[q] * t * LC[i1, j1, k1] * r[j1] * om[m, k1]
                                        H6[m, j1, i1] += G4w[q] * t * LC[i1, j1, k1] * om[m, k1]
                                        for l in range(3): H6[m, l, i1] += G4w[q] * t * t * LC[i1, j1, k1] * r[j1] * dom[m, l, k1]
                    rigid(x, cen, vel, aa, da, om, dom)
                    for m in range(6):
                        for i1 in range(3):
                            G6[m, i1] += aa[m, i1]
                            for l in range(3): H6[m, l, i1] += da[m, l, i1]
                        for i1 in range(3):
                            LG[m, i1] += wj[1 + i1] * I6[m] + wj[0] * G6[m, i1]
                            for l in range(3): LH[m, l, i1] += wj[4 + SY[l, i1]] * I6[m] + wj[1 + l] * G6[m, i1] + wj[1 + i1] * G6[m, l] + wj[0] * H6[m, l, i1]
                if not tie: continue
                for gi in range(2 if two and b == 1 else 1):
                    sl = ns if gi else b
                    for k in range(3): xg[k] = x[k] + gi * s2[k]; yg[k] = y[k] + gi * s2[k]
                    nu = 0; nc = cuts(yg, xg, h, ts)
                    for s in range(nc - 1):
                        dt = ts[s + 1] - ts[s]
                        for k in range(3): cel[k] = int(np.floor((yg[k] + .5 * (ts[s] + ts[s + 1]) * r[k]) / h))
                        for q in range(len(G4x)):
                            t = ts[s] + dt * G4x[q]; wt = dt * G4w[q]
                            for k in range(3): z[k] = yg[k] + t * r[k]
                            ev(z, h, M, cel, ids, com, g, dg, hg); ids += gi * 3 * M ** 3
                            for m in range(54):
                                k = loc[ids[m]]; c = com[m]
                                if not used[k]: used[k] = True; ul[nu] = k; nu += 1; I0[k] = 0; I1[k] = 0; I2[k] = 0
                                I0[k] += wt * r[c] * g[m]; a1 = wt * t; a2 = wt * t * t
                                for i1 in range(3):
                                    if i1 != c:
                                        I1[k, i1] += a1 * r[c] * dg[m, i1]; I1[k, c] -= a1 * r[i1] * dg[m, i1]
                                for i1 in range(3):
                                    for l in range(i1, 3):
                                        # second derivatives d_l d_i of the integral, without d_l a_i
                                        if i1 != c and l != c: v = a2 * r[c] * hg[m, SY[l, i1]]
                                        else:
                                            # by symmetry use the form with index i = c: (dl a_i - at x) handled below
                                            e = i1 if i1 != c else l
                                            if e == c: v = 0.
                                            else: v = a1 * dg[m, e] + a2 * r[c] * hg[m, SY[e, c]]
                                        I2[k, SY[l, i1]] += v
                                        if i1 == c and l == c:
                                            for q1 in range(3):
                                                if q1 != c: I2[k, SY[c, c]] -= a2 * r[q1] * hg[m, SY[c, q1]]
                    for j in range(nu):
                        k = ul[j]; used[k] = False
                        for i1 in range(3):
                            gp[sl, k, i1] += wj[1 + i1] * I0[k] + wj[0] * I1[k, i1]
                            for l in range(i1, 3):
                                s_ = SY[l, i1]; hp[sl, k, s_] += wj[4 + s_] * I0[k] + wj[1 + i1] * I1[k, l] + wj[1 + l] * I1[k, i1] + wj[0] * I2[k, s_]
                    # terms at the end point x: grad I = a(x) + ..., d_i d_l I = d_l a_i(x) + ... with (i, l) = (c, c) or (i, l) both not c -> 0, (e, c) -> 0 in the chosen form
                    for k in range(3): cel[k] = int(np.floor(xg[k] / h))
                    ev(xg, h, M, cel, ids, com, g, dg, hg); ids += gi * 3 * M ** 3
                    for m in range(54):
                        k = loc[ids[m]]; c = com[m]
                        gp[sl, k, c] += wj[0] * g[m]
                        for l in range(3): hp[sl, k, SY[l, c]] += wj[1 + l] * g[m] * (2. if l == c else 1.)
                        hp[sl, k, c] += wj[0] * dg[m, c]
        for k in range(3): cel[k] = int(np.floor(x[k] / h))
        ev(x, h, M, cel, ids, com, g, dg, hg)
        if two and act[1]:
            for k in range(3): xg[k] = x[k] + s2[k]; cel[k] = int(np.floor(xg[k] / h))
            ev(xg, h, M, cel, ids2, com2, g2, dg2, hg2); ids2 += 3 * M ** 3
        sw = np.sqrt(w[p] * mu); sm = np.sqrt(w[p] * rd)
        for f in range(nf):
            if ftyp[f] == 0:
                S[:] = 0; S[0] = 1
                for b in range(ns): S -= H[b]
            else:
                b = fsol[f]
                if not act[b]: continue
                t1[:] = -H[b]; t1[0] += 1
                if ftyp[f] == 1: jm(H[b], t1, S)
                else:
                    L = fL[f]; ex = np.exp(-ds[b, 0] / L); jf(ds[b], (ds[b, 0] + L * np.expm1(-ds[b, 0] / L)) / D, (1 - ex) / D, ex / L / D, t1); jm(H[b], t1, S)
                if ffc[f] >= 10: jm(S, nj[b, ffc[f] - 10], t2); S[:] = t2
                elif ftyp[f] == 2:
                    if ffc[f] >= 0:
                        face(Ps[p], boxes[b - 1], ffc[f], Q, t2)
                        if t2[0] == 0: continue
                        jm(S, t2, t1); S[:] = t1
            for i1 in range(3):
                for l in range(3): hs[i1, l] = S[4 + SY[i1, l]]
            on2 = two and ftyp[f] > 0 and fsol[f] == 1
            ids_, com_, g_, dg_, hg_ = (ids2, com2, g2, dg2, hg2) if on2 else (ids, com, g, dg, hg)
            for m in range(54):
                c = com_[m]; col = colL[f, loc[ids_[m]]]
                if col < 0: continue
                for i1 in range(3):
                    u[i1] = 0
                    for q in range(3): du[q, i1] = 0
                    if i1 == c: continue
                    l = 3 - i1 - c; e = LC[i1, l, c]
                    u[i1] = e * (S[1 + l] * g_[m] + S[0] * dg_[m, l])
                    for q in range(3): du[q, i1] = e * (hs[q, l] * g_[m] + S[1 + l] * dg_[m, q] + S[1 + q] * dg_[m, l] + S[0] * hg_[m, SY[q, l]])
                put(R, 9 * p, col, u, du, sw, sm, r2_)
            for b in range(ns):
                if not act[b] or (ftyp[f] > 0 and fsol[f] != b): continue
                if ftyp[f] == 0: T[:] = -H[b]
                else: T[:] = S
                for i1 in range(3):
                    for l in range(3): TT[i1, l] = T[4 + SY[i1, l]]
                for kind in range(2):
                    for m in range(nL if kind == 0 else nA):
                        col = colL[f, m] if kind == 0 else colA[f, m]
                        if col < 0: continue
                        G = gp[ns if on2 else b, m] if kind == 0 else ga[b, m]; HH = hp[ns if on2 else b, m] if kind == 0 else ha[b, m]
                        if G[0] == 0 and G[1] == 0 and G[2] == 0 and HH[0] == 0 and HH[1] == 0 and HH[2] == 0: continue
                        for i1 in range(3):
                            l = (i1 + 1) % 3; k = (i1 + 2) % 3
                            u[i1] = G[l] * T[1 + k] - G[k] * T[1 + l]
                            for q in range(3): du[q, i1] = HH[SY[q, l]] * T[1 + k] + G[l] * TT[q, k] - HH[SY[q, k]] * T[1 + l] - G[k] * TT[q, l]
                        put(R, 9 * p, col, u, du, sw, sm, r2_)
        if act[1]:
            rigid(x, cen, vel, aa, da, om, dom); T[:] = H[1]
            for m in range(6):
                for i1 in range(3):
                    l = (i1 + 1) % 3; k = (i1 + 2) % 3; G = LG[m]; HM = LH[m]
                    u[i1] = T[1 + l] * aa[m, k] - T[1 + k] * aa[m, l] + T[0] * om[m, i1] + G[l] * T[1 + k] - G[k] * T[1 + l]
                    for q in range(3):
                        du[q, i1] = (T[4 + SY[q, l]] * aa[m, k] + T[1 + l] * da[m, q, k] - T[4 + SY[q, k]] * aa[m, l] - T[1 + k] * da[m, q, l] + T[1 + q] * om[m, i1] + T[0] * dom[m, q, i1]
                                     + HM[q, l] * T[1 + k] + G[l] * T[4 + SY[q, k]] - HM[q, k] * T[1 + l] - G[k] * T[4 + SY[q, l]])
                put(R0, 9 * p, m, u, du, sw, sm, r2_)


@nb.njit(**J)
def put(R, o, col, u, du, sw, sm, r2_):
    for i in range(3): R[o + i, col] += sm * u[i]; R[o + 3 + i, col] += sw * r2_ * du[i, i]
    R[o + 6, col] += sw * (du[0, 1] + du[1, 0]); R[o + 7, col] += sw * (du[0, 2] + du[2, 0]); R[o + 8, col] += sw * (du[1, 2] + du[2, 1])


@nb.njit(**J)
def rigid(x, cen, V, a, da, om, dom):
    """Potentials of three slides V[m] and three spins V[m] about cen: a, da[l,i] = d_l a_i, curl, d_l curl_i."""
    y0, y1, y2 = x[0] - cen[0], x[1] - cen[1], x[2] - cen[2]; y = (y0, y1, y2); q = y0 * y0 + y1 * y1 + y2 * y2
    for m in range(3):
        U = V[m]
        for i in range(3):
            j = (i + 1) % 3; k = (i + 2) % 3
            a[m, i] = .5 * (U[j] * y[k] - U[k] * y[j]); om[m, i] = U[i]; da[m, i, i] = 0; da[m, k, i] = .5 * U[j]; da[m, j, i] = -.5 * U[k]
            a[m + 3, i] = -.5 * q * U[i]; om[m + 3, i] = U[j] * y[k] - U[k] * y[j]
            for l in range(3): da[m + 3, l, i] = -y[l] * U[i]; dom[m, l, i] = 0
            dom[m + 3, i, i] = 0; dom[m + 3, k, i] = U[j]; dom[m + 3, j, i] = -U[k]


@nb.njit(**J)
def insert(ptr, idx, dat, cols, A, pos):
    for i in range(len(cols)):
        r = cols[i]
        for q in range(ptr[r], ptr[r + 1]): pos[idx[q]] = q
        for j in range(len(cols)): dat[pos[cols[j]]] += A[i, j]


def gauss(n): x, w = np.polynomial.legendre.leggauss(n); return (x + 1) / 2, w / 2


@nb.njit(cache=True)
def squeeze_(ptr, idx, dat, new):
    q = 0; r = 0; lo = 0
    for i in range(len(ptr) - 1):
        hi = ptr[i + 1]
        if new[i] >= 0:
            for k in range(lo, hi):
                if new[idx[k]] >= 0: idx[q] = new[idx[k]]; dat[q] = dat[k]; q += 1
            r += 1; ptr[r] = q
        lo = hi
    return q


def squeeze(K, live):
    """Drop dead rows and columns in place."""
    new = np.full(len(live), -1); m = int(live.sum()); new[live] = np.arange(m); q = squeeze_(K.indptr, K.indices, K.data, new); return sp.csr_matrix((K.data[:q], K.indices[:q], K.indptr[:m + 1]), (m, m), copy=False)


def side(Ps, bx, f): a = f // 2; return bool((Ps[:, a] > bx[3 + a]).any() if f % 2 else (Ps[:, a] < bx[a]).any())


def quad(room, boxes, h, n, planes, grade, old=(), pl2=None, edge=False):
    """Pieces of the water: cut at lattice planes (or every h), at the planes of all faces, and near a wall at the distances in grade, across that wall only."""
    br = []; ab = np.concatenate([boxes, old]) if len(old) else boxes
    for a in range(3):
        b = np.r_[room[a], room[3 + a], ab[:, a], ab[:, 3 + a]]
        if planes is not None: b = np.r_[b, [v for v in planes[a] if room[a] < v < room[3 + a]]]
        b = np.sort(b); keep = [b[0]]
        for v in b[1:]:
            if v - keep[-1] > 1e-7: keep.append(v)
        b = np.array(keep)
        br.append(np.unique(np.concatenate([np.linspace(p, q, int(np.ceil((q - p) / h - 1e-9)) + 1) for p, q in zip(b[:-1], b[1:])])))
    lo = np.stack(np.meshgrid(*[b[:-1] for b in br], indexing="ij"), -1).reshape(-1, 3); hi = np.stack(np.meshgrid(*[b[1:] for b in br], indexing="ij"), -1).reshape(-1, 3); c = (lo + hi) / 2; wet = np.ones(len(c), bool)
    for b in boxes: wet &= ~np.all((c > b[:3]) & (c < b[3:]), 1)
    L, H, C = [], [], []; e = 1e-9
    for p, q, m in zip(lo[wet], hi[wet], c[wet]):
        cs = []
        for a in range(3):
            v = []
            for g in grade:
                v += [(room[a] + g, g), (room[3 + a] - g, g)]
                for b in ab:
                    if max(0., *[max(p[k] - b[3 + k], b[k] - q[k]) for k in range(3) if k != a]) < g:
                        if p[a] > b[3 + a] - e: v.append((b[3 + a] + g, g))
                        if q[a] < b[a] + e: v.append((b[a] - g, g))
                        if edge and p[a] > b[a] - e and q[a] < b[3 + a] + e: v += [(b[a] + g, g), (b[3 + a] - g, g)]
            bb = ab[0]
            if pl2 is not None and max(max(p[k] - bb[3 + k], bb[k] - q[k]) for k in range(3)) < pl2[a][0] - 1e-9: v += [(x, 1e-6) for x in pl2[a][1]]
            k = [p[a]]
            for x, g in sorted(v):
                if x - k[-1] > .3 * g and q[a] - x > .3 * g: k.append(x)
            cs.append(np.array(k + [q[a]]))
        for I in np.ndindex(*[len(k) - 1 for k in cs]): L.append([cs[a][I[a]] for a in range(3)]); H.append([cs[a][I[a] + 1] for a in range(3)]); C.append(m)
    lo, hi = np.array(L), np.array(H); x, w = gauss(n)
    X = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3); W = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    return lo[:, None] + (hi - lo)[:, None] * X[None], np.prod(hi - lo, 1)[:, None] * W[None], np.array(C)


def quadball(room, b, h, n, grade):
    """Water between two spheres, pieces in (share of the way, cosine, angle)."""
    c0, R, c1, r = room[:3], room[3], b[:3], b[3]; gm = R - r + np.linalg.norm(c0 - c1); g0 = max(R - r - np.linalg.norm(c0 - c1), 1e-3); s = {0., 1.}
    for g in list(grade) + [.5 * h]:
        for q in {g / gm, min(.5, g / g0)}: s |= {q, 1 - q}
    s = sorted(s); k = [0.]
    for v in s[1:]:
        if v - k[-1] > .3 * min(v, 1 - k[-1]) * .5: k.append(v)
    k[-1] = 1.; s = np.array(k); s = np.unique(np.concatenate([np.linspace(p, q, int(np.ceil((q - p) * gm / h - 1e-9)) + 1) for p, q in zip(s[:-1], s[1:])]))
    nu = max(4, int(np.ceil(2 * R / h))); mu = np.linspace(-1, 1, nu + 1); ph = np.linspace(0, 2 * np.pi, 2 * nu + 1); br = [s, mu, ph]; x, w = gauss(n)
    lo = np.stack(np.meshgrid(*[q[:-1] for q in br], indexing="ij"), -1).reshape(-1, 3); hi = np.stack(np.meshgrid(*[q[1:] for q in br], indexing="ij"), -1).reshape(-1, 3)
    X = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3); W = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel(); X = lo[:, None] + (hi - lo)[:, None] * X[None]; W = np.prod(hi - lo, 1)[:, None] * W[None]

    def mp(q): s, m, p = q[..., 0], q[..., 1], q[..., 2]; e = np.stack([np.sqrt(1 - m * m) * np.cos(p), np.sqrt(1 - m * m) * np.sin(p), m], -1); a = r + s * (R - r); return c1 + s[..., None] * (c0 - c1) + a[..., None] * e, a * a * ((R - r) + e @ (c0 - c1))
    Y, j = mp(X); C, _ = mp((lo + hi) / 2); return Y, W * j, C


def anchors(room, solids, h, D, ball=False):
    """Weight lattices that ride with each solid; every node hangs on its nearest wall point; nodes with one wall point share a weight."""
    go, gd, gn, goff, ganc, ya, asol = [], [], [], [], [], [], []; off = 0
    for b, bx in enumerate([None] + solids):
        if ball: cb, rb = (room[:3], room[3]) if b == 0 else (bx[0][:3], bx[0][3])
        lo, hi = (cb - rb, cb + rb) if ball else (room[:3], room[3:]) if b == 0 else (np.min([q[:3] for q in bx], 0), np.max([q[3:] for q in bx], 0))
        k = np.maximum(1, np.round((hi - lo) / h)).astype(int); d = (hi - lo) / k; m = 3 if b == 0 else 5 + int(np.ceil(1.01 * D / d.min()))
        o = lo - m * d; n = k + 2 * m + 1; key = {}; tab = np.empty(n, np.int64)
        for I in np.ndindex(*n):
            y = o + np.array(I) * d
            if ball: v = y - cb; l = np.linalg.norm(v); z = cb + rb * (v / l if l > 1e-9 else np.array([0., 0., 1.]))
            elif b == 0:
                z = np.clip(y, lo, hi)
                if np.all(z == y) and not np.any((np.abs(y - lo) < 1e-9) | (np.abs(y - hi) < 1e-9)):
                    q = np.r_[y - lo, hi - y].round(9); a = int(np.argmin(q)); z[a % 3] = lo[a % 3] if a < 3 else hi[a % 3]
            else:
                zs = [np.clip(y, q[:3], q[3:]) for q in bx]; j = int(np.argmin([round(float(np.sum((z - y) ** 2)), 9) for z in zs])); z = zs[j].copy(); q = bx[j]
                if np.all((y > q[:3] + 1e-9) & (y < q[3:] - 1e-9)):
                    s = np.r_[y - q[:3], q[3:] - y].round(9); a = int(np.argmin(s)); z[a % 3] = q[a % 3] if a < 3 else q[3 + a % 3]
            t = tuple(np.round(z, 7) + 0.)
            if t not in key: key[t] = len(ya); ya.append(z); asol.append(b)
            tab[I] = key[t]
        go.append(o); gd.append(d); gn.append(n); goff.append(off); ganc.append(tab.ravel()); off += tab.size
    return np.array(go), np.array(gd), np.array(gn, np.int64), np.array(goff, np.int64), np.concatenate(ganc), np.array(ya), np.array(asol)


class Space:
    """room: 6 numbers; solids: list of lists of boxes; lattice cell h turned by Q, x_lattice = Q x + shift."""

    def __init__(s, room, solids, h, Q=np.eye(3), shift=(0, 0, 0), fields=("chi",), n=3, tie=True, eps=0., mu=1., rho=0., grade=(), reach=2., threads=4, most=300, turned=None, sub=1., edge=False, lam=None, keep=None, lift=True, dens=1., ball=False, smo=True, Ls=(), old=None, V=None, carry=None):
        room = np.array(room, float); boxes = np.array([q for b in solids for q in b], float); bsol = np.array([i + 1 for i, b in enumerate(solids) for q in b]); solids = [[np.array(q, float) for q in b] for b in solids]
        ns = len(solids) + 1; D = reach * h; Q = np.array(Q, float); turned = np.abs(Q - np.eye(3)).max() > 1e-12 if turned is None else turned
        rb = np.r_[room[:3] - room[3], room[:3] + room[3]] if ball else room; cor = np.array([[rb[3 * i], rb[1 + 3 * j], rb[2 + 3 * k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ Q.T
        shift = np.array(shift, float) - np.floor(cor.min(0) / (2 * h) + 1e-9) * 2 * h; n_c = int(np.ceil((cor + shift).max() / h - 1e-9)); n_c += n_c % 2 + (0 if carry is None else 4)
        s.two = two = carry is not None; s.s2 = s2 = np.zeros(3) if carry is None else np.asarray(carry, float) + 2 * h; s.threads = threads; s.h, s.M = h, n_c + 3; M = s.M; s.n_c = n_c
        planes = None if turned else [np.arange(n_c + 1) * h - shift[a] for a in range(3)]
        pl2 = None if carry is None or planes is None else [(D, [k * h - shift[a] - s2[a] for k in range(n_c + 3)]) for a in range(3)]; X, W, cE = (quadball(room, boxes[0], h * sub, n, grade) if ball else quad(room, boxes, h * sub, n, planes, grade, [] if old is None else old.boxes, pl2, edge)); s.room, s.boxes, s.bsol = room, boxes, bsol
        ftyp, fsol, fL, ffc = [], [], [], []; s.ball = ball; s.geo = geo = 1 if ball else (2 if smo else 0); Ls = list(Ls)
        for f in fields:
            if f == "chi": ftyp.append(0); fsol.append(0); fL.append(0.); ffc.append(-1)
            elif f == "film":
                for b in range(ns): ftyp.append(1); fsol.append(b); fL.append(0.); ffc.append(-1)
            elif f[-1] in "01" or f[-2] in "01":
                m = f[-1] if f[-1] in "cn" else ""; g = f[:-1] if m else f; b = int(g[-1]); cp = [-1, 10, 11, 12][(1 if m == "n" else 0):(4 if m else 1)]
                for L in (Ls if g[:-1] == "lay" else [0.]):
                    for k in cp: ftyp.append(2 if g[:-1] == "lay" else 1); fsol.append(b); fL.append(L); ffc.append(k)
            else:
                for b in range(ns):
                    for L in Ls:
                        for k in (range(6) if b > 0 and f == "layf" else [-1]): ftyp.append(2); fsol.append(b); fL.append(L); ffc.append(k)
        s.ftyp, s.fsol = np.array(ftyp), np.array(fsol); s.fg = (s.ftyp > 0) & (s.fsol == 1) & two; fL = np.array(fL); s.ffc = ffc = np.array(ffc); nf = len(ftyp); s.nf = nf
        go, gd, gn, goff, ganc, yas, s.asol = anchors(room, solids, h / dens, D, ball); s.ya = yas @ Q.T + shift; na = len(yas); s.na = na; s.ns = ns
        s.cen0 = solids[0][0][:3].copy() if ball else (np.min([q[:3] for q in solids[0]], 0) + np.max([q[3:] for q in solids[0]], 0)) / 2; s.cen = Q @ s.cen0 + shift; vel = Q.T.copy()
        cl = np.floor((cE @ Q.T + shift) / h + 1e-9).astype(int); key = (cl[:, 0] * M + cl[:, 1]) * M + cl[:, 2]; o = np.argsort(key, kind="stable"); ne = max(1, most // n ** 3)
        groups = []; cut = np.r_[0, np.nonzero(np.diff(key[o]))[0] + 1, len(o)]
        for p, q in zip(cut[:-1], cut[1:]):
            for r in range(p, q, ne): groups.append(o[r:min(q, r + ne)])
        s.npts = X.shape[0] * X.shape[1]; Q = np.ascontiguousarray(Q); gg = (go, gd, gn, goff, ganc, s.ya)
        M3 = M ** 3; s.nl = 3 * M3; ND = nf * s.nl + nf * na; s.ND = ND
        import threading; tl = threading.local(); lock = threading.Lock()

        def pre(G):
            if not hasattr(tl, "fm"): tl.fm = np.zeros(6 * M3, np.int64); tl.cm = np.zeros(2 * M3, np.int64); tl.fl = np.empty(6 * M3, np.int64); tl.cl = np.empty(2 * M3, np.int64); tl.al = np.empty(na, np.int64); tl.am = np.zeros(na, bool)
            Ps = np.ascontiguousarray(X[G].reshape(-1, 3)); P = np.ascontiguousarray(Ps @ Q.T + shift)
            a, c, b, an = touch(P, Ps, h, M, tie, geo, room, boxes, bsol, ns, D, Q, *gg, na, tl.fm, tl.cm, tl.fl, tl.cl, tl.al, tl.am, s.two, s.s2)
            fl = tl.fl[:a].copy(); fmk = tl.fm[fl]; cl_ = tl.cl[:c].copy(); cmk = tl.cm[cl_]; al = tl.al[:b].copy(); tl.fm[fl] = 0; tl.cm[cl_] = 0; tl.am[al] = False
            cols = []; ce = []
            for f in range(nf):
                if ftyp[f] == 0: m = np.ones(a, bool); ma = np.ones(b, bool); mc = np.ones(c, bool)
                elif an >> fsol[f] & 1 and (ffc[f] < 0 or ffc[f] >= 10 or side(Ps, boxes[fsol[f] - 1], ffc[f])): k = 1 | 2 << fsol[f]; m = fmk & k > 0; ma = s.asol[al] == fsol[f]; mc = cmk & k > 0
                else: m = np.zeros(a, bool); ma = np.zeros(b, bool); mc = np.zeros(c, bool)
                m = m & ((fl >= 3 * M3) == s.fg[f]); mc = mc & ((cl_ >= M3) == s.fg[f]); cols.append((m, ma)); ce.append(f * M3 + cl_[mc] % M3)
            dof = np.concatenate([f * s.nl + fl[m] % s.nl for f, (m, _) in enumerate(cols)] + [nf * s.nl + f * na + al[ma] for f, (_, ma) in enumerate(cols)])
            return fl, al, cols, np.unique(np.concatenate(ce)), dof
        with ThreadPoolExecutor(threads) as ex: info = list(ex.map(pre, groups))
        tch = np.zeros(ND, bool)
        for i in info: tch[i[4]] = True
        act = np.nonzero(tch)[0]; s.new = np.full(ND, -1); s.new[act] = np.arange(len(act)); nd = len(act)
        gp = np.r_[0, np.cumsum([len(i[4]) for i in info])]; B = sp.csr_matrix((np.ones(gp[-1], np.float32), s.new[np.concatenate([i[4] for i in info])], gp), (len(info), nd))
        Kp = (B.T @ B).tocsr(); ptr, idx = Kp.indptr, Kp.indices; dat = np.zeros(len(idx)); del Kp
        s.keep = keep; s.clock = np.zeros(4); s.work = np.zeros(4); s.b = np.zeros((nd, 6)); s.E0 = np.zeros((6, 6)); nv = 1 if old is None else V[1].shape[1]; s.g = np.zeros((nd, nv)); s.f0 = np.zeros((6, nv)); s.uo2 = 0.; s.vol = W.sum()

        def one(j):
            G = groups[j]; fl, al, cols, _, dof = info[j]; c0 = time.perf_counter()
            if not hasattr(tl, "loc"): tl.loc = np.full(6 * M3, -1); tl.aloc = np.full(na, -1); tl.pos = np.zeros(nd, np.int64)
            Ps = np.ascontiguousarray(X[G].reshape(-1, 3)); P = np.ascontiguousarray(Ps @ Q.T + shift); w = W[G].ravel()
            tl.loc[fl] = np.arange(len(fl)); tl.aloc[al] = np.arange(len(al)); cL = np.full((nf, len(fl)), -1); cA = np.full((nf, len(al)), -1); k = 0
            for f in range(nf): m = cols[f][0]; cL[f, m] = np.arange(k, k + m.sum()); k += m.sum()
            for f in range(nf): m = cols[f][1]; cA[f, m] = np.arange(k, k + m.sum()); k += m.sum()
            R = np.zeros((9 * len(P), k)); R0 = np.zeros((9 * len(P), 6))
            rows(P, Ps, w, h, M, tie, geo, room, boxes, bsol, ns, D, Q, *gg, na, s.ftyp, s.fsol, fL, s.ffc, tl.loc, len(fl), tl.aloc, len(al), cL, cA, mu, rho, s.cen, vel, R, R0, lift, two, s2)
            c1 = time.perf_counter(); A = R.T @ R; b0 = R.T @ R0; e0 = R0.T @ R0; nw = s.new[dof]
            c2 = time.perf_counter(); g = f0 = uo2 = 0.
            if old is not None:
                uo = old.at(Ps, np.ascontiguousarray(Ps @ old.Q.T + old.shift)) * np.sqrt(w * rho)[:, None, None]; r = np.zeros((9 * len(P), nv))
                for k in range(3): r[k::9] = uo[:, k]
                g = R.T @ r; f0 = R0.T @ r; uo2 = (r * r).sum(0)
            c3 = time.perf_counter()
            with lock: s.g[nw] += g; s.f0 += f0; s.uo2 += uo2; s.b[nw] += b0; s.E0 += e0; insert(ptr, idx, dat, nw, A, tl.pos); s.clock += [c1 - c0, c2 - c1, c3 - c2, time.perf_counter() - c3]; s.work += [len(P), len(P) * k, 9 * len(P) * k * k, k * k]
            if s.keep is not None: s.keep.append((G, R, R0, dof))
        s.D, s.Q, s.shift, s.gg, s.fL, s.tie, s.lift, s.vel = D, Q, shift, gg, fL, tie, lift, vel; s.tl2 = threading.local()
        if old is not None: old.V = np.asarray(V[0], float); old.xf = np.zeros((old.ND, V[1].shape[1])); old.xf[old.act] = V[1]
        blas(1)
        with ThreadPoolExecutor(threads) as ex: list(ex.map(one, range(len(groups))))
        blas(threads)
        if eps > 0:
            A = epsmat(h) * eps * (mu + rho * (h if lam is None else lam) ** 2); ce = np.unique(np.concatenate([i[3] for i in info])); pos = np.zeros(nd, np.int64); t = [np.empty(54, np.int64), np.empty(54, np.int64), np.empty(54), np.empty((54, 3)), np.empty((54, 6))]
            for c in ce:
                f, c = divmod(c, M3); cel = np.array([c // M // M, c // M % M, c % M]); ev(cel * h + h / 2, h, M, cel, *t); insert(ptr, idx, dat, s.new[f * s.nl + t[0]], A, pos)
        K = sp.csr_matrix((dat, idx, ptr), (nd, nd)); dg = K.diagonal(); s.ngroup = len(groups)
        live = dg > 1e-300
        if not live.all(): K = squeeze(K, live); s.b = s.b[live]; s.g = s.g[live]; act = act[live]; s.new[:] = -1; s.new[act] = np.arange(len(act))
        K.sort_indices(); s.K, s.act, s.nd = K, act, len(act); s.nphi = int((act >= nf * s.nl).sum())

    def at(s, Ps, P, full=False):
        """Speeds at points of the flow with coefficients s.xf and rigid motion s.V; inside the body the rigid speed."""
        V = s.V; out = np.repeat((V[:3] + np.cross(np.broadcast_to(V[3:], Ps.shape), Ps - s.cen0))[:, :, None], s.xf.shape[1], 2)
        bx = s.boxes[0]; wet = (np.linalg.norm(Ps - bx[:3], axis=1) > bx[3]) if s.ball else np.any((Ps < bx[:3]) | (Ps > bx[3:]), 1)
        if not wet.any(): return out
        tl = s.tl2; M3 = s.M ** 3; na = s.na
        if not hasattr(tl, "fm"): tl.fm = np.zeros(6 * M3, np.int64); tl.cm = np.zeros(2 * M3, np.int64); tl.fl = np.empty(6 * M3, np.int64); tl.cl = np.empty(2 * M3, np.int64); tl.al = np.empty(na, np.int64); tl.am = np.zeros(na, bool); tl.loc = np.full(6 * M3, -1); tl.aloc = np.full(na, -1)
        Ps, P = np.ascontiguousarray(Ps[wet]), np.ascontiguousarray(P[wet]); a, c, b, an = touch(P, Ps, s.h, s.M, s.tie, s.geo, s.room, s.boxes, s.bsol, s.ns, s.D, s.Q, *s.gg, na, tl.fm, tl.cm, tl.fl, tl.cl, tl.al, tl.am, s.two, s.s2)
        fl = tl.fl[:a].copy(); al = tl.al[:b].copy(); tl.fm[fl] = 0; tl.cm[tl.cl[:c]] = 0; tl.am[al] = False; tl.loc[fl] = np.arange(a); tl.aloc[al] = np.arange(b); nf = s.nf
        dof = np.concatenate([f * s.nl + fl % s.nl for f in range(nf)] + [nf * s.nl + f * na + al for f in range(nf)]); x = s.xf[dof]; x[:nf * a][((fl >= s.nl)[None] != s.fg[:, None]).ravel()] = 0; ok = np.nonzero(x.any(1))[0]; col = np.full(len(dof), -1); col[ok] = np.arange(len(ok))
        R = np.zeros((9 * len(P), len(ok))); R0 = np.zeros((9 * len(P), 6))
        rows(P, Ps, np.ones(len(P)), s.h, s.M, s.tie, s.geo, s.room, s.boxes, s.bsol, s.ns, s.D, s.Q, *s.gg, na, s.ftyp, s.fsol, s.fL, s.ffc, tl.loc, a, tl.aloc, b, col[:nf * a].reshape(nf, a), col[nf * a:].reshape(nf, b), 1., 1., s.cen, s.vel, R, R0, s.lift, s.two, s.s2)
        u = (R @ x[ok] + (R0 @ V)[:, None]).reshape(len(P), 9, -1)
        if full: return u
        out[wet] = np.einsum('pkj,ki->pij', u[:, :3], s.Q); return out

    def null(s, h=None, M=None):
        """Predicted list: gradient of each lattice scalar of each field, with its anchor values; then one constant a solid and field."""
        h = h or s.h; M = M or s.M; c2 = round(h / s.h); r, c, v = [], [], []; n = np.arange(M ** 3).reshape(M, M, M); nl = 3 * M ** 3
        
        for F in range(s.nf):
            y = (s.ya + (s.s2 if s.fg[F] else 0)) / h; cel = np.floor(y + 1e-13).astype(int); f = y - cel; bv = np.stack([.5 * (1 - f) ** 2, .5 + f - f * f, .5 * f * f], -1)
            for a in range(3):
                st = M ** (2 - a); q = n.ravel(); r += [F * nl + a * M ** 3 + q]; c += [q + F * M ** 3]; v += [np.full(len(q), 1 / h)]
                q = np.take(n, np.arange(M - 1), a).ravel(); r += [F * nl + a * M ** 3 + q + st]; c += [q + F * M ** 3]; v += [np.full(len(q), -1 / h)]
            k = np.nonzero((s.ftyp[F] == 0) | (s.asol == s.fsol[F]))[0]
            for i in np.ndindex(3, 3, 3):
                w = bv[k, 0, i[0]] * bv[k, 1, i[1]] * bv[k, 2, i[2]]; q = ((cel[k, 0] + i[0]) * M + cel[k, 1] + i[1]) * M + cel[k, 2] + i[2]
                r += [s.nf * nl + F * s.na + k]; c += [F * M ** 3 + q]; v += [w]
            for b in (range(s.ns) if s.ftyp[F] == 0 else [s.fsol[F]]):
                k = np.nonzero(s.asol == b)[0]; r += [s.nf * nl + F * s.na + k]; c += [np.full(len(k), s.nf * M ** 3 + F * s.ns + b)]; v += [np.ones(len(k))]
        Z = sp.coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (s.nf * nl + s.nf * s.na, s.nf * M ** 3 + s.nf * s.ns)).tocsr()
        return Z


def epsmat(h):
    x, w = gauss(3); A = np.zeros((54, 54)); t = [np.empty(54, np.int64), np.empty(54, np.int64), np.empty(54), np.empty((54, 3)), np.empty((54, 6))]; c0 = np.zeros(3, np.int64)
    for i, j, k in np.ndindex(3, 3, 3):
        ev(np.array([x[i], x[j], x[k]]) * h, h, 9, c0, *t); com, hg = t[1], t[4]; G = np.zeros((9, 54))
        for m in range(54):
            for a in range(3):
                if a != com[m]:
                    l = 3 - a - com[m]
                    for q in range(3): G[3 * q + a, m] = LC[a, l, com[m]] * hg[m, SY[q, l]]
        A += G.T @ G * w[i] * w[j] * w[k] * h ** 3
    return A
