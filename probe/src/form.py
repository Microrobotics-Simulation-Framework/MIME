"""Extended from an earlier second code: distance as an integral over the walls, wall shapes in copies.
Curl-of-potential functions with line-integral ties to anchors on the walls: rows of velocity and strain, assembly."""
import numpy as np, numba as nb, scipy.sparse as sp
from concurrent.futures import ThreadPoolExecutor
SY = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])
G4x, G4w = np.polynomial.legendre.leggauss(4); G4x = (G4x + 1) / 2; G4w = G4w / 2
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


MO = [(i, j, k) for o in range(4) for i in range(o, -1, -1) for j in range(o - i, -1, -1) for k in [o - i - j]]
_ix = {m: n for n, m in enumerate(MO)}
PR = np.array([(a, b, _ix[tuple(np.add(MO[a], MO[b]))]) for a in range(20) for b in range(20) if sum(MO[a]) + sum(MO[b]) <= 3])
E1 = np.array([_ix[(1, 0, 0)], _ix[(0, 1, 0)], _ix[(0, 0, 1)]])
_e = np.eye(3, dtype=int); _p = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
def _f(m): return np.prod([[1, 1, 2, 6][v] for v in m])
D1 = np.array([_ix[tuple(_e[k])] for k in range(3)])
D2 = np.array([[_ix[tuple(_e[k] + _e[l])] for l in range(3)] for k in range(3)]); F2 = np.array([[float(_f(_e[k] + _e[l])) for l in range(3)] for k in range(3)])
D3 = np.array([[_ix[tuple(_e[k] + _e[a] + _e[b])] for a, b in _p] for k in range(3)]); F3 = np.array([[float(_f(_e[k] + _e[a] + _e[b])) for a, b in _p] for k in range(3)])


@nb.njit(**J)
def tm(a, b, o):
    o[:] = 0
    for q in range(len(PR)): o[PR[q, 2]] += a[PR[q, 0]] * b[PR[q, 1]]


@nb.njit(**J)
def tf(a, f0, f1, f2, f3, o):
    """f(a) for a Taylor polynomial a: f0..f3 value and slopes of f at a[0]."""
    d = a.copy(); d[0] = 0.; u = np.empty(20); v = np.empty(20); tm(d, d, u); tm(u, d, v)
    for i in range(20): o[i] = f1 * d[i] + f2 / 2 * u[i] + f3 / 6 * v[i]
    o[0] = f0


@nb.njit(**J)
def walls(x, fc, fs, b, W):
    """Taylor numbers of (1 / 2 pi) x integral over solid b's walls of 1 / r^3: per rectangle and corner, atan(uv / (z r)) / z."""
    W[:] = 0; z = np.zeros(20); u = np.zeros(20); v = np.zeros(20); r = np.empty(20); q = np.empty(20); p = np.empty(20); t = np.empty(20); a = np.empty(20); iz = np.empty(20); z2 = np.empty(20); t2 = np.empty(20)
    for f in range(len(fc)):
        if fs[f] != b: continue
        c = int(fc[f, 0]); d = (c + 1) % 3; e = (c + 2) % 3
        z[:] = 0; z[0] = x[c] - fc[f, 1]; z[E1[c]] = 1.; tm(z, z, z2); w = z[0]; tf(z, 1 / w, -1 / w ** 2, 2 / w ** 3, -6 / w ** 4, iz)
        a[:] = 0
        for i in range(2):
            u[:] = 0; u[0] = fc[f, 2 + i] - x[d]; u[E1[d]] = -1.
            for j in range(2):
                v[:] = 0; v[0] = fc[f, 4 + j] - x[e]; v[E1[e]] = -1.; sg = 1. if i == j else -1.
                tm(u, u, t); tm(v, v, q)
                for k in range(20): t[k] += q[k] + z2[k]
                w = t[0]; tf(t, w ** .5, .5 * w ** -.5, -.25 * w ** -1.5, .375 * w ** -2.5, r)
                tm(z, r, q); tm(u, v, p); big = abs(p[0]) > abs(q[0])
                if big: t[:] = q; q[:] = p; p[:] = t
                w = q[0]; tf(q, 1 / w, -1 / w ** 2, 2 / w ** 3, -6 / w ** 4, t2); tm(p, t2, t); w = t[0]; g = 1 / (1 + w * w)
                tf(t, np.arctan(w), g, -2 * w * g * g, (6 * w * w - 2) * g ** 3, t2)
                if big:
                    a += -sg * t2; a[0] += sg * np.pi / 2 * (1. if w > 0 else -1.)
                else: a += sg * t2
        tm(a, iz, t); W += t / (2 * np.pi)


@nb.njit(**J)
def geom(x, fc, fs, ns, D, Q, H, ds, act, nj):
    """H_b (jets), distance d_b (jets) and its three slopes along the scene's axes (jets), act: solid within reach."""
    e = np.zeros((ns, 10)); t = np.empty(10); t2 = np.empty(10); E = np.zeros(10); W = np.empty(20); T = np.empty(20)
    for b in range(ns):
        walls(x, fc, fs, b, W); v = W[0]; tf(W, 1 / v, -1 / v ** 2, 2 / v ** 3, -6 / v ** 4, T)
        for o in range(2):
            Z = W if o == 0 else T; w = e[b] if o == 0 else ds[b]
            w[0] = Z[0]
            for k in range(3):
                w[1 + k] = Z[D1[k]]
                for l in range(k, 3): w[4 + SY[k, l]] = Z[D2[k, l]] * F2[k, l]
        for k in range(3):
            nj[b, k, 0] = T[D1[k]]
            for l in range(3): nj[b, k, 1 + l] = T[D2[k, l]] * F2[k, l]
            for l in range(6): nj[b, k, 4 + l] = T[D3[k, l]] * F3[k, l]
        E += e[b]
    jf(E, 1 / E[0], -1 / E[0] ** 2, 2 / E[0] ** 3, t2); E[:] = t2
    for b in range(ns):
        act[b] = ds[b, 0] < D; H[b] = 0
        if act[b]:
            jm(e[b], E, t2); r = t2[0]
            jf(t2, r * r * (3 - 2 * r), 6 * r * (1 - r), 6 - 12 * r, t)
            jm(ds[b], ds[b], t2); u = 1 - t2[0] / D ** 2; r2 = t2.copy()
            jf(r2, u ** 3, -3 * u * u / D ** 2, 6 * u / D ** 4, t2); jm(t, t2, H[b])
        jrot(H[b], Q); jrot(ds[b], Q)
        for k in range(3): jrot(nj[b, k], Q)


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
def touch(P, Ps, h, M, tie, fc, fs, ns, D, Q, go, gd, gn, goff, ganc, ya, na, fm, cm, fl, cl, al, am):
    """Lattice functions, cells and anchors met by a group of points. Masks: bit 0 the point, bit b+1 the lines of solid b."""
    H = np.empty((ns, 10)); ds = np.empty((ns, 10)); act = np.zeros(ns, np.bool_); nj = np.empty((ns, 3, 10)); amap = np.full(na, -1); an = np.empty(27, np.int64); W = np.empty((27, 10))
    ts = np.empty(200); cel = np.empty(3, np.int64); I = np.empty(3, np.int64); nf = nc = nA = 0; any_ = 0; mid = np.empty(3)
    for p in range(len(P)):
        geom(Ps[p], fc, fs, ns, D, Q, H, ds, act, nj)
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
                    ncut = cuts(ya[an[i]], P[p], h, ts)
                for s in range(ncut - 1):
                    for a in range(3):
                        mid[a] = P[p, a] if b < 0 else ya[an[i], a] + .5 * (ts[s] + ts[s + 1]) * (P[p, a] - ya[an[i], a])
                        cel[a] = int(np.floor(mid[a] / h))
                    ci = (cel[0] * M + cel[1]) * M + cel[2]; bit = 1 << (b + 1)
                    if cm[ci] & bit: continue
                    if cm[ci] == 0: cl[nc] = ci; nc += 1
                    cm[ci] |= bit
                    for c in range(3):
                        for i0 in range(27):
                            I[0] = i0 // 9; I[1] = i0 // 3 % 3; I[2] = i0 % 3
                            if I[c] == 0: continue
                            q = ((c * M + cel[0] + I[0]) * M + cel[1] + I[1]) * M + cel[2] + I[2]
                            if fm[q] == 0: fl[nf] = q; nf += 1
                            fm[q] |= bit
    return nf, nc, nA, any_


@nb.njit(**J)
def rows(P, Ps, w, h, M, tie, fc, fs, ns, D, Q, go, gd, gn, goff, ganc, ya, na, ftyp, fsol, fL, ffc, loc, nL, aloc, nA, colL, colA, mu, rd, cen, vel, R, R0, lift):
    """R: 9 rows a point (3 speeds times root density, 6 strains) by local columns; R0: the same for the six rigid motions of solid 1."""
    H = np.empty((ns, 10)); ds = np.empty((ns, 10)); act = np.zeros(ns, np.bool_); nj = np.empty((ns, 3, 10)); amap = np.full(na, -1); an = np.empty(27, np.int64); W = np.empty((27, 10)); ts = np.empty(200)
    ids = np.empty(54, np.int64); com = np.empty(54, np.int64); g = np.empty(54); dg = np.empty((54, 3)); hg = np.empty((54, 6)); cel = np.empty(3, np.int64); z = np.empty(3); r = np.empty(3)
    gp = np.zeros((ns, nL, 3)); hp = np.zeros((ns, nL, 6)); ga = np.zeros((ns, nA, 3)); ha = np.zeros((ns, nA, 6)); I0 = np.empty(nL); I1 = np.empty((nL, 3)); I2 = np.empty((nL, 6)); used = np.zeros(nL, np.bool_); ul = np.empty(nL, np.int64)
    nf = len(ftyp); S = np.empty(10); T = np.empty(10); t1 = np.empty(10); t2 = np.empty(10); du = np.zeros((3, 3)); u = np.zeros(3); hs = np.empty((3, 3)); HP = np.empty((3, 3)); TT = np.empty((3, 3))
    LG = np.zeros((6, 3)); LH = np.zeros((6, 3, 3)); aa = np.empty((6, 3)); da = np.empty((6, 3, 3)); om = np.empty((6, 3)); dom = np.zeros((6, 3, 3)); I6 = np.empty(6); G6 = np.empty((6, 3)); H6 = np.empty((6, 3, 3))
    r2_ = np.sqrt(2.)
    for p in range(len(P)):
        x = P[p]; geom(Ps[p], fc, fs, ns, D, Q, H, ds, act, nj)
        for b in range(ns):
            if not act[b]: continue
            gp[b] = 0; hp[b] = 0; ga[b] = 0; ha[b] = 0
            n = rho(Ps[p], b, go, gd, gn, goff, ganc, an, W, amap)
            if b == 1: LG[:] = 0; LH[:] = 0
            for i in range(n):
                wj = W[i]; jrot(wj, Q); la = aloc[an[i]]; y = ya[an[i]]
                for k in range(3): ga[b, la, k] = wj[1 + k]; r[k] = x[k] - y[k]
                for k in range(6): ha[b, la, k] = wj[4 + k]
                if b == 1 and lift:
                    I6[:] = 0; G6[:] = 0; H6[:] = 0
                    for q in range(4):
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
                nu = 0; nc = cuts(y, x, h, ts)
                for s in range(nc - 1):
                    dt = ts[s + 1] - ts[s]
                    for k in range(3): cel[k] = int(np.floor((y[k] + .5 * (ts[s] + ts[s + 1]) * r[k]) / h))
                    for q in range(4):
                        t = ts[s] + dt * G4x[q]; wt = dt * G4w[q]
                        for k in range(3): z[k] = y[k] + t * r[k]
                        ev(z, h, M, cel, ids, com, g, dg, hg)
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
                        gp[b, k, i1] += wj[1 + i1] * I0[k] + wj[0] * I1[k, i1]
                        for l in range(i1, 3):
                            s_ = SY[l, i1]; hp[b, k, s_] += wj[4 + s_] * I0[k] + wj[1 + i1] * I1[k, l] + wj[1 + l] * I1[k, i1] + wj[0] * I2[k, s_]
                # terms at the end point x: grad I = a(x) + ..., d_i d_l I = d_l a_i(x) + ... with (i, l) = (c, c) or (i, l) both not c -> 0, (e, c) -> 0 in the chosen form
                for k in range(3): cel[k] = int(np.floor(x[k] / h))
                ev(x, h, M, cel, ids, com, g, dg, hg)
                for m in range(54):
                    k = loc[ids[m]]; c = com[m]
                    gp[b, k, c] += wj[0] * g[m]
                    for l in range(3): hp[b, k, SY[l, c]] += wj[1 + l] * g[m] * (2. if l == c else 1.)
                    hp[b, k, c] += wj[0] * dg[m, c]
        for k in range(3): cel[k] = int(np.floor(x[k] / h))
        ev(x, h, M, cel, ids, com, g, dg, hg)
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
                if ffc[f] >= 0: jm(S, nj[b, ffc[f]], t2); S[:] = t2
            for i1 in range(3):
                for l in range(3): hs[i1, l] = S[4 + SY[i1, l]]
            for m in range(54):
                c = com[m]; col = colL[f, loc[ids[m]]]
                for i1 in range(3):
                    u[i1] = 0
                    for q in range(3): du[q, i1] = 0
                    if i1 == c: continue
                    l = 3 - i1 - c; e = LC[i1, l, c]
                    u[i1] = e * (S[1 + l] * g[m] + S[0] * dg[m, l])
                    for q in range(3): du[q, i1] = e * (hs[q, l] * g[m] + S[1 + l] * dg[m, q] + S[1 + q] * dg[m, l] + S[0] * hg[m, SY[q, l]])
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
                        G = gp[b, m] if kind == 0 else ga[b, m]; HH = hp[b, m] if kind == 0 else ha[b, m]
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
def ring(Ps, w, hole, fc, fs, ns, D, mu, rd, R0):
    """Column 6: the flow through a hole of solid 1 (axis z at hole[0:2], open radius hole[2]): curl of H x (slope of the angle round the axis, smoothed inside the open radius). Straight lattice only."""
    H = np.empty((ns, 10)); ds = np.empty((ns, 10)); act = np.zeros(ns, np.bool_); nj = np.empty((ns, 3, 10)); q = np.empty(10); g = np.empty(10); c = np.empty(10); t = np.empty(10); A = np.zeros((3, 10)); u = np.empty(3); du = np.empty((3, 3)); I = np.eye(3); q0 = hole[2] ** 2
    for p in range(len(Ps)):
        x = Ps[p]; geom(x, fc, fs, ns, D, I, H, ds, act, nj)
        if not act[1]: continue
        X, Y = x[0] - hole[0], x[1] - hole[1]; q[:] = 0; q[0] = X * X + Y * Y; q[1] = 2 * X; q[2] = 2 * Y; q[4] = 2; q[5] = 2; v = q[0]
        if v > q0: jf(q, 1 / v, -1 / v ** 2, 2 / v ** 3, g)
        else: s = 1 - v / q0; jf(q, (1 + s + s * s) / q0, -(1 + 2 * s) / q0 ** 2, 2 / q0 ** 3, g)
        jm(H[1], g, t); c[:] = 0; c[0] = -Y; c[2] = -1; jm(t, c, A[0]); c[:] = 0; c[0] = X; c[1] = 1; jm(t, c, A[1])
        for i in range(3):
            l = (i + 1) % 3; k = (i + 2) % 3; u[i] = A[k, 1 + l] - A[l, 1 + k]
            for m in range(3): du[m, i] = A[k, 4 + SY[m, l]] - A[l, 4 + SY[m, k]]
        put(R0, 9 * p, 6, u, du, np.sqrt(w[p] * mu), np.sqrt(w[p] * rd), np.sqrt(2.))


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


def faces(boxes, bsol, room):
    """Open wall rectangles (axis, place, the two spans in cyclic order) of the room (solid 0) and of each solid, a union of boxes."""
    F, S = [], []
    def add(b, c, pos, lo, hi): d, e = (c + 1) % 3, (c + 2) % 3; F.append([c, pos, lo[d], hi[d], lo[e], hi[e]]); S.append(b)
    for c in range(3): add(0, c, room[c], room[:3], room[3:]); add(0, c, room[3 + c], room[:3], room[3:])
    for b in range(1, bsol.max() + 1):
        bx = boxes[bsol == b]; g = [np.unique(np.r_[bx[:, a], bx[:, 3 + a]]) for a in range(3)]; n = [len(q) - 1 for q in g]; full = np.zeros([m + 2 for m in n], bool)
        for I in np.ndindex(*n):
            m = np.array([(g[a][I[a]] + g[a][I[a] + 1]) / 2 for a in range(3)]); full[tuple(np.add(I, 1))] = np.any(np.all((m > bx[:, :3]) & (m < bx[:, 3:]), 1))
        for I in np.ndindex(*n):
            if not full[tuple(np.add(I, 1))]: continue
            lo = [g[a][I[a]] for a in range(3)]; hi = [g[a][I[a] + 1] for a in range(3)]
            for c in range(3):
                for o in (0, 1):
                    N = np.add(I, 1); N[c] += 2 * o - 1
                    if not full[tuple(N)]: add(b, c, (lo, hi)[o][c], lo, hi)
    return np.array(F, float), np.array(S)


def quad(room, boxes, h, n, planes, grade, sub, fc):
    """Pieces of the water in the room's frame: lattice planes, wall planes, at most sub x h; and cut at the distances in grade from a wall, both sides, where that wall is that near."""
    br = []
    for a in range(3):
        b = np.r_[room[a], room[3 + a], boxes[:, a], boxes[:, 3 + a], [v for v in (planes[a] if planes is not None else []) if room[a] < v < room[3 + a]]]; b = np.sort(b); b = b[np.r_[True, np.diff(b) > 1e-7]]
        br.append(np.concatenate([[b[0]]] + [np.linspace(p, q, int(np.ceil((q - p) / (sub * h) - 1e-9)) + 1)[1:] for p, q in zip(b[:-1], b[1:])]))
    x, w = gauss(n); LO, HI, C = [], [], []
    for I in np.ndindex(*[len(b) - 1 for b in br]):
        lo = np.array([br[a][I[a]] for a in range(3)]); hi = np.array([br[a][I[a] + 1] for a in range(3)]); c = (lo + hi) / 2
        if np.any(np.all((c > boxes[:, :3]) & (c < boxes[:, 3:]), 1)): continue
        cs = []
        for a in range(3):
            v = []
            for f in fc[fc[:, 0] == a]:
                d, e = (a + 1) % 3, (a + 2) % 3; gap = max(lo[d] - f[3], f[2] - hi[d], lo[e] - f[5], f[4] - hi[e], 0.)
                v += [(f[1] + s * g, g) for g in grade for s in (-1, 1) if gap < g]
            k = [lo[a]]
            for y, g in sorted(v):
                if y - k[-1] > .3 * g and hi[a] - y > .3 * g: k.append(y)
            cs.append(k + [hi[a]])
        for J_ in np.ndindex(*[len(k) - 1 for k in cs]): LO.append([cs[a][J_[a]] for a in range(3)]); HI.append([cs[a][J_[a] + 1] for a in range(3)]); C.append(c)
    lo, hi, c = np.array(LO), np.array(HI), np.array(C)
    X = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3); W = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    return lo[:, None] + (hi - lo)[:, None] * X[None], np.prod(hi - lo, 1)[:, None] * W[None], c


def anchors(room, solids, h, D):
    """Weight lattices that ride with each solid; every node hangs on its nearest wall point; nodes with one wall point share a weight."""
    go, gd, gn, goff, ganc, ya, asol = [], [], [], [], [], [], []; off = 0
    for b, bx in enumerate([None] + solids):
        lo, hi = (room[:3], room[3:]) if b == 0 else (np.min([q[:3] for q in bx], 0), np.max([q[3:] for q in bx], 0))
        k = np.maximum(1, np.round((hi - lo) / h)).astype(int); d = (hi - lo) / k; m = 3 if b == 0 else 5 + int(np.ceil(1.01 * D / d.min()))
        o = lo - m * d; n = k + 2 * m + 1; key = {}; tab = np.empty(n, np.int64)
        for I in np.ndindex(*n):
            y = o + np.array(I) * d
            if b == 0:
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

    def __init__(s, room, solids, h, Q=np.eye(3), shift=(0, 0, 0), fields=("chi",), n=3, tie=True, eps=0., mu=1., rho=0., grade=(), reach=2., threads=4, most=300, turned=None, sub=1., keep=None, lift=True, dens=1., Ls=(), lam=None, hole=None):
        room = np.array(room, float); boxes = np.array([q for b in solids for q in b], float); bsol = np.array([i + 1 for i, b in enumerate(solids) for q in b]); solids = [[np.array(q, float) for q in b] for b in solids]
        ns = len(solids) + 1; D = reach * h; Q = np.array(Q, float); turned = np.abs(Q - np.eye(3)).max() > 1e-12 if turned is None else turned
        cor = np.array([[room[3 * i], room[1 + 3 * j], room[2 + 3 * k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ Q.T
        shift = np.array(shift, float) - np.floor(cor.min(0) / (2 * h) + 1e-9) * 2 * h; n_c = int(np.ceil((cor + shift).max() / h - 1e-9)); n_c += n_c % 2
        s.threads = threads; s.h, s.M = h, n_c + 3; M = s.M; s.n_c = n_c
        planes = None if turned else [np.arange(n_c + 1) * h - shift[a] for a in range(3)]
        fc, fs = faces(boxes, bsol, room); s.fc = fc; X, W, cE = quad(room, boxes, h, n, planes, grade, sub, fc)
        ftyp, fsol, fL, ffc = [], [], [], []          # fields: chi, layB, layBc, filmB, filmBc (B the solid, c: four copies, times 1 and the three slopes of the distance)
        for f in fields:
            if f == "chi": ftyp.append(0); fsol.append(0); fL.append(0.); ffc.append(-1); continue
            cp = range(-1, 3) if f[-1] == "c" else [-1]; g = f.rstrip("c")
            for L in (Ls if g[:3] == "lay" else [0.]):
                for k in cp: ftyp.append(2 if g[:3] == "lay" else 1); fsol.append(int(g[-1])); fL.append(L); ffc.append(k)
        ffc = np.array(ffc)
        s.ftyp, s.fsol = np.array(ftyp), np.array(fsol); fL = np.array(fL); nf = len(ftyp); s.nf = nf
        go, gd, gn, goff, ganc, yas, s.asol = anchors(room, solids, h / dens, D); s.ya = yas @ Q.T + shift; na = len(yas); s.na = na; s.ns = ns
        s.cen = Q @ ((np.min([q[:3] for q in solids[0]], 0) + np.max([q[3:] for q in solids[0]], 0)) / 2) + shift; vel = Q.T.copy()
        cl = np.floor((cE @ Q.T + shift) / h + 1e-9).astype(int); key = (cl[:, 0] * M + cl[:, 1]) * M + cl[:, 2]; o = np.argsort(key, kind="stable"); ne = max(1, most // n ** 3)
        groups = []; cut = np.r_[0, np.nonzero(np.diff(key[o]))[0] + 1, len(o)]
        for p, q in zip(cut[:-1], cut[1:]):
            for r in range(p, q, ne): groups.append(o[r:min(q, r + ne)])
        s.npts = X.shape[0] * X.shape[1]; Q = np.ascontiguousarray(Q); gg = (go, gd, gn, goff, ganc, s.ya)
        M3 = M ** 3; s.nl = 3 * M3; ND = nf * s.nl + nf * na; s.ND = ND
        import threading; tl = threading.local(); lock = threading.Lock()

        def pre(G):
            if not hasattr(tl, "fm"): tl.fm = np.zeros(3 * M3, np.int64); tl.cm = np.zeros(M3, np.int64); tl.fl = np.empty(3 * M3, np.int64); tl.cl = np.empty(M3, np.int64); tl.al = np.empty(na, np.int64); tl.am = np.zeros(na, bool)
            Ps = np.ascontiguousarray(X[G].reshape(-1, 3)); P = np.ascontiguousarray(Ps @ Q.T + shift)
            a, c, b, an = touch(P, Ps, h, M, tie, fc, fs, ns, D, Q, *gg, na, tl.fm, tl.cm, tl.fl, tl.cl, tl.al, tl.am)
            fl = tl.fl[:a].copy(); fmk = tl.fm[fl]; cl_ = tl.cl[:c].copy(); cmk = tl.cm[cl_]; al = tl.al[:b].copy(); tl.fm[fl] = 0; tl.cm[cl_] = 0; tl.am[al] = False
            cols = []; ce = []
            for f in range(nf):
                if ftyp[f] == 0: m = np.ones(a, bool); ma = np.ones(b, bool); mc = np.ones(c, bool)
                elif an >> fsol[f] & 1: k = 1 | 2 << fsol[f]; m = fmk & k > 0; ma = s.asol[al] == fsol[f]; mc = cmk & k > 0
                else: m = np.zeros(a, bool); ma = np.zeros(b, bool); mc = np.zeros(c, bool)
                cols.append((m, ma)); ce.append(f * M3 + cl_[mc])
            dof = np.concatenate([f * s.nl + fl[m] for f, (m, _) in enumerate(cols)] + [nf * s.nl + f * na + al[ma] for f, (_, ma) in enumerate(cols)])
            return fl, al, cols, np.unique(np.concatenate(ce)), dof
        with ThreadPoolExecutor(threads) as ex: info = list(ex.map(pre, groups))
        tch = np.zeros(ND, bool)
        for i in info: tch[i[4]] = True
        act = np.nonzero(tch)[0]; s.new = np.full(ND, -1); s.new[act] = np.arange(len(act)); nd = len(act)
        gp = np.r_[0, np.cumsum([len(i[4]) for i in info])]; B = sp.csr_matrix((np.ones(gp[-1], np.float32), s.new[np.concatenate([i[4] for i in info])], gp), (len(info), nd))
        Kp = (B.T @ B).tocsr(); ptr, idx = Kp.indptr, Kp.indices; dat = np.zeros(len(idx)); del Kp
        s.keep = keep; n6 = 6 if hole is None else 7; s.b = np.zeros((nd, n6)); s.E0 = np.zeros((n6, n6)); s.vol = W.sum()

        def one(j):
            G = groups[j]; fl, al, cols, _, dof = info[j]
            if not hasattr(tl, "loc"): tl.loc = np.full(3 * M3, -1); tl.aloc = np.full(na, -1); tl.pos = np.zeros(nd, np.int64)
            Ps = np.ascontiguousarray(X[G].reshape(-1, 3)); P = np.ascontiguousarray(Ps @ Q.T + shift); w = W[G].ravel()
            tl.loc[fl] = np.arange(len(fl)); tl.aloc[al] = np.arange(len(al)); cL = np.full((nf, len(fl)), -1); cA = np.full((nf, len(al)), -1); k = 0
            for f in range(nf): m = cols[f][0]; cL[f, m] = np.arange(k, k + m.sum()); k += m.sum()
            for f in range(nf): m = cols[f][1]; cA[f, m] = np.arange(k, k + m.sum()); k += m.sum()
            R = np.zeros((9 * len(P), k)); R0 = np.zeros((9 * len(P), n6))
            rows(P, Ps, w, h, M, tie, fc, fs, ns, D, Q, *gg, na, s.ftyp, s.fsol, fL, ffc, tl.loc, len(fl), tl.aloc, len(al), cL, cA, mu, rho, s.cen, vel, R, R0, lift)
            if hole is not None: ring(Ps, w, np.array(hole, float), fc, fs, ns, D, mu, rho, R0)
            A = R.T @ R; b0 = R.T @ R0; e0 = R0.T @ R0; nw = s.new[dof]
            with lock: s.b[nw] += b0; s.E0 += e0; insert(ptr, idx, dat, nw, A, tl.pos)
            if s.keep is not None: s.keep.append((G, R, R0, dof))
        s._one = one
        with ThreadPoolExecutor(threads) as ex: list(ex.map(one, range(len(groups))))
        if eps > 0:
            A = epsmat(h) * eps * (mu + rho * (lam or h) ** 2); ce = np.unique(np.concatenate([i[3] for i in info])); pos = np.zeros(nd, np.int64); t = [np.empty(54, np.int64), np.empty(54, np.int64), np.empty(54), np.empty((54, 3)), np.empty((54, 6))]
            for c in ce:
                f, c = divmod(c, M3); cel = np.array([c // M // M, c // M % M, c % M]); ev(cel * h + h / 2, h, M, cel, *t); insert(ptr, idx, dat, s.new[f * s.nl + t[0]], A, pos)
        K = sp.csr_matrix((dat, idx, ptr), (nd, nd)); dg = K.diagonal(); s.ngroup = len(groups)
        live = dg > 1e-300
        if not live.all(): K = K[live][:, live].tocsr(); s.b = s.b[live]; act = act[live]; s.new[:] = -1; s.new[act] = np.arange(len(act))
        K.sort_indices(); s.K, s.act, s.nd = K, act, len(act); s.nphi = int((act >= nf * s.nl).sum())

    def null(s, h=None, M=None):
        """Predicted list: gradient of each lattice scalar of each field, with its anchor values; then one constant a solid and field."""
        h = h or s.h; M = M or s.M; c2 = round(h / s.h); r, c, v = [], [], []; n = np.arange(M ** 3).reshape(M, M, M); nl = 3 * M ** 3
        y = s.ya / h; cel = np.floor(y + 1e-13).astype(int); f = y - cel; bv = np.stack([.5 * (1 - f) ** 2, .5 + f - f * f, .5 * f * f], -1)
        for F in range(s.nf):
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
