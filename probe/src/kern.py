"""Compiled parts for several solids in one room: shares, layers and directions at the points (value, slopes, second slopes: 10 numbers in
the order 1, x y z, xx yy zz, xy xz yz), rows of strain and speed of all functions, reading a flow."""
import math

import numpy as np
from numba import njit

from dist import comp, corner, mul
from fast import spl
from quick import jc, jm, jrot, pc, pm, wgt


# ---------------------------------------------------------------- weights of the room's walls: 1/way, faded out at D
@njit(cache=False, nogil=True)
def wallbox(X, lo, hi, D, p):
    o = np.zeros((len(X), 10))
    for q in range(len(X)):
        for i in range(3):
            for v, s in ((X[q, i] - lo[i], 1.0), (hi[i] - X[q, i], -1.0)):
                f, f1, f2 = wgt(v, D, p)
                o[q, 0] += f
                o[q, 1 + i] += s * f1
                o[q, 4 + i] += f2
    return o


@njit(cache=False, nogil=True)
def wallround(X, c, R, l, D, p):
    """all within R of the piece |z| < l of an axis along z (l = 0: a ball)."""
    o = np.zeros((len(X), 10))
    m = np.empty(10)
    for q in range(len(X)):
        r0, r1, z = X[q, 0] - c[0], X[q, 1] - c[1], X[q, 2] - c[2]
        side = l == 0.0 or abs(z) > l
        r2 = z - min(max(z, -l), l)
        y = max(math.sqrt(r0 * r0 + r1 * r1 + r2 * r2), 1e-300)
        if R - y >= D:
            continue
        r0, r1, r2 = r0 / y, r1 / y, r2 / y
        m[0], m[1], m[2], m[3] = R - y, -r0, -r1, -r2
        m[4], m[5], m[6] = (r0 * r0 - 1) / y, (r1 * r1 - 1) / y, (r2 * r2 - (1 if side else 0)) / y
        m[7], m[8], m[9] = r0 * r1 / y, r0 * r2 / y, r1 * r2 / y
        f, f1, f2 = wgt(m[0], D, p)
        jc(m, f, f1, f2, o[q])
    return o


# ---------------------------------------------------------------- a finned screw given by one smooth function, nought on its surface
@njit(cache=False, nogil=True)
def finned(X, r0, a, p, pitch, l):
    """Taylor numbers (n, 20) of  way from the axis' piece |z| < l  - r0 - a (1 - (z/l)^4)^2 ((1 + cos(angle - 2 pi z / pitch)) / 2)^p."""
    n = len(X)
    out = np.empty((n, 20))
    k = 2 * math.pi / pitch
    g, u, v, w, c, s, xx, yy, r, e = [np.empty(20) for _ in range(10)]
    P = np.empty(3)
    O = np.zeros(3)
    for q in range(n):
        x, y, z = X[q]
        inn = abs(z) < l
        if not inn:
            P[0], P[1], P[2] = x, y, z - (l if z > 0 else -l)
            corner(P, O, r)
            out[q] = r
            out[q, 0] -= r0
            continue
        y0 = max(x * x + y * y, 1e-12)
        e[:] = 0.0                                      # x^2 + y^2
        e[0], e[1], e[2], e[4], e[7] = y0, 2 * x, 2 * y, 1.0, 1.0
        R = math.sqrt(y0)
        comp(e, R, .5 / R, -.25 / R ** 3, .375 / R ** 5, r, u, v)
        comp(e, 1 / R, -.5 / R ** 3, .75 / R ** 5, -1.875 / R ** 7, g, u, v)        # 1 / r
        C, S = math.cos(k * z), math.sin(k * z)
        c[:] = 0.0
        s[:] = 0.0
        c[0], c[3], c[9], c[19] = C, -k * S, -k * k * C / 2, k ** 3 * S / 6
        s[0], s[3], s[9], s[19] = S, k * C, -k * k * S / 2, -k ** 3 * C / 6
        xx[:] = 0.0
        yy[:] = 0.0
        xx[0], xx[1], yy[0], yy[2] = x, 1.0, y, 1.0
        mul(xx, c, u)
        mul(yy, s, v)
        u += v
        mul(u, g, w)                                    # cos(angle - k z)
        w *= .5
        w[0] += .5
        y0 = max(w[0], 0.0)
        comp(w, y0 ** p, p * y0 ** (p - 1), p * (p - 1) * y0 ** (p - 2) if p > 1 else 0.0, p * (p - 1) * (p - 2) * y0 ** (p - 3) if p > 2 else 0.0, e, u, v)
        t = z / l
        w[:] = 0.0                                      # (1 - t^4)^2 = 1 - 2 t^4 + t^8
        w[0], w[3] = (1 - t ** 4) ** 2, (-8 * t ** 3 + 8 * t ** 7) / l
        w[9], w[19] = (-24 * t ** 2 + 56 * t ** 6) / 2 / l ** 2, (-48 * t + 336 * t ** 5) / 6 / l ** 3
        mul(w, e, u)
        out[q] = r - a * u
        out[q, 0] -= r0
    return out


# ---------------------------------------------------------------- shares, layers, directions
@njit(cache=False, nogil=True)
def cutjets(t, cut):
    """slopes of the distance along the solid's axes, each with its own slopes: from the Taylor numbers of degree 3."""
    cut[1, 0], cut[1, 1], cut[1, 2], cut[1, 3] = t[1], 2 * t[4], t[5], t[6]
    cut[1, 4], cut[1, 5], cut[1, 6], cut[1, 7], cut[1, 8], cut[1, 9] = 6 * t[10], 2 * t[13], 2 * t[15], 2 * t[11], 2 * t[12], t[14]
    cut[2, 0], cut[2, 1], cut[2, 2], cut[2, 3] = t[2], t[5], 2 * t[7], t[8]
    cut[2, 4], cut[2, 5], cut[2, 6], cut[2, 7], cut[2, 8], cut[2, 9] = 2 * t[11], 6 * t[16], 2 * t[18], 2 * t[13], t[14], 2 * t[17]
    cut[3, 0], cut[3, 1], cut[3, 2], cut[3, 3] = t[3], t[6], t[8], 2 * t[9]
    cut[3, 4], cut[3, 5], cut[3, 6], cut[3, 7], cut[3, 8], cut[3, 9] = 2 * t[12], 2 * t[17], 6 * t[19], t[14], 2 * t[15], 2 * t[18]


@njit(cache=False, nogil=True)
def jets(Z, P, R, D, p, L):
    """Z (n, 10) walls' weight; P (nb, n, 20) distances, each in its solid's axes; R (nb, 3, 3).
    Out: room's scalars (n, 1 + layers, 10): open share, walls' layers; H (n, nb, 10): lifted shares; own (n, nb, 4 (layers + 1), 10), solid's axes."""
    n, nb, nl = len(Z), len(P), len(L)
    Jr, JH, Jo = np.zeros((n, 1 + nl, 10)), np.zeros((n, nb, 10)), np.zeros((n, nb, 4 * (nl + 1), 10))
    W, H = np.zeros((nb + 1, 10)), np.zeros((nb + 1, 10))
    T, iT, S, d, Pj, B, dj, a = [np.empty(10) for _ in range(8)]
    cut = np.zeros((4, 10))
    cut[0, 0] = 1.0
    Rt = np.empty((nb, 3, 3))
    for b in range(nb):
        Rt[b] = R[b].T
    for q in range(n):
        W[0] = Z[q]
        for b in range(nb):
            t = P[b, q]
            if t[0] >= D:
                W[1 + b] = 0.0
                continue
            dj[0], dj[1], dj[2], dj[3], dj[4], dj[5], dj[6], dj[7], dj[8], dj[9] = t[0], t[1], t[2], t[3], 2 * t[4], 2 * t[7], 2 * t[9], t[5], t[6], t[8]
            f, f1, f2 = wgt(t[0], D, p)
            jc(dj, f, f1, f2, S)
            jrot(S, R[b], W[1 + b])
        T[:] = 0.0
        for b in range(nb + 1):
            for i in range(10):
                T[i] += W[b, i]
        T[0] += 1 / D
        y = 1 / T[0]
        jc(T, y, -y * y, 2 * y ** 3, iT)
        a[:] = 0.0
        a[0] = 1.0
        for b in range(nb + 1):
            if W[b, 0] == 0.0:
                H[b] = 0.0
                continue
            jm(W[b], iT, S)
            v = S[0]
            jc(S, v * v * (3 - 2 * v), 6 * v * (1 - v), 6 - 12 * v, H[b])
            for i in range(10):
                a[i] -= H[b, i]
        Jr[q, 0] = a
        for b in range(nb + 1):
            if W[b, 0] == 0.0:
                continue
            y = 1 / (W[b, 0] + 2 / D)
            jc(W[b], y, -y * y, 2 * y ** 3, d)
            if b:
                JH[q, b - 1] = H[b]
                cutjets(P[b - 1, q], cut)
            for j in range(nl):
                g = -math.expm1(-d[0] / L[j])
                jc(d, d[0] - L[j] * g, g, (1 - g) / L[j], Pj)
                if b == 0:
                    jm(H[0], Pj, Jr[q, 1 + j])
                else:
                    jm(H[b], Pj, S)
                    jrot(S, Rt[b - 1], B)
                    for k in range(4):
                        jm(B, cut[k], Jo[q, b - 1, 4 * j + k])
            if b:
                jm(a, H[b], S)
                jrot(S, Rt[b - 1], B)
                for k in range(4):
                    jm(B, cut[k], Jo[q, b - 1, 4 * nl + k])
    return Jr, JH, Jo


# ---------------------------------------------------------------- rows
@njit(cache=False, nogil=True, fastmath=True)
def edges(T, h, S, w, B, C, off):
    """curl(S p e_k) for the 54 edge splines p of a cell and every scalar in S (n, F, 10): strain rows B (n, 6, m), speed rows C (n, 3, m), from column off on, times w."""
    r2 = math.sqrt(2.0)
    L = np.empty((3, 4, 4, 3))
    for q in range(len(T)):
        for d in range(3):
            for p in (1, 2):
                spl(p, T[q, d], h, L[d, p])
        c = off
        v = w[q]
        for f in range(S.shape[1]):
            s = S[q, f]
            for k in range(3):
                i, j = (k + 1) % 3, (k + 2) % 3
                X, Y, Z = L[0, 1 if k == 0 else 2], L[1, 1 if k == 1 else 2], L[2, 1 if k == 2 else 2]
                for a in range(2 if k == 0 else 3):
                    for b in range(2 if k == 1 else 3):
                        x0, x1, x2 = X[a, 0] * Y[b, 0], X[a, 1] * Y[b, 0], X[a, 0] * Y[b, 1]
                        x3, x4, x5 = X[a, 2] * Y[b, 0], X[a, 0] * Y[b, 2], X[a, 1] * Y[b, 1]
                        for g in range(2 if k == 2 else 3):
                            z0, z1, z2 = Z[g, 0], Z[g, 1], Z[g, 2]
                            N, g0, g1, g2 = x0 * z0, x1 * z0, x2 * z0, x0 * z1
                            p0, p1, p2 = s[1] * N + s[0] * g0, s[2] * N + s[0] * g1, s[3] * N + s[0] * g2
                            p00 = s[4] * N + 2 * s[1] * g0 + s[0] * x3 * z0
                            p11 = s[5] * N + 2 * s[2] * g1 + s[0] * x4 * z0
                            p22 = s[6] * N + 2 * s[3] * g2 + s[0] * x0 * z2
                            p01 = s[7] * N + s[1] * g1 + s[2] * g0 + s[0] * x5 * z0
                            p02 = s[8] * N + s[1] * g2 + s[3] * g0 + s[0] * x1 * z1
                            p12 = s[9] * N + s[2] * g2 + s[3] * g1 + s[0] * x2 * z1
                            if k == 0:
                                pi, pj, pij, pii, pjj, pik, pjk = p1, p2, p12, p11, p22, p01, p02
                            elif k == 1:
                                pi, pj, pij, pii, pjj, pik, pjk = p2, p0, p02, p22, p00, p12, p01
                            else:
                                pi, pj, pij, pii, pjj, pik, pjk = p0, p1, p01, p00, p11, p02, p12
                            B[q, i, c], B[q, j, c], B[q, k, c] = v * r2 * pij, -v * r2 * pij, 0.0
                            B[q, 3 + k, c], B[q, 3 + j, c], B[q, 3 + i, c] = v * (pjj - pii), v * pjk, -v * pik
                            C[q, i, c], C[q, j, c], C[q, k, c] = v * pj, -v * pi, 0.0
                            c += 1


@njit(cache=False, nogil=True)
def put(q, c, v, u, G, B, C):
    r2 = math.sqrt(2.0)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        C[q, i, c] = v * u[i]
        B[q, i, c] = v * r2 * G[i, i]
        B[q, 3 + i, c] = v * (G[j, k] + G[k, j])


@njit(cache=False, nogil=True)
def film(T, h, H, w, B, C, off):
    """slope of phi x slope of H for the 64 cubic splines phi; H (n, 10)."""
    L = np.empty((3, 4, 3))
    g, u, G, M = np.empty(3), np.empty(3), np.empty((3, 3)), np.empty((3, 3))
    J = np.empty((3, 3))
    for q in range(len(T)):
        for d in range(3):
            spl(3, T[q, d], h, L[d])
        o = H[q]
        J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2] = o[4], o[5], o[6], o[7], o[8], o[9]
        J[1, 0], J[2, 0], J[2, 1] = o[7], o[8], o[9]
        c = off
        for a in range(4):
            for b in range(4):
                for d in range(4):
                    X, Y, Z = L[0, a], L[1, b], L[2, d]
                    g[0], g[1], g[2] = X[1] * Y[0] * Z[0], X[0] * Y[1] * Z[0], X[0] * Y[0] * Z[1]
                    M[0, 0], M[1, 1], M[2, 2] = X[2] * Y[0] * Z[0], X[0] * Y[2] * Z[0], X[0] * Y[0] * Z[2]
                    M[0, 1], M[0, 2], M[1, 2] = X[1] * Y[1] * Z[0], X[1] * Y[0] * Z[1], X[0] * Y[1] * Z[1]
                    M[1, 0], M[2, 0], M[2, 1] = M[0, 1], M[0, 2], M[1, 2]
                    for i in range(3):
                        j, k = (i + 1) % 3, (i + 2) % 3
                        u[i] = g[j] * o[1 + k] - g[k] * o[1 + j]
                        for l in range(3):
                            G[i, l] = M[j, l] * o[1 + k] - M[k, l] * o[1 + j] + g[j] * J[k, l] - g[k] * J[j, l]
                    put(q, c, w[q], u, G, B, C)
                    c += 1


@njit(cache=False, nogil=True)
def rigid(r, H, w, B, C, off):
    """curl(H L) of the six unit motions; r: from the solid's centre."""
    u, G, J, L, V, L1, V1 = np.empty(3), np.empty((3, 3)), np.empty((3, 3)), np.empty(3), np.empty(3), np.empty((3, 3)), np.empty((3, 3))
    E = np.eye(3)
    for q in range(len(r)):
        o, x = H[q], r[q]
        J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2] = o[4], o[5], o[6], o[7], o[8], o[9]
        J[1, 0], J[2, 0], J[2, 1] = o[7], o[8], o[9]
        for m in range(6):
            e = E[m % 3]
            L1[:] = 0.0
            V1[:] = 0.0
            for i in range(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                y = e[j] * x[k] - e[k] * x[j]
                if m < 3:
                    L[i], V[i] = .5 * y, e[i]
                    L1[i, k], L1[i, j] = .5 * e[j], -.5 * e[k]
                else:
                    L[i], V[i] = -.5 * (x[0] ** 2 + x[1] ** 2 + x[2] ** 2) * e[i], y
                    V1[i, k], V1[i, j] = e[j], -e[k]
                    for l in range(3):
                        L1[i, l] = -e[i] * x[l]
            for i in range(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                u[i] = o[1 + j] * L[k] - o[1 + k] * L[j] + o[0] * V[i]
                for l in range(3):
                    G[i, l] = J[j, l] * L[k] - J[k, l] * L[j] + o[1 + j] * L1[k, l] - o[1 + k] * L1[j, l] + o[1 + l] * V[i] + o[0] * V1[i, l]
            put(q, off + m, w[q], u, G, B, C)


# ---------------------------------------------------------------- reading a flow
@njit(cache=False, nogil=True)
def shares(Z, P, R, D, p):
    """lifted shares of the solids with slopes (n, nb, 4), room axes."""
    n, nb = len(Z), len(P)
    out = np.zeros((n, nb, 4))
    W, T, iT, S, v = np.zeros((nb + 1, 4)), np.empty(4), np.empty(4), np.empty(4), np.empty(4)
    for q in range(n):
        weights4(Z[q], P, q, R, D, p, W, v)
        for i in range(4):
            T[i] = 0.0
            for b in range(nb + 1):
                T[i] += W[b, i]
        T[0] += 1 / D
        y = 1 / T[0]
        pc(T, y, -y * y, iT)
        for b in range(nb):
            if W[1 + b, 0] > 0.0:
                pm(W[1 + b], iT, S)
                y = S[0]
                pc(S, y * y * (3 - 2 * y), 6 * y * (1 - y), out[q, b])
    return out


@njit(cache=False, nogil=True)
def weights4(z, P, q, R, D, p, W, v):
    for i in range(4):
        W[0, i] = z[i]
    for b in range(len(P)):
        t = P[b, q]
        W[1 + b] = 0.0
        if t[0] < D:
            f, f1, _ = wgt(t[0], D, p)
            pc(t, f, f1, v)
            W[1 + b, 0] = v[0]
            for i in range(3):
                W[1 + b, 1 + i] = R[b, i, 0] * v[1] + R[b, i, 1] * v[2] + R[b, i, 2] * v[3]


@njit(cache=False, nogil=True, fastmath=True)
def edgeread(T, h, S, F, x, base, g, cell, L, u):
    """adds curl(S sum_k p_k e_k); S (F, 4); base (F, 3): first numbers; cell: of the lattice with g places a way. L: splines, made once a point."""
    P = np.empty(3)
    for f in range(F):
        s = S[f]
        if s[0] == 0.0 and s[1] == 0.0 and s[2] == 0.0 and s[3] == 0.0:
            continue
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            X, Y, Z = L[0, 1 if k == 0 else 2], L[1, 1 if k == 1 else 2], L[2, 1 if k == 2 else 2]
            N = g0 = g1 = g2 = 0.0
            for a in range(2 if k == 0 else 3):
                for b in range(2 if k == 1 else 3):
                    s0 = s1 = 0.0
                    row = base[f, k] + ((cell[0] + a) * g[1] + cell[1] + b) * g[2] + cell[2]
                    for d in range(2 if k == 2 else 3):
                        y = x[row + d]
                        s0 += y * Z[d, 0]
                        s1 += y * Z[d, 1]
                    N += s0 * X[a, 0] * Y[b, 0]
                    g0 += s0 * X[a, 1] * Y[b, 0]
                    g1 += s0 * X[a, 0] * Y[b, 1]
                    g2 += s1 * X[a, 0] * Y[b, 0]
            P[0], P[1], P[2] = s[1] * N + s[0] * g0, s[2] * N + s[0] * g1, s[3] * N + s[0] * g2
            u[i] += P[j]
            u[j] -= P[i]


@njit(cache=False, nogil=True, fastmath=True)
def look(X, Z, P, R, cen, D, p, Ls, h, o, nc, g, half, gb, sR, sP, sO, x, nf):
    """flow at points outside the solids. sR (1 + nl, 3), sP (nb), sO (nb, 4 (nl + 1), 3): first numbers of the fields."""
    n, nb, nl = len(X), len(P), len(Ls)
    out = np.zeros((n, 3))
    W, v = np.zeros((nb + 1, 4)), np.empty(4)
    H = np.zeros((nb + 1, 4))
    T, iT, S, d, Pj, B, a, q4 = [np.empty(4) for _ in range(8)]
    F = np.zeros((4 * (nl + 1), 4))
    cut = np.zeros((4, 4))
    cut[0, 0] = 1.0
    t, u, uo = np.empty(3), np.empty(3), np.empty(3)
    cell = np.empty(3, np.int64)
    L = np.empty((3, 4, 4, 3))
    M = np.empty((3, 4, 4, 3))
    for q in range(n):
        weights4(Z[q], P, q, R, D, p, W, v)
        for i in range(4):
            T[i] = 0.0
            for b in range(nb + 1):
                T[i] += W[b, i]
        T[0] += 1 / D
        y = 1 / T[0]
        pc(T, y, -y * y, iT)
        a[0], a[1], a[2], a[3] = 1.0, 0.0, 0.0, 0.0
        for b in range(nb + 1):
            H[b] = 0.0
            if W[b, 0] > 0.0:
                pm(W[b], iT, S)
                y = S[0]
                pc(S, y * y * (3 - 2 * y), 6 * y * (1 - y), H[b])
                for i in range(4):
                    a[i] -= H[b, i]
        for i in range(3):
            y = (X[q, i] - o[i]) / h
            cell[i] = min(max(int(math.floor(y)), 0), nc[i] - 1)
            t[i] = y - cell[i]
            for k in (1, 2, 3):
                spl(k, t[i], h, L[i, k])
        F[:] = 0.0
        F[0] = a
        if W[0, 0] > 0.0:
            y = 1 / (W[0, 0] + 2 / D)
            pc(W[0], y, -y * y, d)
            for j in range(nl):
                e = -math.expm1(-d[0] / Ls[j])
                pc(d, d[0] - Ls[j] * e, e, Pj)
                pm(H[0], Pj, F[1 + j])
        u[:] = 0.0
        edgeread(t, h, F, 1 + nl, x, sR, g, cell, L, u)
        for b in range(nb):
            if W[1 + b, 0] == 0.0:
                continue
            Hb = H[1 + b]
            g0 = g1 = g2 = 0.0                          # the film scalar
            for i in range(4):
                for j in range(4):
                    row = sP[b] + ((cell[0] + i) * g[1] + cell[1] + j) * g[2] + cell[2]
                    s0 = s1 = 0.0
                    for k in range(4):
                        y = x[row + k]
                        s0 += y * L[2, 3, k, 0]
                        s1 += y * L[2, 3, k, 1]
                    g0 += s0 * L[0, 3, i, 1] * L[1, 3, j, 0]
                    g1 += s0 * L[0, 3, i, 0] * L[1, 3, j, 1]
                    g2 += s1 * L[0, 3, i, 0] * L[1, 3, j, 0]
            u[0] += g1 * Hb[3] - g2 * Hb[2]
            u[1] += g2 * Hb[1] - g0 * Hb[3]
            u[2] += g0 * Hb[2] - g1 * Hb[1]
            r0, r1, r2 = X[q, 0] - cen[b, 0], X[q, 1] - cen[b, 1], X[q, 2] - cen[b, 2]
            m = nf + 6 * b                              # the solid's own motion
            s2 = .5 * (r0 * r0 + r1 * r1 + r2 * r2)
            l0 = .5 * (x[m + 1] * r2 - x[m + 2] * r1) - s2 * x[m + 3]
            l1 = .5 * (x[m + 2] * r0 - x[m] * r2) - s2 * x[m + 4]
            l2 = .5 * (x[m] * r1 - x[m + 1] * r0) - s2 * x[m + 5]
            u[0] += Hb[2] * l2 - Hb[3] * l1 + Hb[0] * (x[m] + x[m + 4] * r2 - x[m + 5] * r1)
            u[1] += Hb[3] * l0 - Hb[1] * l2 + Hb[0] * (x[m + 1] + x[m + 5] * r0 - x[m + 3] * r2)
            u[2] += Hb[1] * l1 - Hb[2] * l0 + Hb[0] * (x[m + 2] + x[m + 3] * r1 - x[m + 4] * r0)
            # its carried functions
            y = 1 / (W[1 + b, 0] + 2 / D)
            pc(W[1 + b], y, -y * y, d)
            z = P[b, q]
            cut[1, 0], cut[1, 1], cut[1, 2], cut[1, 3] = z[1], 2 * z[4], z[5], z[6]
            cut[2, 0], cut[2, 1], cut[2, 2], cut[2, 3] = z[2], z[5], 2 * z[7], z[8]
            cut[3, 0], cut[3, 1], cut[3, 2], cut[3, 3] = z[3], z[6], z[8], 2 * z[9]
            for j in range(nl + 1):
                if j < nl:
                    e = -math.expm1(-d[0] / Ls[j])
                    pc(d, d[0] - Ls[j] * e, e, Pj)
                    pm(Hb, Pj, S)
                else:
                    pm(a, Hb, S)
                B[0] = S[0]
                for i in range(3):
                    B[1 + i] = R[b, 0, i] * S[1] + R[b, 1, i] * S[2] + R[b, 2, i] * S[3]
                for k in range(4):
                    pm(B, cut[k], F[4 * j + k])
            for i in range(3):
                y = (R[b, 0, i] * r0 + R[b, 1, i] * r1 + R[b, 2, i] * r2) / h
                k = min(max(int(math.floor(y)), -half[b, i]), half[b, i] - 1)
                cell[i] = k + half[b, i]
                for k2 in (1, 2):
                    spl(k2, y - k, h, M[i, k2])
            uo[:] = 0.0
            edgeread(t, h, F, 4 * (nl + 1), x, sO[b], gb[b], cell, M, uo)
            for i in range(3):
                u[i] += R[b, i, 0] * uo[0] + R[b, i, 1] * uo[1] + R[b, i, 2] * uo[2]
                y = (X[q, i] - o[i]) / h                # the room's cell again
                cell[i] = min(max(int(math.floor(y)), 0), nc[i] - 1)
        for i in range(3):
            out[q, i] = u[i]
    return out


@njit(cache=False, nogil=True)
def scatter(ptr, ix, ids, K, M, vk, vm, pos):
    """upper half of the blocks K, M into the rows."""
    for a in range(len(ids)):
        i = ids[a]
        for q in range(ptr[i], ptr[i + 1]):
            pos[ix[q]] = q
        for b in range(len(ids)):
            if ids[b] >= i:
                q = pos[ids[b]]
                vk[q] += K[a, b]
                vm[q] += M[a, b]


@njit(cache=False, nogil=True)
def sphere(X, a):
    """dist.sphere, one thread."""
    out = np.empty((len(X), 20))
    r, u, v, w, p, o = np.empty(20), np.empty(20), np.empty(20), np.empty(20), np.empty(20), np.zeros(3)
    for q in range(len(X)):
        corner(X[q], o, r)
        mul(r, r, p)
        w[:] = 3 * p
        w[0] += a * a
        z = w[0]
        comp(w, z ** -.5, -.5 * z ** -1.5, .75 * z ** -2.5, -1.875 * z ** -3.5, r, u, v)
        p[0] -= a * a
        mul(p, r, out[q])
    return out
