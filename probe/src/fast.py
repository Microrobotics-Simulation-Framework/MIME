"""Compiled parts: exact cutting of convex pieces and the rows of the integrals."""
import numpy as np
from numba import njit, prange

MF, MV = 40, 24          # faces a piece, corners a face


@njit(cache=False)
def clip(P, nv, nf, n, b, side, tol, Q, qv):
    """keep side * (n.x - b) >= 0 of the piece P; returns the number of faces (0: nothing left)."""
    m = 0
    cap = np.empty((2 * MF, 3))
    nc = 0
    for f in range(nf):
        c = 0
        k = nv[f]
        for i in range(k):
            j = (i + 1) % k
            sa = side * (P[f, i, 0] * n[0] + P[f, i, 1] * n[1] + P[f, i, 2] * n[2] - b)
            sb = side * (P[f, j, 0] * n[0] + P[f, j, 1] * n[1] + P[f, j, 2] * n[2] - b)
            if sa >= -tol:
                Q[m, c] = P[f, i]
                c += 1
                if sa <= tol:
                    cap[nc] = P[f, i]
                    nc += 1
            if (sa > tol and sb < -tol) or (sa < -tol and sb > tol):
                t = sa / (sa - sb)
                for d in range(3):
                    Q[m, c, d] = P[f, i, d] + t * (P[f, j, d] - P[f, i, d])
                cap[nc] = Q[m, c]
                nc += 1
                c += 1
        if c >= 3:
            qv[m] = c
            m += 1
    # the new face: distinct corners by angle
    u = 0
    for i in range(nc):
        new = True
        for j in range(u):
            if abs(cap[i, 0] - cap[j, 0]) + abs(cap[i, 1] - cap[j, 1]) + abs(cap[i, 2] - cap[j, 2]) < 10 * tol:
                new = False
                break
        if new:
            cap[u] = cap[i]
            u += 1
    if u >= 3 and u <= MV:
        g = np.zeros(3)
        for i in range(u):
            g += cap[i] / u
        a = np.zeros(3)
        a[np.argmin(np.abs(n))] = 1.0
        e = np.array([n[1] * a[2] - n[2] * a[1], n[2] * a[0] - n[0] * a[2], n[0] * a[1] - n[1] * a[0]])
        q = np.array([n[1] * e[2] - n[2] * e[1], n[2] * e[0] - n[0] * e[2], n[0] * e[1] - n[1] * e[0]])
        w = np.empty(u)
        for i in range(u):
            w[i] = np.arctan2(((cap[i] - g) * q).sum(), ((cap[i] - g) * e).sum())
        o = np.argsort(w)
        for i in range(u):
            Q[m, i] = cap[o[i]]
        qv[m] = u
        m += 1
    return m


@njit(cache=False)
def spread(P, nv, nf, n, b):
    lo, hi = 1e300, -1e300
    for f in range(nf):
        for i in range(nv[f]):
            s = P[f, i, 0] * n[0] + P[f, i, 1] * n[1] + P[f, i, 2] * n[2] - b
            lo = min(lo, s)
            hi = max(hi, s)
    return lo, hi


@njit(cache=False)
def pieces(boxes, endless, shells, inside, tol, tmax):
    """boxes (m, 2, 3); endless (p, 4) planes splitting everything; shells (s, 6, 4) convex bodies carved one after the other;
    inside[s] = 1: what lies in this one is marked. Returns tetrahedra, box number, mark."""
    T = np.empty((tmax, 4, 3))
    G = np.empty(tmax, np.int64)
    I = np.empty(tmax, np.bool_)
    nt = 0
    cap = 4096
    S = np.empty((cap, MF, MV, 3))
    Sv = np.empty((cap, MF), np.int64)
    Sf = np.empty(cap, np.int64)
    Sm = np.empty(cap, np.bool_)
    for m in range(len(boxes)):
        lo, hi = boxes[m, 0], boxes[m, 1]
        k = 0
        for d in range(3):
            a, b = (d + 1) % 3, (d + 2) % 3
            for e in range(2):
                for i, (p, q) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                    S[0, k, i, d] = hi[d] if e else lo[d]
                    S[0, k, i, a] = hi[a] if p else lo[a]
                    S[0, k, i, b] = hi[b] if q else lo[b]
                Sv[0, k] = 4
                k += 1
        Sf[0] = 6
        Sm[0] = False
        n = 1
        for p in range(len(endless)):
            for i in range(n):
                x, y = spread(S[i], Sv[i], Sf[i], endless[p, :3], endless[p, 3])
                if x < -tol and y > tol:
                    P, v, f = S[i].copy(), Sv[i].copy(), Sf[i]
                    Sf[i] = clip(P, v, f, endless[p, :3], endless[p, 3], 1.0, tol, S[i], Sv[i])
                    Sf[n] = clip(P, v, f, endless[p, :3], endless[p, 3], -1.0, tol, S[n], Sv[n])
                    Sm[n] = Sm[i]
                    n += 1
        for s in range(len(shells)):
            top = n
            for i in range(top):
                out = False
                for p in range(6):
                    x, y = spread(S[i], Sv[i], Sf[i], shells[s, p, :3], shells[s, p, 3])
                    if x >= -tol:
                        out = True
                if out:
                    continue
                for p in range(6):                      # what is above goes out, the rest stays in place
                    x, y = spread(S[i], Sv[i], Sf[i], shells[s, p, :3], shells[s, p, 3])
                    if y > tol:
                        P, v, f = S[i].copy(), Sv[i].copy(), Sf[i]
                        Sf[n] = clip(P, v, f, shells[s, p, :3], shells[s, p, 3], 1.0, tol, S[n], Sv[n])
                        Sm[n] = Sm[i]
                        n += 1
                        Sf[i] = clip(P, v, f, shells[s, p, :3], shells[s, p, 3], -1.0, tol, S[i], Sv[i])
                if inside[s]:
                    Sm[i] = True
        for i in range(n):
            a = S[i, 0, 0]
            for f in range(Sf[i]):
                for j in range(1, Sv[i, f] - 1):
                    u, v, w = S[i, f, 0] - a, S[i, f, j] - a, S[i, f, j + 1] - a
                    d = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0]) + u[2] * (v[0] * w[1] - v[1] * w[0])
                    if abs(d) > 1e-15 * tol ** 0:
                        T[nt, 0], T[nt, 1], T[nt, 2], T[nt, 3] = a, S[i, f, 0], S[i, f, j], S[i, f, j + 1]
                        G[nt] = m
                        I[nt] = Sm[i]
                        nt += 1
    return T[:nt], G[:nt], I[:nt]


@njit(cache=False)
def spl(p, t, h, B):
    """B[a, d]: value and two slopes."""
    if p == 1:
        B[0, 0], B[1, 0], B[0, 1], B[1, 1], B[0, 2], B[1, 2] = 1 - t, t, -1 / h, 1 / h, 0.0, 0.0
    elif p == 2:
        B[0, 0], B[1, 0], B[2, 0] = (1 - t) ** 2 / 2, 0.5 + t - t * t, t * t / 2
        B[0, 1], B[1, 1], B[2, 1] = (t - 1) / h, (1 - 2 * t) / h, t / h
        B[0, 2], B[1, 2], B[2, 2] = 1 / h ** 2, -2 / h ** 2, 1 / h ** 2
    else:
        B[0, 0], B[1, 0], B[2, 0], B[3, 0] = (1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t * t + 4) / 6, (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6, t ** 3 / 6
        B[0, 1], B[1, 1], B[2, 1], B[3, 1] = -(1 - t) ** 2 / 2 / h, (1.5 * t * t - 2 * t) / h, (-1.5 * t * t + t + 0.5) / h, t * t / 2 / h
        B[0, 2], B[1, 2], B[2, 2], B[3, 2] = (1 - t) / h ** 2, (3 * t - 2) / h ** 2, (1 - 3 * t) / h ** 2, t / h ** 2


@njit(parallel=True, cache=False)
def rows(T, h, S, S1, S2, film, H1, H2, wq, extra):
    """strain rows (n, 6, m) and speed rows (n, 3, m), times the root weight; edge fields in S (f, n), then the film scalar,
    then `extra` empty columns."""
    n, nF = len(T), len(S)
    m = nF * 54 + (64 if film else 0) + extra
    B = np.empty((n, 6, m))
    C = np.empty((n, 3, m))
    r2 = np.sqrt(2.0)
    for q in prange(n):
        L = np.empty((3, 4, 4, 3))
        for d in range(3):
            for p in (1, 2, 3):
                spl(p, T[q, d], h, L[d, p])
        w = wq[q]
        c = 0
        for f in range(nF):
            s, s1, s2 = S[f, q], S1[f, q], S2[f, q]
            for k in range(3):
                i, j = (k + 1) % 3, (k + 2) % 3
                D = (1 if k == 0 else 2, 1 if k == 1 else 2, 1 if k == 2 else 2)
                X, Y, Z = L[0, D[0]], L[1, D[1]], L[2, D[2]]
                for a in range(D[0] + 1):
                    for b in range(D[1] + 1):
                        for g in range(D[2] + 1):
                            N = X[a, 0] * Y[b, 0] * Z[g, 0]
                            g0, g1, g2 = X[a, 1] * Y[b, 0] * Z[g, 0], X[a, 0] * Y[b, 1] * Z[g, 0], X[a, 0] * Y[b, 0] * Z[g, 1]
                            h00, h11, h22 = X[a, 2] * Y[b, 0] * Z[g, 0], X[a, 0] * Y[b, 2] * Z[g, 0], X[a, 0] * Y[b, 0] * Z[g, 2]
                            h01, h02, h12 = X[a, 1] * Y[b, 1] * Z[g, 0], X[a, 1] * Y[b, 0] * Z[g, 1], X[a, 0] * Y[b, 1] * Z[g, 1]
                            p0, p1, p2 = s1[0] * N + s * g0, s1[1] * N + s * g1, s1[2] * N + s * g2
                            p00 = s2[0, 0] * N + 2 * s1[0] * g0 + s * h00
                            p11 = s2[1, 1] * N + 2 * s1[1] * g1 + s * h11
                            p22 = s2[2, 2] * N + 2 * s1[2] * g2 + s * h22
                            p01 = s2[0, 1] * N + s1[0] * g1 + s1[1] * g0 + s * h01
                            p02 = s2[0, 2] * N + s1[0] * g2 + s1[2] * g0 + s * h02
                            p12 = s2[1, 2] * N + s1[1] * g2 + s1[2] * g1 + s * h12
                            if k == 0:          # i = 1, j = 2
                                Pi, Pj, Pij, Pii, Pjj, Pik, Pjk = p1, p2, p12, p11, p22, p01, p02
                            elif k == 1:        # i = 2, j = 0
                                Pi, Pj, Pij, Pii, Pjj, Pik, Pjk = p2, p0, p02, p22, p00, p12, p01
                            else:
                                Pi, Pj, Pij, Pii, Pjj, Pik, Pjk = p0, p1, p01, p00, p11, p02, p12
                            C[q, i, c], C[q, j, c], C[q, k, c] = w * Pj, -w * Pi, 0.0
                            B[q, i, c], B[q, j, c], B[q, k, c] = w * r2 * Pij, -w * r2 * Pij, 0.0
                            # shear rows: 3 + (the direction left out)
                            B[q, 3 + k, c], B[q, 3 + j, c], B[q, 3 + i, c] = w * (Pjj - Pii), w * Pjk, -w * Pik
                            c += 1
        if film:
            X, Y, Z = L[0, 3], L[1, 3], L[2, 3]
            v, e = H1[q], H2[q]
            g = np.empty(3)
            M = np.empty((3, 3))
            J = np.empty((3, 3))
            for a in range(4):
                for b in range(4):
                    for d in range(4):
                        g[0], g[1], g[2] = X[a, 1] * Y[b, 0] * Z[d, 0], X[a, 0] * Y[b, 1] * Z[d, 0], X[a, 0] * Y[b, 0] * Z[d, 1]
                        M[0, 0], M[1, 1], M[2, 2] = X[a, 2] * Y[b, 0] * Z[d, 0], X[a, 0] * Y[b, 2] * Z[d, 0], X[a, 0] * Y[b, 0] * Z[d, 2]
                        M[0, 1] = M[1, 0] = X[a, 1] * Y[b, 1] * Z[d, 0]
                        M[0, 2] = M[2, 0] = X[a, 1] * Y[b, 0] * Z[d, 1]
                        M[1, 2] = M[2, 1] = X[a, 0] * Y[b, 1] * Z[d, 1]
                        for i in range(3):
                            j, k = (i + 1) % 3, (i + 2) % 3
                            C[q, i, c] = w * (g[j] * v[k] - g[k] * v[j])
                            for l in range(3):
                                J[i, l] = M[j, l] * v[k] - M[k, l] * v[j] + g[j] * e[k, l] - g[k] * e[j, l]
                        for i in range(3):
                            j, k = (i + 1) % 3, (i + 2) % 3
                            B[q, i, c] = w * r2 * J[i, i]
                            B[q, 3 + i, c] = w * (J[j, k] + J[k, j])
                        c += 1
    return B, C


@njit(parallel=True, cache=False)
def speed(T, h, S, S1, film, H1, x):
    """flow at the points from the local numbers x (edge fields, then film)."""
    n, nF = len(T), len(S)
    U = np.zeros((n, 3))
    for q in prange(n):
        L = np.empty((3, 4, 4, 3))
        for d in range(3):
            for p in (1, 2, 3):
                spl(p, T[q, d], h, L[d, p])
        # sums over the splines first, then the factors
        c = 0
        for f in range(nF):
            s, s1 = S[f, q], S1[f, q]
            for k in range(3):
                i, j = (k + 1) % 3, (k + 2) % 3
                D = (1 if k == 0 else 2, 1 if k == 1 else 2, 1 if k == 2 else 2)
                X, Y, Z = L[0, D[0]], L[1, D[1]], L[2, D[2]]
                N = g0 = g1 = g2 = 0.0
                for a in range(D[0] + 1):
                    for b in range(D[1] + 1):
                        for g in range(D[2] + 1):
                            y = x[c]
                            N += y * X[a, 0] * Y[b, 0] * Z[g, 0]
                            g0 += y * X[a, 1] * Y[b, 0] * Z[g, 0]
                            g1 += y * X[a, 0] * Y[b, 1] * Z[g, 0]
                            g2 += y * X[a, 0] * Y[b, 0] * Z[g, 1]
                            c += 1
                P = (s1[0] * N + s * g0, s1[1] * N + s * g1, s1[2] * N + s * g2)
                U[q, i] += P[j]
                U[q, j] -= P[i]
        if film:
            X, Y, Z = L[0, 3], L[1, 3], L[2, 3]
            g0 = g1 = g2 = 0.0
            for a in range(4):
                for b in range(4):
                    for d in range(4):
                        y = x[c]
                        g0 += y * X[a, 1] * Y[b, 0] * Z[d, 0]
                        g1 += y * X[a, 0] * Y[b, 1] * Z[d, 0]
                        g2 += y * X[a, 0] * Y[b, 0] * Z[d, 1]
                        c += 1
            v = H1[q]
            U[q, 0] += g1 * v[2] - g2 * v[1]
            U[q, 1] += g2 * v[0] - g0 * v[2]
            U[q, 2] += g0 * v[1] - g1 * v[0]
    return U
