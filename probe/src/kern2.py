"""Inner loops of the march: a body's own map (even cubic splines, three speeds at each number), its inverse, and the raw rows (9 slopes of speed, 3 speeds) kept or summed."""
import numpy as np, numba as nb
from kern import spl, HI
opt = dict(cache=True, fastmath=True)


@nb.njit(**opt)
def cub(u, h, o):
    a = 1 - u; o[0, 0] = a**3 / 6; o[0, 1] = (3 * u**3 - 6 * u * u + 4) / 6; o[0, 2] = (3 * a**3 - 6 * a * a + 4) / 6; o[0, 3] = u**3 / 6
    o[1, 0] = -a * a / 2 / h; o[1, 1] = (3 * u * u - 4 * u) / 2 / h; o[1, 2] = -(3 * a * a - 4 * a) / 2 / h; o[1, 3] = u * u / 2 / h
    o[2, 0] = a / h / h; o[2, 1] = (3 * u - 2) / h / h; o[2, 2] = (3 * a - 2) / h / h; o[2, 3] = u / h / h


@nb.njit(**opt)
def mapev(c, lo, h, X, x, J, M):
    n = c.shape; b = np.zeros((3, 3, 4)); s = np.zeros(3, np.int64)
    for q in range(len(X)):
        for d in range(3): t = (X[q, d] - lo[d]) / h; i = min(max(int(np.floor(t)), 0), n[d] - 4); s[d] = i; cub(t - i, h, b[d])
        x[q] = 0; J[q] = 0; M[q] = 0
        for i in range(4):
            for j in range(4):
                a0, a1, a2, a3, a4, a5 = b[0, 0, i] * b[1, 0, j], b[0, 1, i] * b[1, 0, j], b[0, 0, i] * b[1, 1, j], b[0, 2, i] * b[1, 0, j], b[0, 0, i] * b[1, 2, j], b[0, 1, i] * b[1, 1, j]
                for k in range(4):
                    z0, z1, z2 = b[2, 0, k], b[2, 1, k], b[2, 2, k]
                    for e in range(3):
                        v = c[s[0] + i, s[1] + j, s[2] + k, e]; x[q, e] += v * a0 * z0; J[q, e, 0] += v * a1 * z0; J[q, e, 1] += v * a2 * z0; J[q, e, 2] += v * a0 * z1
                        M[q, e, 0, 0] += v * a3 * z0; M[q, e, 1, 1] += v * a4 * z0; M[q, e, 2, 2] += v * a0 * z2; M[q, e, 0, 1] += v * a5 * z0; M[q, e, 0, 2] += v * a1 * z1; M[q, e, 1, 2] += v * a2 * z1
        for e in range(3): M[q, e, 1, 0] = M[q, e, 0, 1]; M[q, e, 2, 0] = M[q, e, 0, 2]; M[q, e, 2, 1] = M[q, e, 1, 2]


@nb.njit(**opt)
def mapinv(c, lo, h, x, X):                         # Newton from the guess in X; returns the largest miss; points that leave the grid get X = 99
    n = c.shape; b = np.zeros((3, 3, 4)); s = np.zeros(3, np.int64); up = np.array([lo[d] + (n[d] - 3) * h for d in range(3)]); J = np.zeros((3, 3)); y = np.zeros(3); bad = 0.
    for q in range(len(x)):
        ok = False; r = 0.
        for it in range(25):
            for d in range(3): X[q, d] = min(max(X[q, d], lo[d]), up[d]); t = (X[q, d] - lo[d]) / h; i = min(int(np.floor(t)), n[d] - 4); s[d] = i; cub(t - i, h, b[d])
            y[:] = 0; J[:] = 0
            for i in range(4):
                for j in range(4):
                    a0, a1, a2 = b[0, 0, i] * b[1, 0, j], b[0, 1, i] * b[1, 0, j], b[0, 0, i] * b[1, 1, j]
                    for k in range(4):
                        for e in range(3): v = c[s[0] + i, s[1] + j, s[2] + k, e]; y[e] += v * a0 * b[2, 0, k]; J[e, 0] += v * a1 * b[2, 0, k]; J[e, 1] += v * a2 * b[2, 0, k]; J[e, 2] += v * a0 * b[2, 1, k]
            r0, r1, r2 = x[q, 0] - y[0], x[q, 1] - y[1], x[q, 2] - y[2]; r = abs(r0) + abs(r1) + abs(r2)
            if r < 1e-11: ok = True; break
            A = J; c0 = A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]; c1 = A[1, 2] * A[2, 0] - A[1, 0] * A[2, 2]; c2 = A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]; D = A[0, 0] * c0 + A[0, 1] * c1 + A[0, 2] * c2
            if abs(D) < .02: D = .02
            d0 = (c0 * r0 + (A[0, 2] * A[2, 1] - A[0, 1] * A[2, 2]) * r1 + (A[0, 1] * A[1, 2] - A[0, 2] * A[1, 1]) * r2) / D; d1 = (c1 * r0 + (A[0, 0] * A[2, 2] - A[0, 2] * A[2, 0]) * r1 + (A[0, 2] * A[1, 0] - A[0, 0] * A[1, 2]) * r2) / D; d2 = (c2 * r0 + (A[0, 1] * A[2, 0] - A[0, 0] * A[2, 1]) * r1 + (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]) * r2) / D
            m = max(abs(d0), abs(d1), abs(d2)); f = min(1., .7 / max(m, 1e-300)); X[q, 0] += f * d0; X[q, 1] += f * d1; X[q, 2] += f * d2
        if not ok:
            if r > 1e-9: X[q] = 99.
            else: bad = max(bad, r)
    return bad


@nb.njit(**opt)
def basis(X, lo, h, n, I, B):                       # one block of 64 columns a point
    b = np.zeros((3, 3, 4)); s = np.zeros(3, np.int64)
    for q in range(len(X)):
        for d in range(3): t = (X[q, d] - lo[d]) / h; i = min(max(int(np.floor(t)), 0), n[d] - 4); s[d] = i; cub(t - i, h, b[d])
        r = 0
        for i in range(4):
            for j in range(4):
                for k in range(4): I[q, r] = ((s[0] + i) * n[1] + s[1] + j) * n[2] + s[2] + k; B[q, r] = b[0, 0, i] * b[1, 0, j] * b[2, 0, k]; r += 1


@nb.njit(cache=True, fastmath=True, nogil=True)
def raw(X, phi, kn, ln, fb, box, off, shp, P, Q, dP, c, B, G):
    """keep = len(c) == 0: B[12 q + row, column] = rows of one piece (as in kern.rows, but plain slopes du_a/dx_e, a major, then the speed). Else G[q, 12] = the sums with the numbers c"""
    keep = len(c) == 0; nf, nq = phi.shape[:2]; v = np.zeros((3, 2, 3, 4)); st = np.zeros((3, 2), np.int64); L = np.zeros((12, 10)); R = np.zeros((12, 10)); c0 = 0; TT = np.zeros((9, 3, 3)); TS = np.zeros((9, 3)); D = np.zeros(10)
    if keep: B[:] = 0
    else: G[:] = 0
    for f in range(nf):
        b = fb[f]; tot = 0
        if keep:
            for m in range(3): tot += box[f, m, 0, 1] * box[f, m, 1, 1] * box[f, m, 2, 1]
            if tot == 0: continue
        for q in range(nq):
            h = phi[f, q]
            if h[0] == 0. and h[4] == 0. and h[5] == 0. and h[6] == 0.: continue
            for d in range(3): st[d, 0] = spl(kn[f, d], ln[f, d], 3, X[b, q, d], v[d, 0]); st[d, 1] = spl(kn[f, d, 1:], ln[f, d] - 2, 2, X[b, q, d], v[d, 1])
            p, qi, dp = P[b, q], Q[b, q], dP[b, q]
            for a in range(3):
                for e in range(3):
                    r = 3 * a + e
                    for i in range(3):
                        s = 0.
                        for l in range(3): TT[r, i, l] = p[a, i] * qi[l, e]; s += dp[a, i, l] * qi[l, e]
                        TS[r, i] = s
            c1 = c0
            for m in range(3):
                i, j = (m + 1) % 3, (m + 2) % 3; L[:] = 0.
                for r in range(9):
                    L[r, 1 + j] += TS[r, i]; L[r, 1 + i] -= TS[r, j]
                    for l in range(3): L[r, HI[j, l]] += TT[r, i, l]; L[r, HI[i, l]] -= TT[r, j, l]
                for r in range(3): L[9 + r, 1 + j] = p[r, i]; L[9 + r, 1 + i] = -p[r, j]
                for r in range(12):
                    a_ = L[r]; s = 0.
                    for n in range(1, 10): s += a_[n] * h[n]
                    R[r, 0] = s
                    for l in range(3): R[r, 1 + l] = a_[1 + l] * h[0] + 2 * a_[4 + l] * h[1 + l]
                    R[r, 1] += a_[7] * h[2] + a_[8] * h[3]; R[r, 2] += a_[7] * h[1] + a_[9] * h[3]; R[r, 3] += a_[8] * h[1] + a_[9] * h[2]
                    for n in range(4, 10): R[r, n] = a_[n] * h[0]
                g = [1 if d == m else 0 for d in range(3)]; vx, vy, vz = v[0, g[0]], v[1, g[1]], v[2, g[2]]
                if keep: bx = box[f, m]; nz, ny = bx[2, 1], bx[1, 1]; a0, a1, a2 = st[0, g[0]] - bx[0, 0], st[1, g[1]] - bx[1, 0], st[2, g[2]] - bx[2, 0]
                D[:] = 0
                for ix in range(4 - g[0]):
                    for iy in range(4 - g[1]):
                        x0, x1, x2, y0, y1, y2 = vx[0, ix], vx[1, ix], vx[2, ix], vy[0, iy], vy[1, iy], vy[2, iy]
                        if keep:
                            cc = c1 + ((a0 + ix) * ny + a1 + iy) * nz + a2
                            for r in range(12):
                                z0 = R[r, 0] * x0 * y0 + R[r, 1] * x1 * y0 + R[r, 2] * x0 * y1 + R[r, 4] * x2 * y0 + R[r, 5] * x0 * y2 + R[r, 7] * x1 * y1; z1 = R[r, 3] * x0 * y0 + R[r, 8] * x1 * y0 + R[r, 9] * x0 * y1; z2 = R[r, 6] * x0 * y0
                                for iz in range(4 - g[2]): B[12 * q + r, cc + iz] = z0 * vz[0, iz] + z1 * vz[1, iz] + z2 * vz[2, iz]
                        else:
                            cc = off[f, m] + ((st[0, g[0]] + ix) * shp[f, m, 1] + st[1, g[1]] + iy) * shp[f, m, 2] + st[2, g[2]]; s0 = s1 = s2 = 0.
                            for iz in range(4 - g[2]): t = c[cc + iz]; s0 += t * vz[0, iz]; s1 += t * vz[1, iz]; s2 += t * vz[2, iz]
                            D[0] += x0 * y0 * s0; D[1] += x1 * y0 * s0; D[2] += x0 * y1 * s0; D[3] += x0 * y0 * s1; D[4] += x2 * y0 * s0; D[5] += x0 * y2 * s0; D[6] += x0 * y0 * s2; D[7] += x1 * y1 * s0; D[8] += x1 * y0 * s1; D[9] += x0 * y1 * s1
                if keep: c1 += bx[0, 1] * ny * nz
                else:
                    for r in range(12):
                        s = 0.
                        for n in range(10): s += R[r, n] * D[n]
                        G[q, r] += s
        c0 += tot
