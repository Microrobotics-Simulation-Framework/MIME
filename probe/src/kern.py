"""Inner loops: tensor splines times a factor, curl, push to the room, weighted rows (6 strain, 3 speed) of one piece; sparse pattern and scatter."""
import numpy as np, numba as nb
opt = dict(cache=True, fastmath=True, nogil=True)
HI = np.array([[4, 7, 8], [7, 5, 9], [8, 9, 6]])


@nb.njit(**opt)
def spl(t, m, p, x, o):                            # t[:m] knots, degree p (2 or 3): o[3, 4] = value and two slopes of the p+1 live splines; returns first index
    n = m - p - 1; i = p
    while i < n - 1 and x >= t[i + 1]: i += 1
    N = np.zeros((4, 5)); N[0, 1] = 1.             # N[q, 1+r] = spline i-q+r of degree q
    for q in range(1, p + 1):
        for r in range(q + 1):
            a = i - q + r; v = 0.; d = t[a + q] - t[a]
            if r > 0 and d > 0: v += (x - t[a]) / d * N[q - 1, r]
            d = t[a + q + 1] - t[a + 1]
            if r < q and d > 0: v += (t[a + q + 1] - x) / d * N[q - 1, r + 1]
            N[q, 1 + r] = v
    for r in range(p + 1):
        o[0, r] = N[p, 1 + r]; a = i - p + r; d1 = t[a + p] - t[a]; d2 = t[a + p + 1] - t[a + 1]; u = v = 0.
        c1 = p / d1 if r > 0 and d1 > 0 else 0.; c2 = p / d2 if r < p and d2 > 0 else 0.
        o[1, r] = (c1 * N[p - 1, r] if r > 0 else 0.) - (c2 * N[p - 1, r + 1] if r < p else 0.)
        s = 0.
        for w, b, c in ((0, a, c1), (1, a + 1, -c2)):  # slope of the two splines of degree p-1 with first knots a, a+1
            if c == 0.: continue
            rr = r - 1 + w; e1 = t[b + p - 1] - t[b]; e2 = t[b + p] - t[b + 1]
            if rr > 0 and e1 > 0: s += c * (p - 1) / e1 * N[p - 2, rr]
            if rr < p - 1 and e2 > 0: s -= c * (p - 1) / e2 * N[p - 2, rr + 1]
        o[2, r] = s
    return i - p


@nb.njit(**opt)
def boxes(X, phi, kn, ln, fb, box):
    """live index boxes of one piece. X[b, q, 3], phi[f, q, 10], kn[f, 3, :], ln[f, 3]; box[f, 3, 3, 2] = first, count for potential part m and axis d; returns functions"""
    tot = 0; nf, nq = phi.shape[:2]
    for f in range(nf):
        lo = np.full((3, 2), 10**9); hi = np.full((3, 2), -1)
        for q in range(nq):
            if phi[f, q, 0] == 0. and phi[f, q, 4] == 0. and phi[f, q, 5] == 0. and phi[f, q, 6] == 0.: continue
            for d in range(3):
                t = kn[f, d]; n = ln[f, d] - 4; i = 3; x = X[fb[f], q, d]
                while i < n - 1 and x >= t[i + 1]: i += 1
                lo[d, 0] = min(lo[d, 0], i - 3); hi[d, 0] = max(hi[d, 0], i + 1); j = i - 3; lo[d, 1] = min(lo[d, 1], j); hi[d, 1] = max(hi[d, 1], j + 3)
        for m in range(3):
            c = 1
            for d in range(3):
                g = 1 if d == m else 0; box[f, m, d, 0] = lo[d, g]; box[f, m, d, 1] = max(0, hi[d, g] - lo[d, g]) if hi[d, 0] >= 0 else 0; c *= box[f, m, d, 1]
            tot += c
    return tot


@nb.njit(**opt)
def columns(box, off, shp, I):
    c = 0
    for f in range(box.shape[0]):
        for m in range(3):
            b = box[f, m]
            for i in range(b[0, 1]):
                for j in range(b[1, 1]):
                    for k in range(b[2, 1]): I[c] = off[f, m] + ((b[0, 0] + i) * shp[f, m, 1] + b[1, 0] + j) * shp[f, m, 2] + b[2, 0] + k; c += 1


@nb.njit(**opt)
def rows(X, phi, kn, ln, fb, box, P, Q, dP, wv, wu, nr, B):
    """B[nr*q + row, column]; P = J/det, Q = inverse of J, dP = slope of P in rest place; wv, wu: weights (roots) of strain and speed"""
    nf, nq = phi.shape[:2]; v = np.zeros((3, 2, 3, 4)); st = np.zeros((3, 2), np.int64); L = np.zeros((9, 10)); R = np.zeros((9, 10)); s2 = np.sqrt(2.); SA = np.array([0, 1, 2, 0, 0, 1]); SB = np.array([0, 1, 2, 1, 2, 2]); c0 = 0; B[:] = 0; tj = np.zeros(10)
    TT = np.zeros((6, 3, 3)); TS = np.zeros((6, 3))
    for f in range(nf):
        b = fb[f]; tot = 0
        for m in range(3): tot += box[f, m, 0, 1] * box[f, m, 1, 1] * box[f, m, 2, 1]
        if tot == 0: continue
        for q in range(nq):
            h = phi[f, q]
            if h[0] == 0. and h[4] == 0. and h[5] == 0. and h[6] == 0.: continue
            for d in range(3): st[d, 0] = spl(kn[f, d], ln[f, d], 3, X[b, q, d], v[d, 0]); st[d, 1] = spl(kn[f, d, 1:], ln[f, d] - 2, 2, X[b, q, d], v[d, 1])
            p, qi, dp = P[b, q], Q[b, q], dP[b, q]
            for r in range(6):
                a, e = SA[r], SB[r]; w = wv[q] * (s2 if r < 3 else 1.)
                for i in range(3):
                    s = 0.
                    for l in range(3):
                        TT[r, i, l] = w * (p[a, i] * qi[l, e] + (p[e, i] * qi[l, a] if r > 2 else 0.)); s += dp[a, i, l] * qi[l, e] + (dp[e, i, l] * qi[l, a] if r > 2 else 0.)
                    TS[r, i] = w * s
            c1 = c0
            for m in range(3):
                i, j = (m + 1) % 3, (m + 2) % 3; L[:] = 0.
                for r in range(6):
                    L[r, 1 + j] += TS[r, i]; L[r, 1 + i] -= TS[r, j]
                    for l in range(3): L[r, HI[j, l]] += TT[r, i, l]; L[r, HI[i, l]] -= TT[r, j, l]
                if nr == 9:
                    for r in range(3): L[6 + r, 1 + j] = wu[q] * p[r, i]; L[6 + r, 1 + i] = -wu[q] * p[r, j]
                for r in range(nr):                # times the factor's jet
                    a = L[r]; s = 0.
                    for n in range(1, 10): s += a[n] * h[n]
                    R[r, 0] = s
                    for l in range(3): R[r, 1 + l] = a[1 + l] * h[0] + 2 * a[4 + l] * h[1 + l]
                    R[r, 1] += a[7] * h[2] + a[8] * h[3]; R[r, 2] += a[7] * h[1] + a[9] * h[3]; R[r, 3] += a[8] * h[1] + a[9] * h[2]
                    for n in range(4, 10): R[r, n] = a[n] * h[0]
                bx = box[f, m]; g = [1 if d == m else 0 for d in range(3)]; nz, ny = bx[2, 1], bx[1, 1]; vx, vy, vz = v[0, g[0]], v[1, g[1]], v[2, g[2]]; a0, a1, a2 = st[0, g[0]] - bx[0, 0], st[1, g[1]] - bx[1, 0], st[2, g[2]] - bx[2, 0]
                for ix in range(4 - g[0]):
                    for iy in range(4 - g[1]):
                        c = c1 + ((a0 + ix) * ny + a1 + iy) * nz + a2; x0, x1, x2, y0, y1, y2 = vx[0, ix], vx[1, ix], vx[2, ix], vy[0, iy], vy[1, iy], vy[2, iy]
                        for r in range(nr):
                            z0 = R[r, 0] * x0 * y0 + R[r, 1] * x1 * y0 + R[r, 2] * x0 * y1 + R[r, 4] * x2 * y0 + R[r, 5] * x0 * y2 + R[r, 7] * x1 * y1; z1 = R[r, 3] * x0 * y0 + R[r, 8] * x1 * y0 + R[r, 9] * x0 * y1; z2 = R[r, 6] * x0 * y0
                            for iz in range(4 - g[2]): B[nr * q + r, c + iz] = z0 * vz[0, iz] + z1 * vz[1, iz] + z2 * vz[2, iz]
                c1 += bx[0, 1] * ny * nz
        c0 += tot


@nb.njit(cache=True)
def pattern(N, ep, ei):                            # upper pattern from sorted index lists of pieces
    cnt = np.zeros(N + 1, np.int64)
    for i in ei: cnt[i + 1] += 1
    cp = np.cumsum(cnt); fill = cp[:-1].copy(); el = np.empty(len(ei), np.int32); wh = np.empty(len(ei), np.int32)
    for e in range(len(ep) - 1):
        for k in range(ep[e], ep[e + 1]): i = ei[k]; el[fill[i]] = e; wh[fill[i]] = k - ep[e]; fill[i] += 1
    mark = np.full(N, -1, np.int32); ip = np.zeros(N + 1, np.int64)
    for r in range(2):
        mark[:] = -1; t = 0
        if r == 1: idx = np.empty(ip[N], np.int32)
        for i in range(N):
            s = t
            for k in range(cp[i], cp[i + 1]):
                e = el[k]
                for a in range(ep[e] + wh[k], ep[e + 1]):
                    j = ei[a]
                    if mark[j] != i:
                        mark[j] = i
                        if r == 1: idx[t] = j
                        t += 1
            if r == 0: ip[i + 1] = t
            else: idx[s:t] = np.sort(idx[s:t])
    return ip, idx


@nb.njit(cache=True)
def scatter(ip, idx, val, I, Ke):                  # I sorted; Ke full or upper (rows <= columns)
    n = len(I)
    for a in range(n):
        i = I[a]; lo = ip[i]; hi = ip[i + 1]; b = a
        while b < n:
            j = I[b]; l, h = lo, hi
            while l < h:
                m = (l + h) // 2
                if idx[m] < j: l = m + 1
                else: h = m
            lo = l
            while b < n and lo < hi and idx[lo] == I[b]: val[lo] += Ke[a, b]; lo += 1; b += 1


@nb.njit(**opt)
def fold(B, o, g, n):                              # columns joined with their mirrored partners
    C = np.zeros((B.shape[0], n))
    for r in range(B.shape[0]):
        for i in range(len(o)):
            if o[i] >= 0: C[r, o[i]] += g[i] * B[r, i]
    return C


@nb.njit(cache=True)
def scale(ip, ix, va, d):
    for i in range(len(d)):
        for k in range(ip[i], ip[i + 1]): va[k] *= d[i] * d[ix[k]]
