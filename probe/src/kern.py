"""Kernels: truncated power series (order 3) of the wall potentials of a box, a ball and a room; integration points of a small box cut by a convex body; rows of the discrete problem; values of a solved field."""
import itertools
import numpy as np, numba as nb

jit = nb.njit(cache=True, fastmath=True, nogil=True); fun = nb.njit(cache=True, fastmath=True, nogil=True, inline='never')
EX = [e for o in range(4) for e in itertools.product(range(o, -1, -1), repeat=3) if sum(e) == o]; IM = {e: i for i, e in enumerate(EX)}; E2 = np.array(EX[:10])
_P = np.array([(i, j, IM[tuple(np.add(a, b))]) for i, a in enumerate(EX) for j, b in enumerate(EX) if sum(a) + sum(b) < 4], np.int64); PR = {n: _P[_P[:, 2] < n] for n in (10, 20)}
DEG = np.array([sum(e) for e in EX]); P11 = _P[(DEG[_P[:, 0]] > 0) & (DEG[_P[:, 1]] > 0)]; P12 = P11[DEG[P11[:, 1]] > 1]
DX = [np.array([IM[tuple(np.add(EX[k], np.eye(3, dtype=int)[d]))] for k in range(10)]) for d in range(3)]; DF = [np.array([EX[k][d] + 1. for k in range(10)]) for d in range(3)]


@fun
def _mul(a, b, c, P):
    for q in range(len(P)):
        x = a[P[q, 0]]; y = b[P[q, 1]]; z = c[P[q, 2]]
        for t in range(len(z)): z[t] += x[t] * y[t]


def mul(a, b, n=20): c = np.zeros((n, a.shape[1])); _mul(a, b, c, PR[n]); return c
def comp(a, d, n=20):
    e = a[:n].copy(); e[0] = 0; r = d[1] * e; r[0] += d[0]; p = e
    for q in d[2:]: p = mul(p, e, n); r += q * p
    return r
def rec(a, n=20): i = 1 / a[0]; return comp(a, [i, -i * i, i ** 3, -i ** 4][:4 if n == 20 else 3], n)
def lin(X, d, p, sg=1., n=20): r = np.zeros((n, len(X))); r[0] = sg * (X[:, d] - p); r[1 + d] = sg; return r
def grad(a): return [a[DX[d]] * DF[d][:, None] for d in range(3)]


@fun
def vmul(a, b, c, P, m):
    c[:, :m] = 0
    for q in range(len(P)):
        x, y, z = a[P[q, 0]], b[P[q, 1]], c[P[q, 2]]
        for t in range(m): z[t] += x[t] * y[t]


@fun
def vcomp(a, f, c, w1, w2, w3, P11, P12, m):
    w1[0, :m] = 0
    for k in range(1, 20):
        for t in range(m): w1[k, t] = a[k, t]
    vmul(w1, w1, w2, P11, m); vmul(w1, w2, w3, P12, m)
    for k in range(20):
        for t in range(m): c[k, t] = f[1, t] * w1[k, t] + f[2, t] * w2[k, t] + f[3, t] * w3[k, t]
    for t in range(m): c[0, t] += f[0, t]


@fun
def vpow(v, f, m):
    for t in range(m): i = 1 / v[t]; f[0, t] = i; f[1, t] = -i * i; f[2, t] = i * i * i; f[3, t] = -i * i * i * i


@fun
def atq(v, f, m):
    """atan(v) / v and normalised derivatives"""
    for t in range(m):
        x = v[t]; w = 1 / (1 + x * x)
        if abs(x) < .1:
            v2 = x * x; g0 = g1 = g2 = g3 = 0.; pw = 1.
            for k in range(10):
                cc = (1. if k % 2 == 0 else -1.) / (2 * k + 1); mm = 2 * k; g0 += cc * pw; pw *= v2
            pw = 1.
            for k in range(1, 11): cc = (1. if k % 2 == 0 else -1.) / (2 * k + 1); mm = 2 * k; g1 += cc * mm * pw * x; g2 += cc * mm * (mm - 1) / 2 * pw; pw *= v2
            pw = 1.
            for k in range(2, 12): cc = (1. if k % 2 == 0 else -1.) / (2 * k + 1); mm = 2 * k; g3 += cc * mm * (mm - 1) * (mm - 2) / 6 * pw * x; pw *= v2
            f[0, t] = g0; f[1, t] = g1; f[2, t] = g2; f[3, t] = g3
        else: a0 = np.arctan(x) / x; a1 = (w - a0) / x; a2 = (-x * w * w - a1) / x; f[0, t] = a0; f[1, t] = a1; f[2, t] = a2; f[3, t] = ((3 * x * x - 1) / 3 * w ** 3 - a2) / x


@fun
def isq(r, f, m):
    for t in range(m): i = 1 / r[t]; s = np.sqrt(i); f[0, t] = s; f[1, t] = -.5 * s * i; f[2, t] = .375 * s * i * i; f[3, t] = -.3125 * s * i * i * i


@fun
def boxpot(X, h, R, PR, P11, P12, B, out):
    """(1 / 2 pi) x surface integral of 1 / distance^3 over the box |x| < h; X in the box's own frame (columns of R), series in room directions.
    Each face: sum over its corners of atan(x y / (z r)) / z. Outside the face's strip the corners go in pairs, whose sum has no division by z: smooth on the planes of the faces."""
    W = np.zeros((26, 20, B)); f = np.zeros((4, B)); w1, w2, w3 = W[0], W[1], W[2]; idx = np.empty(B, np.int64); n = np.zeros(B); far = np.zeros(B, np.bool_); out[:] = 0
    x, z, y1, y2, r2, a1, a2, s1, s2, p1, p2, t1, t2, D, E, g, q, u = W[3], W[4], W[5], W[6], W[7], W[8], W[9], W[10], W[11], W[12], W[13], W[14], W[15], W[16], W[17], W[18], W[19], W[20]; iz, xy, c, e = W[21], W[22], W[23], W[24]
    for d in range(3):
        for mode in range(3):
            a, b = ((d + 1) % 3, (d + 2) % 3) if mode < 2 else ((d + 2) % 3, (d + 1) % 3); p0 = 0
            while p0 < len(X):
                m = 0
                while p0 < len(X) and m < B:
                    ob = abs(X[p0, (d + 2) % 3]) - h[(d + 2) % 3]; oa = abs(X[p0, (d + 1) % 3]) - h[(d + 1) % 3]; k = 0 if max(oa, ob) < 0 else 1 if ob >= oa else 2
                    if k == mode: idx[m] = p0; m += 1
                    p0 += 1
                if not m: continue
                for sd in range(2):
                    z[:] = 0
                    for t in range(m):
                        z[0, t] = X[idx[t], d] - (2 * sd - 1) * h[d]
                        if mode == 0 and abs(z[0, t]) < 1e-13: z[0, t] = 1e-13
                        for k in range(3): z[1 + k, t] = R[k, d]
                    vmul(z, z, a1, PR, m)
                    if mode == 0: vpow(z[0], f, m); vcomp(z, f, iz, w1, w2, w3, P11, P12, m); n[:] = 0
                    for su in range(2):
                        s = 2 * su - 1; x[:] = 0
                        for t in range(m):
                            x[0, t] = s * (X[idx[t], a] - s * h[a])
                            for k in range(3): x[1 + k, t] = s * R[k, a]
                        vmul(x, x, a2, PR, m)
                        if mode:
                            y1[:] = 0; y2[:] = 0; t1[:] = 0
                            for t in range(m):
                                v = X[idx[t], b]; o = 1. if v > 0 else -1.; y1[0, t] = o * v - h[b]; y2[0, t] = o * v + h[b]; t1[0, t] = -4 * h[b] * o * v
                                for k in range(3): y1[1 + k, t] = o * R[k, b]; y2[1 + k, t] = o * R[k, b]; t1[1 + k, t] = -4 * h[b] * o * R[k, b]
                            vmul(y1, y1, p1, PR, m); vmul(y2, y2, p2, PR, m)
                            for k in range(10):
                                for t in range(m): r2[k, t] = a1[k, t] + a2[k, t]; E[k, t] = r2[k, t] + p1[k, t] + p2[k, t]; p1[k, t] += r2[k, t]; p2[k, t] += r2[k, t]
                            r2[10:] = 0; E[10:] = 0; p1[10:] = 0; p2[10:] = 0
                            isq(p1[0], f, m); vcomp(p1, f, s1, w1, w2, w3, P11, P12, m); isq(p2[0], f, m); vcomp(p2, f, s2, w1, w2, w3, P11, P12, m); vmul(s1, s2, u, PR, m)
                            vmul(p1, s1, c, PR, m); vmul(p2, s2, e, PR, m)                      # r1, r2
                            vmul(y1, e, g, PR, m); vmul(y2, c, q, PR, m)
                            for k in range(20):
                                for t in range(m): g[k, t] += q[k, t]
                            vpow(g[0], f, m); vcomp(g, f, q, w1, w2, w3, P11, P12, m); vmul(t1, u, g, PR, m); vmul(g, q, D, PR, m)
                            vmul(c, e, g, PR, m); vmul(y1, y2, q, PR, m)
                            for k in range(20):
                                for t in range(m): g[k, t] += q[k, t]
                            vpow(g[0], f, m); vcomp(g, f, q, w1, w2, w3, P11, P12, m); vmul(E, u, g, PR, m); vmul(g, q, t2, PR, m); vmul(t2, a2, g, PR, m)
                            for k in range(20):
                                for t in range(m): g[k, t] = -g[k, t]
                            for t in range(m): g[0, t] += 1
                            vpow(g[0], f, m); vcomp(g, f, q, w1, w2, w3, P11, P12, m); vmul(x, D, t1, PR, m); vmul(t1, q, g, PR, m); vmul(z, g, q, PR, m); atq(q[0], f, m); vcomp(q, f, t1, w1, w2, w3, P11, P12, m); vmul(t1, g, u, PR, m)
                            for k in range(20):
                                for t in range(m): out[k, idx[t]] += u[k, t]
                            continue
                        for sv in range(2):
                            o = 2 * sv - 1; y1[:] = 0
                            for t in range(m):
                                y1[0, t] = o * (X[idx[t], b] - o * h[b])
                                for k in range(3): y1[1 + k, t] = o * R[k, b]
                            vmul(y1, y1, p1, PR, m)
                            for k in range(20):
                                for t in range(m): p1[k, t] += a1[k, t] + a2[k, t]
                            isq(p1[0], f, m); vcomp(p1, f, s1, w1, w2, w3, P11, P12, m); vmul(x, y1, xy, PR, m); vmul(xy, s1, c, PR, m)
                            for t in range(m):
                                far[t] = abs(c[0, t]) >= abs(z[0, t]); n[t] += np.sign(c[0, t]) * np.sign(z[0, t]) if far[t] else 0.
                            for k in range(20):
                                for t in range(m): p2[k, t] = c[k, t] if far[t] else z[k, t]; e[k, t] = z[k, t] if far[t] else c[k, t]
                            vpow(p2[0], f, m); vcomp(p2, f, u, w1, w2, w3, P11, P12, m); vmul(e, u, q, PR, m); atq(q[0], f, m); vcomp(q, f, t1, w1, w2, w3, P11, P12, m)
                            vmul(t1, u, D, PR, m)                                                # far: atan(z / c) / z = atq(q) / c
                            vmul(t1, q, t2, PR, m); vmul(t2, iz, g, PR, m)                        # near: atan(c / z) / z
                            for k in range(20):
                                for t in range(m): out[k, idx[t]] += -D[k, t] if far[t] else g[k, t]
                    if mode == 0:
                        for k in range(20):
                            for t in range(m): out[k, idx[t]] += n[t] * np.pi / 2 * iz[k, t]
    out /= 2 * np.pi


# ---------------- integration points: nested lines with every break in closed form
NG = 13
GX = np.zeros((NG, NG)); GW = np.zeros((NG, NG))
for _n in range(1, NG): _x, _w = np.polynomial.legendre.leggauss(_n); GX[_n, :_n] = (_x + 1) / 2; GW[_n, :_n] = _w / 2


@jit
def few(n, L, w):
    """points on a piece of width w of a box of width L: n, less one for each halving, at least 3"""
    k = n
    while w < .75 * L and k > 3: w *= 2; k -= 1
    return k


@jit
def brk(b, m, lo, hi):
    """sort the breaks b[:m] inside (lo, hi); returns count incl. ends"""
    k = 1; o = np.empty(m + 2); o[0] = lo
    c = np.sort(b[:m])
    for v in c:
        if v > o[k - 1] + 1e-10 * (hi - lo) and v < hi - 1e-10 * (hi - lo): o[k] = v; k += 1
    o[k] = hi; return o[:k + 1]


@jit
def cutbox(lo, hi, c, R, H, n, out):
    """points of the box lo..hi outside the turned box (centre c, axes = columns of R, half widths H). Lines along the axis nearest the normal."""
    m = (lo + hi) / 2 - c; q = np.zeros(3)
    for l in range(3):
        for k in range(3): q[l] += R[k, l] * m[k]
    j = 0
    for l in range(3):
        if abs(q[l]) - H[l] > abs(q[j]) - H[j]: j = l
    d = 0
    for k in range(3):
        if abs(R[k, j]) > abs(R[d, j]) + 1e-9: d = k
    u = (d + 1) % 3; v = (d + 2) % 3; L = hi - lo; k = 0
    V = np.empty((8, 3)); Ed = np.empty((12, 2), np.int64); ne = 0
    for i in range(8):
        s = (1. if i & 1 else -1., 1. if i & 2 else -1., 1. if i & 4 else -1.)
        for a in range(3): V[i, a] = c[a] + R[a, 0] * H[0] * s[0] + R[a, 1] * H[1] * s[1] + R[a, 2] * H[2] * s[2]
        for b in (1, 2, 4):
            if not i & b: Ed[ne, 0] = i; Ed[ne, 1] = i | b; ne += 1
    b = np.empty(100); nbk = 0
    for i in range(8): b[nbk] = V[i, u]; nbk += 1
    for e in range(12):                                   # edges through the box's faces
        A = V[Ed[e, 0]]; B = V[Ed[e, 1]]
        for a in (v, d):
            for p in (lo[a], hi[a]):
                if (A[a] - p) * (B[a] - p) < 0: b[nbk] = A[u] + (B[u] - A[u]) * (p - A[a]) / (B[a] - A[a]); nbk += 1
    for l in range(3):                                    # faces through the box's edges along u
        for s in (-1., 1.):
            if abs(R[u, l]) > 1e-12:
                for p in (lo[v], hi[v]):
                    for w in (lo[d], hi[d]): b[nbk] = c[u] + (s * H[l] - R[v, l] * (p - c[v]) - R[d, l] * (w - c[d])) / R[u, l]; nbk += 1
    U = brk(b, nbk, lo[u], hi[u]); x = np.empty(3); bv = np.empty(80)
    for i in range(len(U) - 1):
        wu = U[i + 1] - U[i]; nu = few(n, L[u], wu)
        for iu in range(nu):
            x[u] = U[i] + wu * GX[nu, iu]; w1 = wu * GW[nu, iu]; nv = 0
            for e in range(12):
                A = V[Ed[e, 0]]; B = V[Ed[e, 1]]
                if (A[u] - x[u]) * (B[u] - x[u]) < 0: bv[nv] = A[v] + (B[v] - A[v]) * (x[u] - A[u]) / (B[u] - A[u]); nv += 1
            for l in range(3):
                for s in (-1., 1.):
                    if abs(R[v, l]) > 1e-12:
                        for w in (lo[d], hi[d]): bv[nv] = c[v] + (s * H[l] - R[u, l] * (x[u] - c[u]) - R[d, l] * (w - c[d])) / R[v, l]; nv += 1
            Y = brk(bv, nv, lo[v], hi[v])
            for j_ in range(len(Y) - 1):
                wv = Y[j_ + 1] - Y[j_]; nn = few(n, L[v], wv)
                for iv in range(nn):
                    x[v] = Y[j_] + wv * GX[nn, iv]; w2 = w1 * wv * GW[nn, iv]; z0 = -1e300; z1 = 1e300        # the body's piece of the line
                    for l in range(3):
                        q0 = R[u, l] * (x[u] - c[u]) + R[v, l] * (x[v] - c[v]); r = R[d, l]
                        if abs(r) < 1e-12:
                            if abs(q0) >= H[l]: z0 = 1e300; z1 = -1e300
                        else:
                            a = (-H[l] - q0) / r; e_ = (H[l] - q0) / r
                            z0 = max(z0, min(a, e_)); z1 = min(z1, max(a, e_))
                    z0 += c[d]; z1 += c[d]
                    if z0 >= z1: P = ((lo[d], hi[d]), (0., 0.))
                    else: P = ((lo[d], min(hi[d], max(z0, lo[d]))), (max(lo[d], min(z1, hi[d])), hi[d]))
                    for a, e_ in P:
                        wd = e_ - a
                        if wd <= 1e-13 * L[d]: continue
                        nd = n
                        for id_ in range(nd): out[k, u] = x[u]; out[k, v] = x[v]; out[k, d] = a + wd * GX[nd, id_]; out[k, 3] = w2 * wd * GW[nd, id_]; k += 1
    return k


@jit
def interbox(lo, hi, c, R, H, n, n0, ref, thin, out):
    """points of the box lo..hi inside the turned box (centre c, axes = columns of R, half widths H). Lines along its thinnest direction; thin: number of the body's axes along which this piece crosses a layer (there no fewer points on narrow pieces)."""
    m = (lo + hi) / 2 - c; q = np.zeros(3)
    for l in range(3):
        for k in range(3): q[l] += R[k, l] * m[k]
    j = 0
    for l in range(3):
        if H[l] < H[j]: j = l
    d = 0
    for k in range(3):
        if abs(R[k, j]) > abs(R[d, j]) + 1e-9: d = k
    u = (d + 1) % 3; v = (d + 2) % 3; L = hi - lo; k = 0
    V = np.empty((8, 3)); Ed = np.empty((12, 2), np.int64); ne = 0
    for i in range(8):
        s = (1. if i & 1 else -1., 1. if i & 2 else -1., 1. if i & 4 else -1.)
        for a in range(3): V[i, a] = c[a] + R[a, 0] * H[0] * s[0] + R[a, 1] * H[1] * s[1] + R[a, 2] * H[2] * s[2]
        for b in (1, 2, 4):
            if not i & b: Ed[ne, 0] = i; Ed[ne, 1] = i | b; ne += 1
    b = np.empty(100); nbk = 0
    for i in range(8): b[nbk] = V[i, u]; nbk += 1
    for e in range(12):                                   # edges through the box's faces
        A = V[Ed[e, 0]]; B = V[Ed[e, 1]]
        for a in (v, d):
            for p in (lo[a], hi[a]):
                if (A[a] - p) * (B[a] - p) < 0: b[nbk] = A[u] + (B[u] - A[u]) * (p - A[a]) / (B[a] - A[a]); nbk += 1
    for l in range(3):                                    # faces through the box's edges along u
        for s in (-1., 1.):
            if abs(R[u, l]) > 1e-12:
                for p in (lo[v], hi[v]):
                    for w in (lo[d], hi[d]): b[nbk] = c[u] + (s * H[l] - R[v, l] * (p - c[v]) - R[d, l] * (w - c[d])) / R[u, l]; nbk += 1
    U = brk(b, nbk, lo[u], hi[u]); x = np.empty(3); bv = np.empty(80)
    for i in range(len(U) - 1):
        wu = U[i + 1] - U[i]; nu = n if thin > 1 else few(n0, ref, wu)
        for iu in range(nu):
            x[u] = U[i] + wu * GX[nu, iu]; w1 = wu * GW[nu, iu]; nv = 0
            for e in range(12):
                A = V[Ed[e, 0]]; B = V[Ed[e, 1]]
                if (A[u] - x[u]) * (B[u] - x[u]) < 0: bv[nv] = A[v] + (B[v] - A[v]) * (x[u] - A[u]) / (B[u] - A[u]); nv += 1
            for l in range(3):
                for s in (-1., 1.):
                    if abs(R[v, l]) > 1e-12:
                        for w in (lo[d], hi[d]): bv[nv] = c[v] + (s * H[l] - R[u, l] * (x[u] - c[u]) - R[d, l] * (w - c[d])) / R[v, l]; nv += 1
            Y = brk(bv, nv, lo[v], hi[v])
            for j_ in range(len(Y) - 1):
                wv = Y[j_ + 1] - Y[j_]; nn = n if thin > 1 else few(n0, ref, wv)
                for iv in range(nn):
                    x[v] = Y[j_] + wv * GX[nn, iv]; w2 = w1 * wv * GW[nn, iv]; z0 = -1e300; z1 = 1e300        # the body's piece of the line
                    for l in range(3):
                        q0 = R[u, l] * (x[u] - c[u]) + R[v, l] * (x[v] - c[v]); r = R[d, l]
                        if abs(r) < 1e-12:
                            if abs(q0) >= H[l]: z0 = 1e300; z1 = -1e300
                        else:
                            a = (-H[l] - q0) / r; e_ = (H[l] - q0) / r
                            z0 = max(z0, min(a, e_)); z1 = min(z1, max(a, e_))
                    z0 += c[d]; z1 += c[d]
                    if z0 >= z1: continue
                    P = ((max(lo[d], z0), min(hi[d], z1)),)
                    for a, e_ in P:
                        wd = e_ - a
                        if wd <= 1e-13 * L[d]: continue
                        nd = n
                        for id_ in range(nd): out[k, u] = x[u]; out[k, v] = x[v]; out[k, d] = a + wd * GX[nd, id_]; out[k, 3] = w2 * wd * GW[nd, id_]; k += 1
    return k


@jit
def edgedist(p, H):
    """distance of a point (body frame) from the nearest edge of the box"""
    m = 1e300
    for l in range(3):
        a = max(abs(p[l]) - H[l], 0.); s = a * a
        for k in range(3):
            if k != l: s += (abs(p[k]) - H[k]) ** 2
        m = min(m, s)
    return np.sqrt(m)


@jit
def boxrule(lo, hi, c, R, H, room, n, beta, eps, pl, npl, thinp, ext, ref, few_, out):
    """room boxes near an edge of the body are halved in each direction until not wider than beta x distance from it, or the smaller of eps and the distance to the room's wall; then cut exactly by the body and by planes fixed to it: pl[l, :npl[l]] sorted positions along the body's axis l (they include the faces), thinp[l, i] = 1 where the interval i is a thin layer; ext: how far from the body the planes matter"""
    st = np.empty((2000, 6)); st[0, :3] = lo; st[0, 3:] = hi; ns = 1; k = 0
    while ns:
        ns -= 1; a = st[ns, :3].copy(); b = st[ns, 3:].copy(); L = b - a; m = (a + b) / 2 - c; q = np.zeros(3)
        for l in range(3):
            for i in range(3): q[l] += R[i, l] * m[i]
        Lm = L.max(); ed = edgedist(q, H); dw = eps
        for l in range(3): dw = min(dw, c[l] + m[l], room[l] - c[l] - m[l])
        if Lm > max(dw, beta * ed) * (1 + 1e-9):
            sp = np.array([L[0] > .6 * Lm, L[1] > .6 * Lm, L[2] > .6 * Lm])
            for i in range(8):
                g = True
                for l in range(3): st[ns, l] = a[l]; st[ns, 3 + l] = b[l]
                for l in range(3):
                    up = (i >> l) & 1
                    if not sp[l]:
                        if up: g = False
                    elif up: st[ns, l] = (a[l] + b[l]) / 2
                    else: st[ns, 3 + l] = (a[l] + b[l]) / 2
                if g: ns += 1
            continue
        hd = np.sqrt((L * L).sum()) / 2; inn = True
        for l in range(3): inn = inn and abs(q[l]) + hd <= H[l]
        if inn: continue
        nn = few(n, ref, Lm); e = np.zeros(3); near = True
        for l in range(3):
            for i in range(3): e[l] += abs(R[i, l]) * L[i] / 2
            near = near and abs(q[l]) - e[l] < H[l] + ext
        apart = False; cross = False                      # does a plane other than the body's faces go through the box; is the box clear of the body
        for l in range(3):
            apart = apart or abs(q[l]) - e[l] >= H[l] - 1e-12
            for i in range(npl[l]): cross = cross or (abs(abs(pl[l, i]) - H[l]) > 1e-10 and abs(pl[l, i] - q[l]) < e[l] - 1e-12)
        if few_ and not cross and not apart: k += cutbox(a, b, c, R, H, nn, out[k:]); continue
        if not near or (few_ and not cross):
            for i in range(nn):
                for j in range(nn):
                    for l in range(nn): out[k, 0] = a[0] + L[0] * GX[nn, i]; out[k, 1] = a[1] + L[1] * GX[nn, j]; out[k, 2] = a[2] + L[2] * GX[nn, l]; out[k, 3] = L[0] * L[1] * L[2] * GW[nn, i] * GW[nn, j] * GW[nn, l]; k += 1
            continue
        br = np.empty((3, 60)); th = np.zeros((3, 60), np.int64); nb_ = np.zeros(3, np.int64)
        for l in range(3):
            x0 = q[l] - e[l]; x1 = q[l] + e[l]; br[l, 0] = x0 - 1e-3; z = 1
            for i in range(npl[l]):
                if few_ and apart and abs(abs(pl[l, i]) - H[l]) < 1e-10: continue
                if pl[l, i] > x0 + 1e-12 and pl[l, i] < x1 - 1e-12 and pl[l, i] > br[l, z - 1] + 1e-12: br[l, z] = pl[l, i]; z += 1
            br[l, z] = x1 + 1e-3; nb_[l] = z
            for i in range(z):
                t = (max(br[l, i], x0) + min(br[l, i + 1], x1)) / 2
                for v in range(npl[l] - 1):
                    if pl[l, v] < t and t < pl[l, v + 1]: th[l, i] = thinp[l, v]
        hh = np.empty(3); al = nb_[0] * nb_[1] * nb_[2] == 1
        for i in range(nb_[0]):
            for j in range(nb_[1]):
                for l in range(nb_[2]):
                    ix = (i, j, l); ins = True; thin = 0; cb = c.copy()
                    for w in range(3):
                        p = br[w, ix[w]]; r = br[w, ix[w] + 1]; t = (p + r) / 2; ins = ins and abs(t) < H[w]; thin += th[w, ix[w]]; hh[w] = (r - p) / 2
                        for z in range(3): cb[z] += R[z, w] * t
                    if ins: continue
                    if al:
                        for i1 in range(nn):
                            for j1 in range(nn):
                                for l1 in range(nn): out[k, 0] = a[0] + L[0] * GX[nn, i1]; out[k, 1] = a[1] + L[1] * GX[nn, j1]; out[k, 2] = a[2] + L[2] * GX[nn, l1]; out[k, 3] = L[0] * L[1] * L[2] * GW[nn, i1] * GW[nn, j1] * GW[nn, l1]; k += 1
                    else: k += interbox(a, b, cb, R, hh, nn, n, ref, thin, out[k:])
    return k


@jit
def ballrule(lo, hi, S, n, lay, out):
    """points of the box lo..hi outside the ball S[0] and inside the ball S[1] (rows: centre, radius; radius 0 = not there). Lines along the axis nearest the normal of the closer sphere."""
    m = (lo + hi) / 2; best = 1e300; j = 0; L = hi - lo
    for s in range(len(S)):
        if S[s, 3] > 0:
            r = np.sqrt(((m - S[s, :3]) ** 2).sum())
            if abs(r - S[s, 3]) < best: best = abs(r - S[s, 3]); j = s
    d = 0
    for l in range(3):
        if abs(m[l] - S[j, l]) > abs(m[d] - S[j, d]) + 1e-9: d = l
    u = (d + 1) % 3; v = (d + 2) % 3; b = np.empty(80); k = 0; nb_ = 0; x = np.empty(3)
    for s in range(len(S)):
        C = S[s]; r2 = C[3] ** 2
        if C[3] <= 0: continue
        for p in (lo[d] - C[d], hi[d] - C[d], 0.):
            for q in (lo[v] - C[v], hi[v] - C[v], 0.):
                t = r2 - p * p - q * q
                if t > 0: b[nb_] = C[u] + np.sqrt(t); b[nb_ + 1] = C[u] - np.sqrt(t); nb_ += 2
    U = brk(b, nb_, lo[u], hi[u]); bv = np.empty(40)
    for i in range(len(U) - 1):
        wu = U[i + 1] - U[i]; cu = len(U) > 2; nu = few(n, L[u], wu) + (1 if cu else 0)
        for iu in range(nu):
            t = GX[nu, iu]; g = GW[nu, iu]
            if cu: g *= 6 * t * (1 - t); t = t * t * (3 - 2 * t)          # smooths roots at the breaks
            x[u] = U[i] + wu * t; w1 = wu * g; nv = 0
            for s in range(len(S)):
                C = S[s]; r2 = C[3] ** 2 - (x[u] - C[u]) ** 2
                if C[3] <= 0: continue
                for p in (lo[d] - C[d], hi[d] - C[d], 0.):
                    t = r2 - p * p
                    if t > 0: bv[nv] = C[v] + np.sqrt(t); bv[nv + 1] = C[v] - np.sqrt(t); nv += 2
            Y = brk(bv, nv, lo[v], hi[v])
            for j_ in range(len(Y) - 1):
                wv = Y[j_ + 1] - Y[j_]; cv = len(Y) > 2; nn = few(n, L[v], wv) + (1 if cv else 0)
                for iv in range(nn):
                    t = GX[nn, iv]; g = GW[nn, iv]
                    if cv: g *= 6 * t * (1 - t); t = t * t * (3 - 2 * t)
                    x[v] = Y[j_] + wv * t; w2 = w1 * wv * g; a0 = lo[d]; a1 = hi[d]; z0 = 1e300; z1 = -1e300
                    if S[1, 3] > 0:
                        t = S[1, 3] ** 2 - (x[u] - S[1, u]) ** 2 - (x[v] - S[1, v]) ** 2
                        if t <= 0: continue
                        a0 = max(a0, S[1, d] - np.sqrt(t)); a1 = min(a1, S[1, d] + np.sqrt(t))
                        if a0 >= a1: continue
                    if S[0, 3] > 0:
                        t = S[0, 3] ** 2 - (x[u] - S[0, u]) ** 2 - (x[v] - S[0, v]) ** 2
                        if t > 0: z0 = S[0, d] - np.sqrt(t); z1 = S[0, d] + np.sqrt(t)
                    br = np.empty(40); nb2 = 0
                    for w in lay:
                        for s in range(2):
                            t = (S[s, 3] + (w if s == 0 else -w)) ** 2 - (x[u] - S[s, u]) ** 2 - (x[v] - S[s, v]) ** 2
                            if w > 0 and S[s, 3] > 0 and t > 0: br[nb2] = S[s, d] - np.sqrt(t); br[nb2 + 1] = S[s, d] + np.sqrt(t); nb2 += 2
                    if z0 < z1: br[nb2] = z0; br[nb2 + 1] = z1; nb2 += 2
                    Z = brk(br, nb2, a0, a1)
                    for iz in range(len(Z) - 1):
                        a = Z[iz]; wd = Z[iz + 1] - a; t = a + wd / 2
                        if z0 < t < z1: continue
                        nd = n
                        for id_ in range(nd): out[k, u] = x[u]; out[k, v] = x[v]; out[k, d] = a + wd * GX[nd, id_]; out[k, 3] = w2 * wd * GW[nd, id_]; k += 1
    return k


# ---------------- rows
@jit
def one_d(x, c, h, T):
    u = (x - c) / h; a = abs(u); t = min(max((.75 - a) * 2, 0.), 1.); s = -2 * np.sign(u) / h; i = 1. if .25 < a < .75 else 0.
    T[0, 0] = 3 * t * t - 2 * t ** 3; T[0, 1] = (6 * t - 6 * t * t) * s * i; T[0, 2] = (3 - 6 * t) * 4 / (h * h) * i
    for e in range(1, T.shape[0]): T[e, 0] = u * T[e - 1, 0]; T[e, 1] = u * T[e - 1, 1] + T[e - 1, 0] / h; T[e, 2] = u * T[e - 1, 2] + T[e - 1, 1] / h


@jit
def prod(f, m, H):
    """second derivatives (xx xy xz yy yz zz) and gradient of a product"""
    H[0] = 2 * (f[0] * m[4] + f[4] * m[0] + f[1] * m[1]); H[1] = f[0] * m[5] + f[5] * m[0] + f[1] * m[2] + f[2] * m[1]; H[2] = f[0] * m[6] + f[6] * m[0] + f[1] * m[3] + f[3] * m[1]
    H[3] = 2 * (f[0] * m[7] + f[7] * m[0] + f[2] * m[2]); H[4] = f[0] * m[8] + f[8] * m[0] + f[2] * m[3] + f[3] * m[2]; H[5] = 2 * (f[0] * m[9] + f[9] * m[0] + f[3] * m[3])
    H[6] = f[0] * m[1] + f[1] * m[0]; H[7] = f[0] * m[2] + f[2] * m[0]; H[8] = f[0] * m[3] + f[3] * m[0]


@jit
def add(D, c, k, H, w, y):
    """five strain rows of curl(phi e_k) (2 e : e = sum of squares) and three velocity rows times y"""
    xx, xy, xz, yy, yz, zz = H[0], H[1], H[2], H[3], H[4], H[5]; q = 1.7320508075688772 * w
    if k == 0: D[0, c] -= w * yz; D[1, c] += q * yz; D[2, c] += w * xz; D[3, c] -= w * xy; D[4, c] += w * (zz - yy); D[6, c] += y * H[8]; D[7, c] -= y * H[7]
    elif k == 1: D[0, c] -= w * xz; D[1, c] -= q * xz; D[2, c] -= w * yz; D[3, c] += w * (xx - zz); D[4, c] += w * xy; D[5, c] -= y * H[8]; D[7, c] += y * H[6]
    else: D[0, c] += 2 * w * xy; D[2, c] += w * (yy - xx); D[3, c] += w * yz; D[4, c] -= w * xz; D[5, c] += y * H[7]; D[6, c] -= y * H[6]


@jit
def rows(X, r, vel, L, F, V, cen, h, sf, se, ve, D, D0):
    """D (8 n, functions of the cells cen), D0 (8 n, motions of the body)"""
    n = len(r); T = np.zeros((3, 4, 3)); M = np.empty((20, 10)); H = np.empty(9); f = np.empty(10); ONE = np.zeros(10); ONE[0] = 1.; ns = len(sf); m = 3 * ns + len(ve)
    for p in range(n):
        S = D0[8 * p:8 * p + 8]; Q = D[8 * p:8 * p + 8]; y = r[p] * vel
        for k in range(3):
            for j in range(L.shape[2]): f[:] = L[:, k, j, p]; prod(f, ONE, H); add(S, j, k, H, r[p], y)
        for a in range(len(cen)):
            for d in range(3): one_d(X[p, d], cen[a, d], h, T[d])
            for e in range(20):
                for q in range(10): M[e, q] = T[0, ve[e, 0], E2[q, 0]] * T[1, ve[e, 1], E2[q, 1]] * T[2, ve[e, 2], E2[q, 2]]
            for i in range(ns):
                for q in range(10): f[q] = F[q, sf[i], p]
                prod(f, M[se[i]], H)
                for k in range(3): add(Q, a * m + k * ns + i, k, H, r[p], y)
            for k in range(3):
                for q in range(10): f[q] = V[q, k, p]
                for i in range(len(ve)): prod(f, M[i], H); add(Q, a * m + 3 * ns + i, k, H, r[p], y)


@jit
def values(X, L, F, V, cen, h, sf, se, ve, C, U, G):
    """G[p] = curl and strain rows of the solved potential: C (cells, functions), U (motions); G (n, 8): velocity 3, strain rows 5"""
    T = np.zeros((3, 4, 3)); M = np.empty((20, 10)); H = np.empty(9); f = np.empty(10); g = np.empty(10); ONE = np.zeros(10); ONE[0] = 1.; ns = len(sf); Q = np.zeros((8, 1)); nf = F.shape[1]; A = np.empty((nf, 10))
    for p in range(len(X)):
        Q[:] = 0
        for k in range(3):
            f[:] = 0
            for j in range(L.shape[2]):
                for q in range(10): f[q] += L[q, k, j, p] * U[j]
            prod(f, ONE, H); add(Q, 0, k, H, 1., 1.)
        for a in range(len(cen)):
            for d in range(3): one_d(X[p, d], cen[a, d], h, T[d])
            for e in range(20):
                for q in range(10): M[e, q] = T[0, ve[e, 0], E2[q, 0]] * T[1, ve[e, 1], E2[q, 1]] * T[2, ve[e, 2], E2[q, 2]]
            for k in range(3):
                A[:] = 0
                for i in range(ns):
                    c = C[a, k * ns + i]
                    for q in range(10): A[sf[i], q] += c * M[se[i], q]
                for j in range(nf):
                    for q in range(10): f[q] = F[q, j, p]
                    prod(f, A[j], H); add(Q, 0, k, H, 1., 1.)
            g[:] = 0
            for i in range(len(ve)):
                c = C[a, 3 * ns + i]
                for q in range(10): g[q] += c * M[i, q]
            for k in range(3):
                for q in range(10): f[q] = V[q, k, p]
                prod(f, g, H); add(Q, 0, k, H, 1., 1.)
        for q in range(3): G[p, q] = Q[5 + q, 0]
        for q in range(5): G[p, 3 + q] = Q[q, 0]


# ---------------- plain quadratic splines: three functions a lattice point; breaks at org + h (k + 1/4)
@jit
def sp1(x, x0, h, T):
    u = (x - x0) / h; T[0, 0] = (1 - u) ** 2 / 2; T[0, 1] = -(1 - u) / h; T[0, 2] = .5 / h ** 2; T[1, 0] = .5 + u - u * u; T[1, 1] = (1 - 2 * u) / h; T[1, 2] = -1 / h ** 2; T[2, 0] = u * u / 2; T[2, 1] = u / h; T[2, 2] = .5 / h ** 2


@jit
def rowsp(X, r, vel, Z, x0, h, D):
    """rows of factor Z (10, n) x the 27 splines of the interval that starts at x0; columns: spline x 3 + direction"""
    T = np.zeros((3, 3, 3)); M = np.empty(10); H = np.empty(9); f = np.empty(10)
    for p in range(len(r)):
        Q = D[8 * p:8 * p + 8]; y = r[p] * vel
        for d in range(3): sp1(X[p, d], x0[d], h, T[d])
        for q in range(10): f[q] = Z[q, p]
        for a in range(27):
            i, j, l = a // 9, a // 3 % 3, a % 3
            for q in range(10): M[q] = T[0, i, E2[q, 0]] * T[1, j, E2[q, 1]] * T[2, l, E2[q, 2]]
            prod(f, M, H)
            for k in range(3): add(Q, 3 * a + k, k, H, r[p], y)


@jit
def valsp(X, Z, x0, h, C, G):
    """adds velocity (3) and strain rows (5) of the spline part; C (27, 3)"""
    T = np.zeros((3, 3, 3)); A = np.empty((3, 10)); H = np.empty(9); f = np.empty(10); Q = np.zeros((8, 1))
    for p in range(len(X)):
        Q[:] = 0; A[:] = 0
        for d in range(3): sp1(X[p, d], x0[d], h, T[d])
        for a in range(27):
            i, j, l = a // 9, a // 3 % 3, a % 3
            for q in range(10):
                m = T[0, i, E2[q, 0]] * T[1, j, E2[q, 1]] * T[2, l, E2[q, 2]]
                for k in range(3): A[k, q] += C[a, k] * m
        for q in range(10): f[q] = Z[q, p]
        for k in range(3): prod(f, A[k], H); add(Q, 0, k, H, 1., 1.)
        for q in range(3): G[p, q] += Q[5 + q, 0]
        for q in range(5): G[p, 3 + q] += Q[q, 0]
