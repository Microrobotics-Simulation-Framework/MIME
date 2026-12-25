"""cut3.py: a graded cubic lattice cuts the prisms of solid.py exactly. Pieces of cells, their joins, wet common faces, wall pieces; the weight's sum over flat facets."""
import numpy as np
from numba import njit
M_ = 24

@njit(cache=False)
def clip(p, n, a, b, c, o):
    """convex polygon p (n corners) where a + b x + c y >= 0, into o"""
    m = 0
    for i in range(n):
        j = (i + 1) % n; u = a + b * p[i, 0] + c * p[i, 1]; v = a + b * p[j, 0] + c * p[j, 1]
        if u >= 0:
            o[m, 0] = p[i, 0]; o[m, 1] = p[i, 1]; m += 1
        if (u > 0 and v < 0) or (u < 0 and v > 0):
            t = u / (u - v); o[m, 0] = p[i, 0] + t * (p[j, 0] - p[i, 0]); o[m, 1] = p[i, 1] + t * (p[j, 1] - p[i, 1]); m += 1
    return m if m >= 3 else 0

@njit(cache=False)
def area(p, n):
    s = 0.
    for i in range(1, n - 1): s += (p[i, 0] - p[0, 0]) * (p[i + 1, 1] - p[0, 1]) - (p[i, 1] - p[0, 1]) * (p[i + 1, 0] - p[0, 0])
    return s / 2

@njit(cache=False)
def tri_sq(tv, t, x0, y0, h, a, b):
    """triangle t within the square, into a; returns corners"""
    a[0, 0] = x0; a[0, 1] = y0; a[1, 0] = x0 + h; a[1, 1] = y0; a[2, 0] = x0 + h; a[2, 1] = y0 + h; a[3, 0] = x0; a[3, 1] = y0 + h; n = 4
    for e in range(3):
        f = (e + 1) % 3; dx = tv[t, f, 0] - tv[t, e, 0]; dy = tv[t, f, 1] - tv[t, e, 1]; n = clip(a, n, dy * tv[t, e, 0] - dx * tv[t, e, 1], -dy, dx, b)
        if n == 0: return 0
        a[:n] = b[:n]
    return n

@njit(cache=False)
def solids(tv, box, nk, lo, up, X, h, cap=4000):
    """pieces of a cube: polygon, lower and upper plane, triangle, layer. Over each piece lower <= z <= upper within the cube"""
    P = np.empty((cap, M_, 2)); N = np.empty(cap, np.int64); A = np.empty((cap, 3)); B = np.empty((cap, 3)); T = np.empty((cap, 2), np.int64); V = np.empty(cap); m = 0; a = np.empty((M_, 2)); b = np.empty((M_, 2)); c = np.empty((M_, 2)); d = np.empty((M_, 2)); z0 = X[2]; z1 = z0 + h; tiny = 1e-18 * h * h
    for t in range(len(tv)):
        if nk[t] == 0 or box[t, 0] >= X[0] + h or box[t, 2] <= X[0] or box[t, 1] >= X[1] + h or box[t, 3] <= X[1]: continue
        n = tri_sq(tv, t, X[0], X[1], h, a, b)
        if n == 0: continue
        for k in range(nk[t]):
            l = lo[t, k]; u = up[t, k]; q = clip(a, n, z1 - l[0], -l[1], -l[2], b)
            if q: q = clip(b, q, u[0] - z0, u[1], u[2], c)
            if q == 0: continue
            for i in range(2):                                                  # lower plane under the cube's floor or not
                r = clip(c, q, z0 - l[0], -l[1], -l[2], d) if i == 0 else clip(c, q, l[0] - z0, l[1], l[2], d)
                if r == 0: continue
                for j in range(2):
                    g = clip(d, r, u[0] - z1, u[1], u[2], b) if j == 0 else clip(d, r, z1 - u[0], -u[1], -u[2], b)
                    if g == 0 or area(b, g) <= tiny: continue
                    P[m, :g] = b[:g]; N[m] = g; A[m] = l; B[m] = u; T[m, 0] = t; T[m, 1] = k
                    if i == 0: A[m, 0] = z0; A[m, 1] = 0; A[m, 2] = 0
                    if j == 0: B[m, 0] = z1; B[m, 1] = 0; B[m, 2] = 0
                    v = 0.
                    for w in range(1, g - 1):
                        J = ((b[w, 0] - b[0, 0]) * (b[w + 1, 1] - b[0, 1]) - (b[w, 1] - b[0, 1]) * (b[w + 1, 0] - b[0, 0])) / 2; s = 0.
                        for y in (0, w, w + 1): s += B[m, 0] - A[m, 0] + (B[m, 1] - A[m, 1]) * b[y, 0] + (B[m, 2] - A[m, 2]) * b[y, 1]
                        v += J * s / 3
                    V[m] = v
                    if v > 1e-18 * h**3: m += 1
    return P[:m], N[:m], A[:m], B[:m], T[:m], V[:m]

@njit(cache=False)
def seg_sq(xa, ya, xb, yb, X, h):
    l = 0.; r = 1.
    for d in range(2):
        a = xa if d == 0 else ya; e = (xb if d == 0 else yb) - a; c = X[d]
        if e == 0:
            if not (c < a < c + h): return 1., 0.
            continue
        s = (c - a) / e; t = (c + h - a) / e; l = max(l, min(s, t)); r = min(r, max(s, t))
    return l, r

@njit(cache=False)
def joins(E, Et, nk, lo, up, X, h):
    """layers of neighbouring triangles joined through a wet part of their common upright side inside the cube"""
    out = [(0, 0, 0, 0)]; L = np.zeros((3, 2)); U = np.zeros((3, 2))
    for e in range(len(E)):
        xa, ya, xb, yb = E[e]
        if min(xa, xb) >= X[0] + h or max(xa, xb) <= X[0] or min(ya, yb) >= X[1] + h or max(ya, yb) <= X[1]: continue
        l0, r0 = seg_sq(xa, ya, xb, yb, X, h)
        if r0 - l0 <= 0: continue
        t = Et[e, 0]; q = Et[e, 1]; dx = xb - xa; dy = yb - ya
        for k in range(nk[t]):
            for m in range(nk[q]):
                L[0, 0] = X[2]; U[0, 0] = X[2] + h; a = lo[t, k]; L[1, 0] = a[0] + a[1] * xa + a[2] * ya; L[1, 1] = a[1] * dx + a[2] * dy; a = lo[q, m]; L[2, 0] = a[0] + a[1] * xa + a[2] * ya; L[2, 1] = a[1] * dx + a[2] * dy
                a = up[t, k]; U[1, 0] = a[0] + a[1] * xa + a[2] * ya; U[1, 1] = a[1] * dx + a[2] * dy; a = up[q, m]; U[2, 0] = a[0] + a[1] * xa + a[2] * ya; U[2, 1] = a[1] * dx + a[2] * dy
                l = l0; r = r0
                for i in range(3):
                    for j in range(3):
                        u = U[j, 0] - L[i, 0] - 1e-13; b = U[j, 1] - L[i, 1]
                        if b == 0:
                            if u <= 0: r = -1.
                        elif b > 0: l = max(l, -u / b)
                        else: r = min(r, -u / b)
                if r > l: out.append((t, k, q, m))
    return out[1:]

@njit(cache=False)
def side(tv, box, nk, lo, up, d, c, u0, z0, h, cap=2000):
    """wet pieces of the upright square: coordinate d = c, the other plane coordinate from u0, z from z0. Polygons in (other, z)"""
    P = np.empty((cap, M_, 2)); N = np.empty(cap, np.int64); T = np.empty((cap, 2), np.int64); m = 0; a = np.empty((M_, 2)); b = np.empty((M_, 2)); o = 1 - d
    for t in range(len(tv)):
        if nk[t] == 0 or box[t, d] >= c or box[t, 2 + d] <= c or box[t, o] >= u0 + h or box[t, 2 + o] <= u0: continue
        w0 = 1e300; w1 = -1e300
        for e in range(3):
            f = (e + 1) % 3; x = tv[t, e, d] - c; y = tv[t, f, d] - c
            if (x > 0) != (y > 0):
                s = tv[t, e, o] + x / (x - y) * (tv[t, f, o] - tv[t, e, o]); w0 = min(w0, s); w1 = max(w1, s)
        w0 = max(w0, u0); w1 = min(w1, u0 + h)
        if w1 <= w0: continue
        for k in range(nk[t]):
            a[0, 0] = w0; a[0, 1] = z0; a[1, 0] = w1; a[1, 1] = z0; a[2, 0] = w1; a[2, 1] = z0 + h; a[3, 0] = w0; a[3, 1] = z0 + h; l = lo[t, k]; u = up[t, k]
            n = clip(a, 4, -l[0] - l[1 + d] * c, -l[1 + o], 1., b)
            if n: n = clip(b, n, u[0] + u[1 + d] * c, u[1 + o], -1., a)
            if n and area(a, n) > 1e-18 * h * h:
                P[m, :n] = a[:n]; N[m] = n; T[m, 0] = t; T[m, 1] = k; m += 1
    return P[:m], N[:m], T[:m]

@njit(cache=False)
def level(tv, box, nk, lo, up, c, x0, y0, h, cap=2000):
    """wet pieces of the flat square z = c. Polygons in (x, y)"""
    P = np.empty((cap, M_, 2)); N = np.empty(cap, np.int64); T = np.empty((cap, 2), np.int64); m = 0; a = np.empty((M_, 2)); b = np.empty((M_, 2)); d = np.empty((M_, 2))
    for t in range(len(tv)):
        if nk[t] == 0 or box[t, 0] >= x0 + h or box[t, 2] <= x0 or box[t, 1] >= y0 + h or box[t, 3] <= y0: continue
        n = tri_sq(tv, t, x0, y0, h, a, b)
        if n == 0: continue
        for k in range(nk[t]):
            l = lo[t, k]; u = up[t, k]; q = clip(a, n, c - l[0], -l[1], -l[2], b)
            if q: q = clip(b, q, u[0] - c, u[1], u[2], d)
            if q and area(d, q) > 1e-18 * h * h:
                P[m, :q] = d[:q]; N[m] = q; T[m, 0] = t; T[m, 1] = k; m += 1
    return P[:m], N[:m], T[:m]

@njit(cache=False)
def walls(tv, box, nk, lo, up, tl, tu, W, X, h, cap=4000):
    """wall pieces in a cube: flat polygons (corners x y z, counterclockwise seen from outside the fluid), triangle, layer, tag"""
    P = np.empty((cap, M_, 3)); N = np.empty(cap, np.int64); T = np.empty((cap, 3), np.int64); m = 0; a = np.empty((M_, 2)); b = np.empty((M_, 2)); d = np.empty((M_, 2)); z0 = X[2]; z1 = z0 + h
    for t in range(len(tv)):
        if nk[t] == 0 or box[t, 0] >= X[0] + h or box[t, 2] <= X[0] or box[t, 1] >= X[1] + h or box[t, 3] <= X[1]: continue
        n = tri_sq(tv, t, X[0], X[1], h, a, b)
        if n == 0: continue
        for k in range(nk[t]):
            for sd in range(2):
                l = lo[t, k] if sd == 0 else up[t, k]; q = clip(a, n, l[0] - z0, l[1], l[2], b)
                if q: q = clip(b, q, z1 - l[0], -l[1], -l[2], d)
                if q == 0: continue
                for i in range(q):
                    j = q - 1 - i if sd == 0 else i; P[m, i, 0] = d[j, 0]; P[m, i, 1] = d[j, 1]; P[m, i, 2] = l[0] + l[1] * d[j, 0] + l[2] * d[j, 1]
                N[m] = q; T[m, 0] = t; T[m, 1] = k; T[m, 2] = tl[t, k] if sd == 0 else tu[t, k]; m += 1
    for i in range(len(W)):
        w = W[i]
        if min(w[0], w[2]) >= X[0] + h or max(w[0], w[2]) <= X[0] or min(w[1], w[3]) >= X[1] + h or max(w[1], w[3]) <= X[1]: continue
        l, r = seg_sq(w[0], w[1], w[2], w[3], X, h)
        if r <= l: continue
        a[0, 0] = l; a[0, 1] = z0; a[1, 0] = r; a[1, 1] = z0; a[2, 0] = r; a[2, 1] = z1; a[3, 0] = l; a[3, 1] = z1; n = clip(a, 4, -w[4], w[4] - w[5], 1., b)
        if n: n = clip(b, n, w[6], w[7] - w[6], -1., d)
        if n == 0: continue
        for j in range(n): P[m, j, 0] = w[0] + d[j, 0] * (w[2] - w[0]); P[m, j, 1] = w[1] + d[j, 0] * (w[3] - w[1]); P[m, j, 2] = d[j, 1]
        N[m] = n; T[m, 0] = int(w[8]); T[m, 1] = int(w[9]); T[m, 2] = int(w[10]); m += 1
    return P[:m], N[:m], T[:m]

@njit(cache=False)
def pts_solid(P, N, A, B, g, w):
    n = len(g); c = 0
    for i in range(len(P)): c += N[i] - 2
    X = np.empty((c * n**3, 3)); W = np.empty(c * n**3); m = 0
    for i in range(len(P)):
        p = P[i]
        for q in range(1, N[i] - 1):
            ux = p[q, 0] - p[0, 0]; uy = p[q, 1] - p[0, 1]; vx = p[q + 1, 0] - p[0, 0]; vy = p[q + 1, 1] - p[0, 1]; J = ux * vy - uy * vx
            for a in range(n):
                for b in range(n):
                    x = p[0, 0] + g[a] * ((1 - g[b]) * ux + g[b] * vx); y = p[0, 1] + g[a] * ((1 - g[b]) * uy + g[b] * vy); lo = A[i, 0] + A[i, 1] * x + A[i, 2] * y; H = B[i, 0] + B[i, 1] * x + B[i, 2] * y - lo
                    for k in range(n):
                        X[m, 0] = x; X[m, 1] = y; X[m, 2] = lo + H * g[k]; W[m] = w[a] * g[a] * w[b] * J * H * w[k]; m += 1
    return X, W

@njit(cache=False)
def pts_flat(P, N, g, w):
    """points on flat polygons (2 or 3 coordinates) and their area vectors (2 coordinates: the third entry is the area)"""
    n = len(g); D = P.shape[2]; c = 0
    for i in range(len(P)): c += N[i] - 2
    X = np.empty((c * n * n, D)); W = np.zeros((c * n * n, 3)); m = 0; u = np.zeros(3); v = np.zeros(3)
    for i in range(len(P)):
        p = P[i]
        for q in range(1, N[i] - 1):
            for d in range(D): u[d] = p[q, d] - p[0, d]; v[d] = p[q + 1, d] - p[0, d]
            j0 = u[1] * v[2] - u[2] * v[1]; j1 = u[2] * v[0] - u[0] * v[2]; j2 = u[0] * v[1] - u[1] * v[0]
            for a in range(n):
                for b in range(n):
                    for d in range(D): X[m, d] = p[0, d] + g[a] * ((1 - g[b]) * u[d] + g[b] * v[d])
                    f = w[a] * g[a] * w[b]; W[m, 0] = f * j0; W[m, 1] = f * j1; W[m, 2] = f * j2; m += 1
    return X, W

def _atan():
    """atan(v) / v as a polynomial of v^2, |v| <= tan(pi/8)"""
    from numpy.polynomial import chebyshev as C, polynomial as Q
    b = np.tan(np.pi / 8)**2 * 1.0001; t = np.cos(np.pi * (np.arange(40) + .5) / 40); y = (t + 1) * b / 2; v = np.sqrt(y); c = C.cheb2poly(C.chebfit(t, np.arctan(v) / v, 12)); r = np.zeros(1); lin = np.array([-1., 2 / b])
    for q in c[::-1]: r = Q.polyadd(Q.polymul(r, lin), [q])
    return r[:13]
AT = tuple(float(x) for x in _atan())

@njit(cache=False, fastmath=True, error_model='numpy')
def one(x, y, z, n0, n1, n2, nn, m0, m1, m2, mm, t0, t1, t2, tt, LL):
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12 = AT; T8 = 0.41421356237309503; hp = np.pi / 8; S = 0.; G0 = 0.; G1 = 0.; G2 = 0.
    for j in range(n0.shape[0]):
        d = nn[j] - n0[j] * x - n1[j] * y - n2[j] * z; p = mm[j] - m0[j] * x - m1[j] * y - m2[j] * z; s1 = tt[j] - t0[j] * x - t1[j] * y - t2[j] * z; L = LL[j]; s2 = s1 + L
        d = d if abs(d) > 1e-150 else 1e-150; q2 = p * p + d * d; q = np.sqrt(q2); r1 = q2 + s1 * s1; r2 = q2 + s2 * s2; c = q2 + s1 * s2; rr = np.sqrt(r1 * r2); k = rr + abs(c); u = q * L; v = (u - k * T8) / (k + u * T8); w = v * v
        f = 2 * (hp + v * (a0 + w * (a1 + w * (a2 + w * (a3 + w * (a4 + w * (a5 + w * (a6 + w * (a7 + w * (a8 + w * (a9 + w * (a10 + w * (a11 + w * a12))))))))))))); f = f if c >= 0 else np.pi - f
        iq = 1 / q; iq2 = iq * iq; o1 = 1 / r1; o2 = 1 / r2; fq = s1 * o1 - s2 * o2; g = p * iq * f; h = .5 / d; e = iq2 * (f * d * iq); gp = d * e + p * p * iq2 * fq; gs = p * (o2 - o1); k = p * (d * iq2 * fq - e) - 2 * h * g
        S += g * h; G0 -= h * (n0[j] * k + m0[j] * gp + t0[j] * gs); G1 -= h * (n1[j] * k + m1[j] * gp + t1[j] * gs); G2 -= h * (n2[j] * k + m2[j] * gp + t2[j] * gs)
    return S, G0, G1, G2

@njit(cache=False)
def flatdist(x, y, z, E, b, e):
    """a point (its foot in the facet's plane) against the facet's edges b..e: 0 inside, else the distance in the plane"""
    ins = True; m = 1e300
    for j in range(b, e):
        p = E[7, j] - E[4, j] * x - E[5, j] * y - E[6, j] * z; s1 = E[11, j] - E[8, j] * x - E[9, j] * y - E[10, j] * z; s2 = s1 + E[12, j]; c = s1 if s1 > 0 else (s2 if s2 < 0 else 0.); ins = ins and p >= 0; m = min(m, p * p + c * c)
    return 0. if ins else np.sqrt(m)

@njit(cache=False, error_model='numpy')
def phi(X, E, n0, fp, P, D):
    """P[i, t]: (1 / pi) times the surface integral of (y - x).n / |y - x|^4 over the facets of tag t (0: the first n0 edges, held; 1: the body), D its gradient. A facet at height d: 1 / (2 d) times the sum over its edges of p / q (atan(s2 / q) - atan(s1 / q)), q^2 = p^2 + d^2.
    fp: first edge of each facet. Beside a facet's own plane that sum is a difference of equal numbers; within 1e-4 of the distance to the facet it is d I(e), with the even function I(d) read at e = 1e-4 of that distance (relative error 1e-8)"""
    ip = 1 / np.pi; fixed = 0; mark = np.empty(len(fp), np.int64)
    for i in range(len(X)):
        x = X[i, 0]; y = X[i, 1]; z = X[i, 2]; m = 0; A = np.zeros((2, 4))
        for k in range(len(fp) - 1):
            b = fp[k]; d = E[3, b] - E[0, b] * x - E[1, b] * y - E[2, b] * z
            if abs(d) < 1e-3 and abs(d) < 1e-4 * flatdist(x, y, z, E, b, fp[k + 1]): mark[m] = k; m += 1
        fixed += m
        for t in range(2):
            b = 0 if t == 0 else n0; end = n0 if t == 0 else E.shape[1]
            for j in range(m + 1):                                             # the stretches of edges between the marked facets
                e = end if j == m else min(end, fp[mark[j]])
                if e > b:
                    F = E[:, b:e]; r = one(x, y, z, F[0], F[1], F[2], F[3], F[4], F[5], F[6], F[7], F[8], F[9], F[10], F[11], F[12])
                    for q in range(4): A[t, q] += r[q]
                if j < m: b = max(b, fp[mark[j] + 1])
        for j in range(m):
            k = mark[j]; b = fp[k]; F = E[:, b:fp[k + 1]]; t = 0 if b < n0 else 1; d = E[3, b] - E[0, b] * x - E[1, b] * y - E[2, b] * z; h = 1e-4 * flatdist(x, y, z, E, b, fp[k + 1]); f = d - h            # the same point moved along the normal to height h
            S, A0, A1, A2 = one(x + f * F[0, 0], y + f * F[1, 0], z + f * F[2, 0], F[0], F[1], F[2], F[3], F[4], F[5], F[6], F[7], F[8], F[9], F[10], F[11], F[12]); I = S / h; an = A0 * F[0, 0] + A1 * F[1, 0] + A2 * F[2, 0]; q = d / h
            A[t, 0] += d * I; A[t, 1] += q * (A0 - an * F[0, 0]) - I * F[0, 0]; A[t, 2] += q * (A1 - an * F[1, 0]) - I * F[1, 0]; A[t, 3] += q * (A2 - an * F[2, 0]) - I * F[2, 0]
        for t in range(2): P[i, t] = A[t, 0] * ip; D[i, t, 0] = A[t, 1] * ip; D[i, t, 1] = A[t, 2] * ip; D[i, t, 2] = A[t, 3] * ip
    return fixed
