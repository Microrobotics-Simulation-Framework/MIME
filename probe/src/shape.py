"""shape.py: a capsule (ends C[0], C[2], radius R[0]) in a ball (C[1], R[1]): where lattice lines and planes meet surfaces. C with two rows means a ball in a ball (the unchanged rules).
Every integration line is cut at its crossings with every surface; the outer rules break at each surface's own events only (edges, silhouettes, end seams), never where two surfaces meet. No tolerance."""
import numpy as np
from numba import njit

@njit(cache=False)
def hit(p0, p1, r, y, k):
    """the line y + t e_k against a capsule: (lo, hi) as coordinates along k, lo > hi if none. y[k] is not used"""
    lo, hi = 1e300, -1e300; L2 = 0.
    for i in range(3): L2 += (p1[i] - p0[i])**2
    for e in range(2 if L2 > 0 else 1):
        p = p0 if e == 0 else p1; q = r * r
        for i in range(3):
            if i != k: q -= (y[i] - p[i])**2
        if q > 0: s = np.sqrt(q); lo = min(lo, p[k] - s); hi = max(hi, p[k] + s)
    if L2 > 0:
        dk = p1[k] - p0[k]; A = 0.; md = 0.; mm = 0.
        for i in range(3):
            if i != k: m = y[i] - p0[i]; d = p1[i] - p0[i]; A += d * d; md += m * d; mm += m * m
        A /= L2                                                  # |m + t e|^2 - ((m + t e).d)^2 / L2 = r^2, t from p0[k]
        if A > 0:
            B = -md * dk / L2; c = mm - md * md / L2 - r * r; q = B * B - A * c
            if q > 0:
                s = np.sqrt(q)
                for g in (-1., 1.):
                    t = (-B + g * s) / A; u = md + t * dk
                    if 0 <= u <= L2: lo = min(lo, p0[k] + t); hi = max(hi, p0[k] + t)
    return lo, hi

@njit(cache=False)
def seam(p, u, r, c, x, S):
    """points of the end circle (centre p, axis u unit, radius r) with coordinate c equal to x; into S, returns how many"""
    s2 = 1 - u[c]**2
    if s2 <= 0: return 0
    s = np.sqrt(s2); al = (x - p[c]) / s; q = r * r - al * al
    if q <= 0: return 0
    w = np.empty(3)
    for i in range(3): w[i] = -u[c] * u[i] / s
    w[c] += 1 / s; z = np.cross(u, w); q = np.sqrt(q)
    for j in range(2):
        for i in range(3): S[j, i] = p[i] + al * w[i] + (q if j else -q) * z[i]
    return 2

@njit(cache=False)
def inn(x, i, j, x0, h): return x0[i] <= x[i] <= x0[i] + h and x0[j] <= x[j] <= x0[j] + h

@njit(cache=False)
def put(B, n, v, lo, hi):
    if lo < v < hi: B[n] = v; return n + 1
    return n

@njit(cache=False)
def boxq(x0, h, A0, A1, RR, k, gx, gw, P, W, I):
    """all points of a box, lines along k, cut by every capsule s (A0[s], A1[s], RR[s]); I: bit s set where the point is inside s"""
    a, b = (k + 1) % 3, (k + 2) % 3; ns = len(RR); B = np.empty(4 + 60 * ns); A = np.empty(4 + 20 * ns); Z = np.empty(2 + 2 * ns); S = np.empty((2, 3)); y = np.empty(3); m = 0
    b0, b1, a0, a1, k0, k1 = x0[b], x0[b] + h, x0[a], x0[a] + h, x0[k], x0[k] + h; ng = gx.size; U = np.zeros((ns, 3)); HL = np.empty((ns, 2)); rod = np.zeros(ns, np.bool_); q0, q1 = np.empty(3), np.empty(3)
    B[0] = b0; B[1] = b1; nb = 2
    for s in range(ns):
        d = A1[s] - A0[s]; l = np.sqrt((d**2).sum()); rod[s] = l > 0
        if rod[s]: U[s] = d / l
        r = RR[s]
        for f in range(2):
            y[k] = k1 if f else k0
            for g in range(2): y[a] = a1 if g else a0; lo, hi = hit(A0[s], A1[s], r, y, b); nb = put(B, nb, lo, b0, b1); nb = put(B, nb, hi, b0, b1)
            for c in (a, k):                                    # shadow along c, line along b: extremes of the section with the plane (c = a), silhouette over an edge (c = k)
                q0[:] = A0[s]; q1[:] = A1[s]; q0[c] = 0; q1[c] = 0; y[c] = 0; o = k if c == a else a; y[o] = (k1 if f else k0) if o == k else (a1 if f else a0)
                lo, hi = hit(q0, q1, r, y, b); nb = put(B, nb, lo, b0, b1); nb = put(B, nb, hi, b0, b1); y[k] = k1 if f else k0
        for e in range(2 if rod[s] else 1):
            p = A0[s] if e == 0 else A1[s]
            for g in (-1., 1.):
                y[:] = p; y[b] += g * r
                if inn(y, a, k, x0, h): nb = put(B, nb, y[b], b0, b1)
            if rod[s]:
                u = U[s]; q = 1 - u[b]**2
                if q > 0:
                    q = np.sqrt(q)
                    for g in (-1., 1.):
                        for i in range(3): y[i] = p[i] - g * r * u[b] * u[i] / q
                        y[b] += g * r / q
                        if inn(y, a, k, x0, h): nb = put(B, nb, y[b], b0, b1)
                for c in (a, k):
                    for f in range(2):
                        n = seam(p, u, r, c, x0[c] + h * f, S); o = k if c == a else a
                        for j in range(n):
                            if x0[o] <= S[j, o] <= x0[o] + h: nb = put(B, nb, S[j, b], b0, b1)
                q = np.sqrt(u[a]**2 + u[b]**2)                    # u x e_k: b-part is -+ u[a]
                if q > 0:
                    for g in (-1., 1.): nb = put(B, nb, p[b] + g * r * u[a] / q, b0, b1)
    Bs = np.sort(B[:nb])
    for ib in range(nb - 1):
        lb = Bs[ib + 1] - Bs[ib]
        if lb <= 0: continue
        for qb in range(ng):
            bb = Bs[ib] + lb * gx[qb]; wb = lb * gw[qb]; A[0] = a0; A[1] = a1; na = 2
            for s in range(ns):
                r = RR[s]; y[b] = bb
                for f in range(2): y[k] = k1 if f else k0; lo, hi = hit(A0[s], A1[s], r, y, a); na = put(A, na, lo, a0, a1); na = put(A, na, hi, a0, a1)
                q0[:] = A0[s]; q1[:] = A1[s]; q0[k] = 0; q1[k] = 0; y[k] = 0; lo, hi = hit(q0, q1, r, y, a); na = put(A, na, lo, a0, a1); na = put(A, na, hi, a0, a1)
                if rod[s]:
                    for e in range(2):
                        n = seam(A0[s] if e == 0 else A1[s], U[s], r, b, bb, S)
                        for j in range(n):
                            if k0 <= S[j, k] <= k1: na = put(A, na, S[j, a], a0, a1)
            As = np.sort(A[:na])
            for ia in range(na - 1):
                la = As[ia + 1] - As[ia]
                if la <= 0: continue
                for qa in range(ng):
                    aa = As[ia] + la * gx[qa]; wa = la * gw[qa]; y[a] = aa; y[b] = bb; Z[0] = k0; Z[1] = k1; nz = 2
                    for s in range(ns): lo, hi = hit(A0[s], A1[s], RR[s], y, k); HL[s, 0] = lo; HL[s, 1] = hi; nz = put(Z, nz, lo, k0, k1); nz = put(Z, nz, hi, k0, k1)
                    Zs = np.sort(Z[:nz])
                    for iz in range(nz - 1):
                        lz = Zs[iz + 1] - Zs[iz]
                        if lz <= 0: continue
                        t = 0
                        for s in range(ns):
                            if HL[s, 0] <= Zs[iz] and Zs[iz + 1] <= HL[s, 1]: t |= 1 << s
                        if m + ng > W.size: return -1
                        for qz in range(ng): P[m, k] = Zs[iz] + lz * gx[qz]; P[m, a] = aa; P[m, b] = bb; W[m] = wb * wa * lz * gw[qz]; I[m] = t; m += 1
    return m

@njit(cache=False)
def segdist(x, p0, p1):
    L2 = 0.; u = 0.
    for i in range(3): L2 += (p1[i] - p0[i])**2; u += (x[i] - p0[i]) * (p1[i] - p0[i])
    t = min(max(u / L2, 0.), 1.) if L2 > 0 else 0.; s = 0.
    for i in range(3): s += (x[i] - p0[i] - t * (p1[i] - p0[i]))**2
    return np.sqrt(s)

@njit(cache=False)
def lineaxis(x0, h, A0, A1, RR):
    """lines along the biggest part of the normal of the surface nearest to the box centre"""
    c = x0 + h / 2; best = 1e300; k = 0
    for s in range(len(RR)):
        d = abs(segdist(c, A0[s], A1[s]) - RR[s])
        if d < best:
            best = d; L2 = ((A1[s] - A0[s])**2).sum(); t = min(max(((c - A0[s]) * (A1[s] - A0[s])).sum() / L2, 0.), 1.) if L2 > 0 else 0.; k = int(np.argmax(np.abs(c - A0[s] - t * (A1[s] - A0[s]))))
    return k

@njit(cache=False)
def capq(x0, h, C, R, gx, gw, P, W):
    c = x0 + h / 2; hd = h * 0.8660254037844387; d0 = segdist(c, C[0], C[2]) - R[0]; d1 = R[1] - np.sqrt(((c - C[1])**2).sum())
    if d0 < -hd or d1 < -hd: return 0
    A0 = np.empty((2, 3)); A1 = np.empty((2, 3)); A0[0] = C[0]; A1[0] = C[2]; A0[1] = C[1]; A1[1] = C[1]
    I = np.empty(W.size, np.int64); m = boxq(x0, h, A0, A1, R, lineaxis(x0, h, A0, A1, R), gx, gw, P, W, I); n = 0
    for i in range(m):
        if I[i] == 2: P[n] = P[i]; W[n] = W[i]; n += 1
    return n if m >= 0 else -1

@njit(cache=False)
def capf(d, pl, u0, v0, hh, C, R, inside, gx, gw, P, W):
    """a face square: outer steps along b, lines along a"""
    x0 = np.empty(3); u = (d + 1) % 3; v = (d + 2) % 3; x0[d] = pl; x0[u] = u0; x0[v] = v0; A0 = np.empty((2, 3)); A1 = np.empty((2, 3)); A0[0] = C[0]; A1[0] = C[2]; A0[1] = C[1]; A1[1] = C[1]
    c = x0.copy(); c[u] += hh / 2; c[v] += hh / 2; best = 1e300; a = u
    for s in range(2):
        L2 = ((A1[s] - A0[s])**2).sum(); t = min(max(((c - A0[s]) * (A1[s] - A0[s])).sum() / L2, 0.), 1.) if L2 > 0 else 0.; e = c - A0[s] - t * (A1[s] - A0[s]); q = abs(np.sqrt((e**2).sum()) - R[s])
        if q < best: best = q; a = u if abs(e[u]) >= abs(e[v]) else v
    b = v if a == u else u; a0, a1, b0, b1 = x0[a], x0[a] + hh, x0[b], x0[b] + hh; B = np.empty(40); A = np.empty(8); y = np.empty(3); q0, q1 = np.empty(3), np.empty(3); S = np.empty((2, 3)); B[0] = b0; B[1] = b1; nb = 2; y[d] = pl; HL = np.empty((2, 2))
    U = C[2] - C[0]; l = np.sqrt((U**2).sum())
    for s in range(2):
        for f in range(2): y[a] = a1 if f else a0; lo, hi = hit(A0[s], A1[s], R[s], y, b); nb = put(B, nb, lo, b0, b1); nb = put(B, nb, hi, b0, b1)
        q0[:] = A0[s]; q1[:] = A1[s]; q0[a] = 0; q1[a] = 0; y[a] = 0; lo, hi = hit(q0, q1, R[s], y, b); nb = put(B, nb, lo, b0, b1); nb = put(B, nb, hi, b0, b1)
    if l > 0:
        for e in range(2):
            n = seam(A0[0] if e == 0 else A1[0], U / l, R[0], d, pl, S)
            for j in range(n):
                if a0 <= S[j, a] <= a1: nb = put(B, nb, S[j, b], b0, b1)
    Bs = np.sort(B[:nb]); n = 0
    for ib in range(nb - 1):
        L = Bs[ib + 1] - Bs[ib]
        if L <= 0: continue
        for i in range(gx.size):
            yb = Bs[ib] + L * gx[i]**2 * (3 - 2 * gx[i]); wy = L * gw[i] * 6 * gx[i] * (1 - gx[i]); y[b] = yb; A[0] = a0; A[1] = a1; na = 2
            for s in range(2): lo, hi = hit(A0[s], A1[s], R[s], y, a); HL[s, 0] = lo; HL[s, 1] = hi; na = put(A, na, lo, a0, a1); na = put(A, na, hi, a0, a1)
            As = np.sort(A[:na])
            for ia in range(na - 1):
                la = As[ia + 1] - As[ia]
                if la <= 0: continue
                in0 = HL[0, 0] <= As[ia] and As[ia + 1] <= HL[0, 1]; in1 = HL[1, 0] <= As[ia] and As[ia + 1] <= HL[1, 1]
                if inside and (not in0) or (not inside and (in0 or not in1)): continue
                for j in range(gx.size): P[n, d] = pl; P[n, a] = As[ia] + la * gx[j]; P[n, b] = yb; W[n] = wy * la * gw[j]; n += 1
    return n

@njit(cache=False)
def capnear(x0, h, C, R):
    """does the box meet the capsule: the distance from the axis to a box is convex along the axis"""
    lo, hi = 0., 1.
    for _ in range(80):
        s, t = lo + (hi - lo) / 3, hi - (hi - lo) / 3; f = g = 0.
        for i in range(3):
            u = C[0, i] + s * (C[2, i] - C[0, i]); f += max(x0[i] - u, u - x0[i] - h, 0.)**2; u = C[0, i] + t * (C[2, i] - C[0, i]); g += max(x0[i] - u, u - x0[i] - h, 0.)**2
        if f < g: hi = t
        else: lo = s
    return min(f, g) < R[0]**2

@njit(cache=False)
def axpt(P, C):
    """place along the axis nearest to P, 0 to 1"""
    if C.shape[0] == 2: return 0.
    L2 = 0.; u = 0.
    for i in range(3): L2 += (C[2, i] - C[0, i])**2; u += (P[i] - C[0, i]) * (C[2, i] - C[0, i])
    return min(max(u / L2, 0.), 1.) if L2 > 0 else 0.

@njit(cache=False)
def ctr(C): return C[0].copy() if C.shape[0] == 2 else (C[0] + C[2]) / 2
