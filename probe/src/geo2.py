"""Box room with box plates, turned against a unit lattice: quadrature and assembly of w^2 x lattice splines, curl of the flow. Own code."""
import numpy as np, numba as nb, itertools
from scipy.spatial import ConvexHull
nj = nb.njit

def rot(axis, deg):
    a = np.array(axis, float); a /= np.linalg.norm(a); t = np.deg2rad(deg); C = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * C + (1 - np.cos(t)) * C @ C

# ---- quadrature: pieces (room minus plates, cut at the plates' planes) meet lattice cells ----
@nj
def clip(F, nF, ln, a, b, eps):
    """polyhedron = polygons F[i, :ln[i]]; keep a.x <= b"""
    G = np.empty_like(F); gl = np.zeros_like(ln); ng = 0; cap = np.empty((64, 3)); nc = 0
    for i in range(nF):
        m = 0
        for j in range(ln[i]):
            p = F[i, j - 1 if j else ln[i] - 1]; q = F[i, j]; dp = b - a @ p; dq = b - a @ q
            if (dp > eps and dq < -eps) or (dp < -eps and dq > eps):
                G[ng, m] = p + (q - p) * (dp / (dp - dq)); cap[nc] = G[ng, m]; nc += 1; m += 1
            if dq >= -eps:
                G[ng, m] = q; m += 1
                if dq <= eps: cap[nc] = q; nc += 1
        if m >= 3: gl[ng] = m; ng += 1
    k = 0
    for i in range(nc):  # distinct cap points
        ok = True
        for j in range(k):
            if np.abs(cap[i] - cap[j]).sum() < 1e-10: ok = False; break
        if ok: cap[k] = cap[i]; k += 1
    if k >= 3 and k < nc + 1:
        c = np.zeros(3)
        for i in range(k): c += cap[i] / k
        e = cap[0] - c; f = np.cross(a, e); an = np.empty(k)
        for i in range(k): an[i] = np.arctan2((cap[i] - c) @ f, (cap[i] - c) @ e)
        o = np.argsort(an)
        flat = False  # already a face of the body?
        for i in range(nF):
            if ln[i] >= 3:
                z = 0.
                for j in range(ln[i]): z = max(z, abs(b - a @ F[i, j]))
                if z <= eps: flat = True
        if not flat:
            for i in range(k): G[ng, i] = cap[o[i]]
            gl[ng] = k; ng += 1
    return G, ng, gl

@nj
def cube():
    F = np.zeros((40, 24, 3)); ln = np.zeros(40, np.int64); n = 0
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        for s in range(2):
            q = ((0, 0), (1, 0), (1, 1), (0, 1))
            for j in range(4): F[n, j, k] = s; F[n, j, a] = q[j][0]; F[n, j, b] = q[j][1]
            ln[n] = 4; n += 1
    return F, ln

@nj
def points(cell, A, B, G, wg, T, wt):
    """points and weights of cell (unit cube at cell) cut by A x <= B"""
    side = np.zeros(len(B), np.int64); c = cell + .5
    for i in range(len(B)):
        r = .5 * np.abs(A[i]).sum(); d = B[i] - A[i] @ c
        if d <= -r + 1e-10: return np.zeros((0, 3)), np.zeros(0)
        side[i] = d < r - 1e-10
    m = len(G)
    if side.sum() == 0:
        X = np.empty((m**3, 3)); w = np.empty(m**3); q = 0
        for i in range(m):
            for j in range(m):
                for k in range(m):
                    X[q, 0] = cell[0] + G[i]; X[q, 1] = cell[1] + G[j]; X[q, 2] = cell[2] + G[k]; w[q] = wg[i] * wg[j] * wg[k]; q += 1
        return X, w
    ax = True; lo = cell.copy(); hi = cell + 1.
    for i in range(len(B)):
        k = np.argmax(np.abs(A[i])); v = A[i, k]
        if abs(abs(v) - 1) > 1e-12: ax = False; break
        if v > 0: hi[k] = min(hi[k], B[i])
        else: lo[k] = max(lo[k], -B[i])
    if ax:
        h = hi - lo
        if h.min() < 1e-9: return np.zeros((0, 3)), np.zeros(0)
        X = np.empty((m**3, 3)); w = np.empty(m**3); q = 0
        for i in range(m):
            for j in range(m):
                for k in range(m):
                    X[q, 0] = lo[0] + h[0] * G[i]; X[q, 1] = lo[1] + h[1] * G[j]; X[q, 2] = lo[2] + h[2] * G[k]; w[q] = wg[i] * wg[j] * wg[k] * h[0] * h[1] * h[2]; q += 1
        return X, w
    F, ln = cube(); nF = 6
    for i in range(6):
        for j in range(4): F[i, j] += cell
    for i in range(len(B)):
        if side[i]:
            F, nF, ln = clip(F, nF, ln, A[i], B[i], 1e-12)
            if nF < 4: return np.zeros((0, 3)), np.zeros(0)
    c = np.zeros(3); n = 0
    for i in range(nF):
        for j in range(ln[i]): c += F[i, j]; n += 1
    c /= n; nt = 0
    for i in range(nF): nt += ln[i] - 2
    X = np.empty((nt * len(wt), 3)); w = np.empty(nt * len(wt)); q = 0
    for i in range(nF):
        for j in range(1, ln[i] - 1):
            e0 = F[i, 0] - c; e1 = F[i, j] - c; e2 = F[i, j + 1] - c; det = abs(e0 @ np.cross(e1, e2))
            if det < 1e-15: continue
            for t in range(len(wt)): X[q] = c + T[t, 0] * e0 + T[t, 1] * e1 + T[t, 2] * e2; w[q] = wt[t] * det; q += 1
    return X[:q], w[:q]

def rules(m, mt):
    G, wg = np.polynomial.legendre.leggauss(m); G = (G + 1) / 2; wg = wg / 2
    g, u = np.polynomial.legendre.leggauss(mt); g = (g + 1) / 2; u = u / 2; T = []; W = []
    for i in range(mt):
        for j in range(mt):
            for k in range(mt): T.append((1 - g[i], g[i] * (1 - g[j]), g[i] * g[j] * g[k])); W.append(u[i] * u[j] * u[k] * g[i]**2 * g[j])
    return G, wg, np.array(T), np.array(W)

# ---- jets as arrays: v, g (3), H (3, 3) packed in 10 numbers: v, x y z, xx yy zz, xy xz yz ----
PA = np.array([0, 1, 2, 0, 0, 1]); PB = np.array([0, 1, 2, 1, 2, 2])
@nj
def mul(a, b):
    r = np.empty(10); r[0] = a[0] * b[0]
    for i in range(3): r[1 + i] = a[0] * b[1 + i] + b[0] * a[1 + i]
    for q in range(6): i, j = PA[q], PB[q]; r[4 + q] = a[0] * b[4 + q] + b[0] * a[4 + q] + a[1 + i] * b[1 + j] + a[1 + j] * b[1 + i]
    return r
@nj
def fun(a, f0, f1, f2):
    r = np.empty(10); r[0] = f0
    for i in range(3): r[1 + i] = f1 * a[1 + i]
    for q in range(6): r[4 + q] = f1 * a[4 + q] + f2 * a[1 + PA[q]] * a[1 + PB[q]]
    return r

@nj
def factors(x, n, pl, cut, D):
    """body frame. returns w, then per plate H (slope zero) and H5 (slope and curvature zero)"""
    nbd = len(pl); W = np.zeros((1 + nbd, 10)); den = np.zeros(10); den[0] = 1 / D if cut else 0.
    def_ = np.zeros(10)
    for b in range(nbd + 1):
        for f in range(6 if b == 0 else 1):
            d = np.zeros(10)
            if b == 0:
                k = f // 2
                if f % 2: d[0] = n - x[k]; d[1 + k] = -1
                else: d[0] = x[k]; d[1 + k] = 1
            else:
                s = 0.; g = np.zeros(3); c = 0
                for k in range(3):
                    lo, hi = pl[b - 1, 0, k], pl[b - 1, 1, k]
                    if x[k] < lo: g[k] = x[k] - lo; c += 1
                    elif x[k] > hi: g[k] = x[k] - hi; c += 1
                    s += g[k]**2
                r = np.sqrt(s); d[0] = r; d[1:4] = g / r
                for q in range(6):
                    i, j = PA[q], PB[q]; d[4 + q] = ((1. if i == j and g[i] != 0 else 0.) - g[i] * g[j] / s) / r
            t = d[0]
            if cut and t >= D: continue
            if cut: y = fun(d, (1 - t / D)**2 / t, -1 / t**2 + 1 / D**2, 2 / t**3)
            else: y = fun(d, 1 / t, -1 / t**2, 2 / t**3)
            W[b] += y; den += y
    inv = fun(den, 1 / den[0], -1 / den[0]**2, 2 / den[0]**3); H = np.zeros((nbd, 2, 10)); chi = np.zeros(10); chi[0] = 1
    if not cut: w = inv
    for b in range(nbd + 1):
        if b == 0 and not cut: continue
        sj = mul(W[b], inv); v = sj[0]; h = fun(sj, v * v * (3 - 2 * v), 6 * v * (1 - v), 6 - 12 * v)
        if b: H[b - 1, 0] = h; H[b - 1, 1] = fun(sj, v**3 * (10 - 15 * v + 6 * v * v), 30 * v**2 * (1 - v)**2, 60 * v * (1 - v) * (1 - 2 * v))
        if cut:
            chi -= h
    if cut:
        if nbd == 0: v = sj[0]; u = 1 - v; chi[0] = u * u * (1 + 2 * v)
        c = max(chi[0], 1e-300); w = fun(chi, np.sqrt(c), .5 / np.sqrt(c), -.25 / c**1.5)
    return w, H

@nj
def harmonic(x, n, pl):
    """inverse distances of the solids (room = one) and the joint smooth distance"""
    nbd = len(pl); I = np.zeros((1 + nbd, 10)); den = np.zeros(10)
    for k in range(3):
        for f in range(2):
            d = np.zeros(10); d[0] = n - x[k] if f else x[k]; d[1 + k] = -1. if f else 1.; t = d[0]; I[0] += fun(d, 1 / t, -1 / t**2, 2 / t**3)
    for b in range(nbd):
        d = np.zeros(10); s = 0.; g = np.zeros(3)
        for k in range(3):
            lo, hi = pl[b, 0, k], pl[b, 1, k]
            if x[k] < lo: g[k] = x[k] - lo
            elif x[k] > hi: g[k] = x[k] - hi
            s += g[k]**2
        r = np.sqrt(s); d[0] = r; d[1:4] = g / r
        for q in range(6): i, j = PA[q], PB[q]; d[4 + q] = ((1. if i == j and g[i] != 0 else 0.) - g[i] * g[j] / s) / r
        t = r; I[1 + b] = fun(d, 1 / t, -1 / t**2, 2 / t**3)
    for b in range(nbd + 1): den += I[b]
    return I, fun(den, 1 / den[0], -1 / den[0]**2, 2 / den[0]**3)

@nj
def shapes(x, n, pl, w2, D, kinds):
    """factors of the vector fields: chi (= w2), then by kinds: 1 one own shape a solid, 2 inverse gap, 4 G times the slope of the joint distance, 8 one G for all"""
    nbd = len(pl); m = 1 + (nbd + 1 if kinds & 1 else 0) + (1 if kinds & 2 else 0) + (3 if kinds & 4 else 0) + (1 if kinds & 8 else 0); R = np.zeros((m, 10)); R[0] = w2
    if m == 1: return R
    W = np.zeros((nbd + 1, 10)); den = np.zeros(10); den[0] = 1 / D
    for b in range(nbd + 1):
        for f in range(6 if b == 0 else 1):
            d = np.zeros(10)
            if b == 0:
                k = f // 2; d[0] = n - x[k] if f % 2 else x[k]; d[1 + k] = -1. if f % 2 else 1.
            else:
                s = 0.; g = np.zeros(3)
                for k in range(3):
                    lo, hi = pl[b - 1, 0, k], pl[b - 1, 1, k]
                    if x[k] < lo: g[k] = x[k] - lo
                    elif x[k] > hi: g[k] = x[k] - hi
                    s += g[k]**2
                r = np.sqrt(s); d[0] = r; d[1:4] = g / r
                for q in range(6): i, j = PA[q], PB[q]; d[4 + q] = ((1. if i == j and g[i] != 0 else 0.) - g[i] * g[j] / s) / r
            t = d[0]
            if t < D: W[b] += fun(d, (1 - t / D)**2 / t, -1 / t**2 + 1 / D**2, 2 / t**3)
        den += W[b]
    inv = fun(den, 1 / den[0], -1 / den[0]**2, 2 / den[0]**3); G = np.zeros(10); q = 1
    for b in range(nbd + 1):
        s = mul(W[b], inv); v = s[0]; g_ = fun(s, v * v * (1 - v)**2, 2 * v * (1 - v) * (1 - 2 * v), 2 - 12 * v + 12 * v * v); G += g_
        if kinds & 1: R[q] = g_; q += 1
    if kinds & 6: I, Wj = harmonic(x, n, pl)
    if kinds & 2:
        P = np.zeros(10)
        for a in range(nbd + 1):
            for b in range(a): P += mul(I[a], I[b])
        K = mul(Wj, P) * D; v = K[0]; K = fun(K, v * v / (1 + v), v * (2 + v) / (1 + v)**2, 2 / (1 + v)**3); R[q] = mul(G, K); q += 1
    if kinds & 4:
        h = 1e-4 * min(1., Wj[0])
        for i in range(3):
            e = np.zeros(3); e[i] = h; a, Wp = harmonic(x + e, n, pl); a, Wm = harmonic(x - e, n, pl); Y = np.zeros(10); Y[0] = Wj[1 + i]; H = full(Wj)
            for j in range(3): Y[1 + j] = H[i, j]
            for j in range(6): Y[4 + j] = (Wp[4 + j] - Wm[4 + j]) / 2 / h
            R[q] = mul(G, Y); q += 1
    if kinds & 8: R[q] = G
    return R

@nj
def step5(d, D1, D2):
    if d <= D1: return 0., 0., 0.
    if d >= D2: return 1., 0., 0.
    L = D2 - D1; t = (d - D1) / L
    return t**3 * (10 - 15 * t + 6 * t * t), 30 * t * t * (1 - t)**2 / L, 60 * t * (1 - t) * (1 - 2 * t) / L**2

@nj
def tangm(x, n, pl, D1, D2):
    """body frame: jets of the matrix Pi (no part along a wall's normal within D1 of it, all parts beyond D2). second value: 1 if Pi = I here"""
    Pm = np.zeros((3, 3, 10)); idn = 1
    for c in range(3):
        a0, a1, a2 = step5(x[c], D1, D2); b0, b1, b2 = step5(n - x[c], D1, D2)
        Pm[c, c, 0] = a0 * b0; Pm[c, c, 1 + c] = a1 * b0 - a0 * b1; Pm[c, c, 4 + c] = a2 * b0 - 2 * a1 * b1 + a0 * b2
        if a0 * b0 != 1.: idn = 0
    for b in range(len(pl)):
        s = 0.; g = np.zeros(3); act = np.zeros(3)
        for k in range(3):
            lo, hi = pl[b, 0, k], pl[b, 1, k]
            if x[k] < lo: g[k] = x[k] - lo; act[k] = 1
            elif x[k] > hi: g[k] = x[k] - hi; act[k] = 1
            s += g[k]**2
        r = np.sqrt(s)
        if r >= D2: continue
        idn = 0; d = np.zeros(10); d[0] = r; d[1:4] = g / r
        for q in range(6):
            i, j = PA[q], PB[q]; d[4 + q] = ((1. if i == j and act[i] else 0.) - g[i] * g[j] / s) / r
        t0, t1, t2 = step5(r, D1, D2); rho = fun(d, 1 - t0, -t1, -t2); nu = np.zeros((3, 10))
        for i in range(3):
            nu[i, 0] = g[i] / r
            for j in range(3):
                nu[i, 1 + j] = d[4 + i] if i == j else d[4 + (3 if i + j == 1 else (4 if i + j == 2 else 5))]
            for q in range(6):
                j, k = PA[q], PB[q]; dij = 1. if i == j and act[i] else 0.; dik = 1. if i == k and act[i] else 0.; djk = 1. if j == k and act[j] else 0.
                nu[i, 4 + q] = -(dij * g[k] + dik * g[j] + djk * g[i]) / r**3 + 3 * g[i] * g[j] * g[k] / r**5
        R = np.zeros((3, 3, 10))
        for i in range(3):
            for j in range(3):
                R[i, j] = -mul(rho, mul(nu[i], nu[j]))
            R[i, i, 0] += 1.
        Pn = np.zeros((3, 3, 10))
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    if Pm[k, j, 0] != 0. or np.abs(Pm[k, j]).max() > 0: Pn[i, j] += mul(R[i, k], Pm[k, j])
        Pm = Pn
    return Pm, idn

@nj
def bsp(t, p):
    """splines of degree p that are alive on [0, 1): v[i], d, dd; i = 0 is the one that started p cells earlier"""
    N = np.zeros((3, 6)); 
    from_ = np.zeros((7, 7)); from_[0, 0] = 1.
    for q in range(1, p + 1):
        for i in range(q + 1):
            a = 0.
            if i > 0: a += (t + q - i) / q * from_[q - 1, i - 1]
            if i < q: a += (1 - t + i) / q * from_[q - 1, i]
            from_[q, i] = a
    for i in range(p + 1): N[0, i] = from_[p, i]
    if p >= 1:
        for i in range(p + 1): N[1, i] = (from_[p - 1, i - 1] if i > 0 else 0.) - (from_[p - 1, i] if i < p else 0.)
    if p >= 2:
        for i in range(p + 1):
            a = from_[p - 2, i - 2] if i >= 2 else 0.; b = from_[p - 2, i - 1] if 1 <= i <= p - 1 else 0.; c = from_[p - 2, i] if i <= p - 2 else 0.; N[2, i] = a - 2 * b + c
    return N

@nj
def rowsof(h, k, r, u):
    """potential h e_k in the lattice frame: flow u and its curl r"""
    H = ((h[4], h[7], h[8]), (h[7], h[5], h[9]), (h[8], h[9], h[6])); a = (k + 1) % 3; b = (k + 2) % 3
    for i in range(3): r[i] = H[k][i]
    r[k] -= h[4] + h[5] + h[6]; u[k] = 0; u[a] = h[1 + b]; u[b] = -h[1 + a]
@nj
def turnj(h, Q):
    r = np.empty(10); r[0] = h[0]; r[1:4] = Q @ h[1:4]; H = np.array([[h[4], h[7], h[8]], [h[7], h[5], h[9]], [h[8], h[9], h[6]]]); H = Q @ H @ Q.T
    for q in range(6): r[4 + q] = H[PA[q], PB[q]]
    return r
@nj
def cr(a, b): return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
@nj
def full(h): return np.array([[h[4], h[7], h[8]], [h[7], h[5], h[9]], [h[8], h[9], h[6]]])

@nj
def lift(H, x, j):
    """potential H a: a = e x r / 2 (j < 3) or -r^2 e / 2 (j >= 3), x from the body's middle"""
    e = np.zeros(3); e[j % 3] = 1; g = H[1:4].copy(); h = full(H); L = h[0, 0] + h[1, 1] + h[2, 2]
    if j < 3: a = .5 * cr(e, x); return cr(g, a) + H[0] * e, -a * L + h @ a + 1.5 * cr(g, e)
    a = -.5 * (x @ x) * e; v = cr(e, x); return cr(g, a) + H[0] * v, -g * (e @ x) - a * L + h @ a + (x @ g) * e + cr(g, v) + 2 * H[0] * e

@nj
def phis(x, pb, mode, Q, off, lat):
    """body scalars phi_j(x, y) as jets in the body frame. mode 0: powers 1..4 of the scaled place; 1: quadratic splines of the body's own; 2: the lattice's"""
    c = (pb[0] + pb[1]) / 2; h = (pb[1] - pb[0]) / 2
    if mode == 0:
        R = np.zeros((14, 10)); X = (x[0] - c[0]) / h[0]; Y = (x[1] - c[1]) / h[1]; q = 0
        for t in range(1, 5):
            for i in range(t + 1):
                j = t - i; R[q, 0] = X**i * Y**j
                if i: R[q, 1] = i * X**(i - 1) * Y**j / h[0]
                if j: R[q, 2] = j * X**i * Y**(j - 1) / h[1]
                if i > 1: R[q, 4] = i * (i - 1) * X**(i - 2) * Y**j / h[0]**2
                if j > 1: R[q, 5] = j * (j - 1) * X**i * Y**(j - 2) / h[1]**2
                if i and j: R[q, 7] = i * j * X**(i - 1) * Y**(j - 1) / h[0] / h[1]
                q += 1
        return R
    pp = 3 if mode == 3 else 2
    if mode != 2: a0 = pb[0, 0]; b0 = pb[0, 1]; n0 = int(np.ceil(2 * h[0] - 1e-9)) + pp; n1 = int(np.ceil(2 * h[1] - 1e-9)) + pp; s0 = 2 * h[0] / (n0 - pp); s1 = 2 * h[1] / (n1 - pp)
    else: a0 = -off[0]; b0 = -off[1]; n0 = n1 = lat; s0 = s1 = 1.
    R = np.zeros((n0 * n1, 10)); X = (x[0] - a0) / s0; Y = (x[1] - b0) / s1; I = int(np.floor(X)); J = int(np.floor(Y)); A = bsp(X - I, pp); B = bsp(Y - J, pp)
    for i in range(pp + 1):
        for j in range(pp + 1):
            if 0 <= I + i < n0 and 0 <= J + j < n1:
                q = (I + i) * n1 + J + j; R[q, 0] = A[0, i] * B[0, j]; R[q, 1] = A[1, i] * B[0, j] / s0; R[q, 2] = A[0, i] * B[1, j] / s1; R[q, 4] = A[2, i] * B[0, j] / s0**2; R[q, 5] = A[0, i] * B[2, j] / s1**2; R[q, 7] = A[1, i] * B[1, j] / s0 / s1
    return R

@nj
def film(H, p):
    """potential -p grad H: flow grad H x grad p, and its curl"""
    a = H[1:4].copy(); b = p[1:4].copy(); h = full(H); f = full(p); return cr(a, b), a * (f[0, 0] + f[1, 1] + f[2, 2]) - b * (h[0, 0] + h[1, 1] + h[2, 2]) + h @ b - f @ a

@nj
def sigma(x, n, pl, D):
    """1 on every wall, 0 beyond D from all of them: the sum of the shares"""
    z = 0.
    for k in range(3):
        for d in (x[k], n - x[k]):
            if d < D: z += (1 - d / D)**2 / d
    for b in range(len(pl)):
        s = 0.
        for k in range(3): s += max(pl[b, 0, k] - x[k], x[k] - pl[b, 1, k], 0.)**2
        d = np.sqrt(s)
        if d < D: z += (1 - d / D)**2 / d
    return z / (z + 1 / D)

@nj
def work(D1, D2, cells, A, B, Q, off, n, pl, cut, D, deg, mode, nphi, lat, lo, sh, ds, los, shs, frc, rl, G, wg, T, wt, mass, KS, kinds, MS, il, L, CC, EE, FF, FE, TS, TW, TB, vol, ne, nl, nT, q1, Nq, nbd):
    for ii in range(il, len(L), 8):
        z = cells[L[ii]]; cz = z.astype(np.float64); X0 = [np.zeros((0, 3))]; w0 = [np.zeros(0)]
        for ip in range(len(B)):
            xx, ww = points(cz, A[ip], B[ip], G, wg, T, wt)
            if len(ww): X0.append(xx); w0.append(ww)
        M = 0
        for ww in w0: M += len(ww)
        if M == 0: continue
        nr = 6 if mass > 0 else 3; nk = KS.shape[2] // 3; n0 = 81 * nk; Z = np.zeros((n0 + ne, nr * M)); U = np.zeros((n0 + ne, 3 * M)); FR = np.zeros((nl, 3 * M)); P = np.zeros((3, 27, M)); SG = np.zeros(M); TG = np.zeros((3, M, Nq + nT)); m = 0; r = np.empty(3); u = np.empty(3)
        for ib in range(1, len(w0)):
            for jj in range(len(w0[ib])):
                y = X0[ib][jj]; wq = w0[ib][jj]; sw = np.sqrt(wq); x = Q.T @ (y - off); vol[il] += wq
                w, H = factors(x, n, pl, cut, D); W = turnj(w, Q); W2 = shapes(x, n, pl, mul(w, w), D, kinds)
                idn = 1; PL = np.zeros((3, 3, 10)); r2 = np.empty(3); u2 = np.empty(3)
                if D2 > 0:
                    Pm, idn = tangm(x, n, pl, D1, D2)
                    if not idn:
                        for c in range(3):
                            for d_ in range(3):
                                if np.abs(Pm[c, d_]).max() == 0.: continue
                                tj = turnj(Pm[c, d_], Q)
                                for i in range(3):
                                    for k_ in range(3): PL[i, k_] += Q[i, c] * Q[k_, d_] * tj
                for ik in range(nk): W2[ik] = turnj(W2[ik], Q)
                if MS.shape[0] > 1: SG[m] = sigma(x, n, pl, D)
                S1 = np.empty((3, 3, 6)); S2 = np.empty((3, 3, 6))
                for k in range(3): S2[k] = bsp(y[k] - cz[k], 2); S1[k] = bsp(y[k] - cz[k], 1)
                for k in range(3):
                    for a in range(27):
                        i0, i1, i2 = a // 9, (a // 3) % 3, a % 3; j = (i0, i1, i2)
                        if deg == 1 and j[k] == 2: continue
                        s0 = S1[0] if deg == 1 and k == 0 else S2[0]; s1 = S1[1] if deg == 1 and k == 1 else S2[1]; s2 = S1[2] if deg == 1 and k == 2 else S2[2]
                        f = np.empty(10); a0, a1, a2 = s0[0, i0], s0[1, i0], s0[2, i0]; c0, c1, c2 = s1[0, i1], s1[1, i1], s1[2, i1]; e0, e1, e2 = s2[0, i2], s2[1, i2], s2[2, i2]
                        f[0] = a0 * c0 * e0; f[1] = a1 * c0 * e0; f[2] = a0 * c1 * e0; f[3] = a0 * c0 * e1; f[4] = a2 * c0 * e0; f[5] = a0 * c2 * e0; f[6] = a0 * c0 * e2; f[7] = a1 * c1 * e0; f[8] = a1 * c0 * e1; f[9] = a0 * c1 * e1
                        P[k, a, m] = f[0] * sw
                        for ik in range(nk):
                            if W2[ik, 0] == 0: continue
                            h_ = mul(W2[ik], f); q_ = 3 * (nk * a + ik) + k
                            if idn or ik == 0: rowsof(h_, k, r, u)
                            else:
                                r[:] = 0.; u[:] = 0.
                                for i in range(3):
                                    if np.abs(PL[i, k]).max() == 0.: continue
                                    rowsof(mul(h_, PL[i, k]), i, r2, u2); r += r2; u += u2
                            for i in range(3): Z[q_, 3 * m + i] = r[i] * sw; U[q_, 3 * m + i] = u[i] * sw
                # smooth scalars q: 3 q grad w + w grad q
                if ds > 0:
                    q0 = bsp(y[0] - cz[0], ds); q2 = bsp(y[1] - cz[1], ds); q3 = bsp(y[2] - cz[2], ds); t = 0
                    for i in range(q1):
                        for j_ in range(q1):
                            for l in range(q1):
                                v = q0[0, i] * q2[0, j_] * q3[0, l]
                                TG[0, m, t] = (3 * v * W[1] + W[0] * q0[1, i] * q2[0, j_] * q3[0, l]) * sw
                                TG[1, m, t] = (3 * v * W[2] + W[0] * q0[0, i] * q2[1, j_] * q3[0, l]) * sw
                                TG[2, m, t] = (3 * v * W[3] + W[0] * q0[0, i] * q2[0, j_] * q3[1, l]) * sw; t += 1
                for b in range(nbd):
                    e = b * (nphi + 6 if rl else nphi); mid = (pl[b, 0] + pl[b, 1]) / 2; g5 = H[b, 1, 1:4] / W[0]**2
                    tv = Q @ g5
                    for k in range(3): TG[k, m, Nq + b * (nphi + 1)] = tv[k] * sw
                    if nphi:
                        ph = phis(x, pl[b], mode, Q, off, lat)
                        for j2 in range(nphi):
                            if ph[j2, 0] == 0 and ph[j2, 1] == 0 and ph[j2, 2] == 0: continue
                            uu, rr = film(H[b, 0], ph[j2]); uu = Q @ uu; rr = Q @ rr; tv = Q @ (ph[j2, 0] * g5 - (H[b, 0, 0] - H[b, 1, 0]) / W[0]**2 * ph[j2, 1:4])
                            for i in range(3): Z[n0 + e + j2, 3 * m + i] = rr[i] * sw; U[n0 + e + j2, 3 * m + i] = uu[i] * sw; TG[i, m, Nq + b * (nphi + 1) + 1 + j2] = tv[i] * sw
                    if rl:
                        for j2 in range(6):
                            uu, rr = lift(H[b, 0], x - mid, j2); uu = Q @ uu; rr = Q @ rr
                            for i in range(3): Z[n0 + e + nphi + j2, 3 * m + i] = rr[i] * sw; U[n0 + e + nphi + j2, 3 * m + i] = uu[i] * sw
                for l in range(nl):
                    for i in range(3): FR[l, 3 * m + i] = np.sin(frc[l, i, 3] + frc[l, i, 0] * x[0] + frc[l, i, 1] * x[1] + frc[l, i, 2] * x[2]) * sw
                m += 1
        if mass > 0: Z[:, 3 * M:] = U * np.sqrt(mass)
        K = Z @ Z.T; FL = U @ FR.T; fid = np.empty(27, np.int64); nc = 3 * nk
        for a in range(27): fid[a] = ((z[0] - 2 + a // 9 - lo[0]) * sh[1] + z[1] - 2 + (a // 3) % 3 - lo[1]) * sh[2] + z[2] - 2 + a % 3 - lo[2]
        # deg 1 parts start one cell later
        for a in range(27):
            for a2 in range(27):
                st = ((a2 // 9 - a // 9 + 2) * 5 + (a2 // 3) % 3 - (a // 3) % 3 + 2) * 5 + a2 % 3 - a % 3 + 2
                for k in range(nc):
                    for k2 in range(nc): KS[fid[a], st, k, k2] += K[nc * a + k, nc * a2 + k2]
            for k in range(nc):
                CC[fid[a], k] += K[nc * a + k, n0:]; FF[fid[a], k] += FL[nc * a + k]
        EE[il] += K[n0:, n0:]; FE[il] += FL[n0:]
        if MS.shape[0] > 1:  # best splines for sigma^j x spline, averaged over cells
            P0 = P[0].copy(); GM = P0 @ P0.T; dg = 1 / np.sqrt(np.diag(GM)); e, V = np.linalg.eigh(GM * np.outer(dg, dg)); ok = e > 1e-10 * e[-1]; V = V[:, ok].copy()
            if ds == 0:
                for a in range(27): TW[fid[a], 0] += GM[a, a]
            for jp in range(2):
                R = P0 @ (P0 * SG**(jp + 1)).T; Y = (dg.reshape(-1, 1) * (V / e[ok])) @ (V.T @ (dg.reshape(-1, 1) * R))
                for a in range(27):
                    for a2 in range(27): MS[fid[a], ((a2 // 9 - a // 9 + 2) * 5 + (a2 // 3) % 3 - (a // 3) % 3 + 2) * 5 + a2 % 3 - a % 3 + 2, jp] += GM[a, a] * Y[a, a2]
        if ds > 0:
            for k in range(3):
                act = np.array([a for a in range(27) if not (deg == 1 and (a // 9, (a // 3) % 3, a % 3)[k] == 2)]); Pk = P[k][act]; GM = Pk @ Pk.T; dg = 1 / np.sqrt(np.diag(GM)); e, V = np.linalg.eigh(GM * np.outer(dg, dg)); ok = e > 1e-10 * e[-1]; V = V[:, ok]
                R = np.ascontiguousarray(Pk) @ np.ascontiguousarray(TG[k]); Y = (dg.reshape(-1, 1) * (V / e[ok])) @ (V.T @ (dg.reshape(-1, 1) * R))
                for ia in range(len(act)):
                    a = act[ia]; ww = GM[ia, ia]; f = fid[a]; TW[f, k] += ww; j = (a // 9, (a // 3) % 3, a % 3)
                    # scalar t = (i, j, l) starts at z - ds + i ; function starts at z - 2 + j ; stencil number from function start - ds
                    t = 0
                    for i in range(q1):
                        for j_ in range(q1):
                            for l in range(q1): TS[f, k, ((i + 2 - j[0]) * (ds + 3) + j_ + 2 - j[1]) * (ds + 3) + l + 2 - j[2]] += ww * Y[ia, t]; t += 1
                    TB[f, k] += ww * Y[ia, Nq:]

@nj(parallel=True)
def assemble(D1, D2, cells, A, B, Q, off, n, pl, cut, D, deg, mode, nphi, lat, lo, sh, ds, los, shs, frc, rl, G, wg, T, wt, mass, KS, kinds, MS):
    """KS[f, 125, 3, 3] lattice stencil; C[f, 3, extra]; E extra x extra; projection sums for copies of scalar gradients (degree ds) and body vectors"""
    N = sh[0] * sh[1] * sh[2]; nbd = len(pl); ne = nbd * (nphi + (6 if rl else 0)) + 0; nl = len(frc); nT = nbd * (nphi + 1); q1 = ds + 1; Nq = q1**3
    CC = np.zeros((N, KS.shape[2], ne)); EE = np.zeros((8, ne, ne)); FF = np.zeros((N, KS.shape[2], nl)); FE = np.zeros((8, ne, nl)); TS = np.zeros((N, 3, (ds + 3)**3)); TW = np.zeros((N, 3)); TB = np.zeros((N, 3, nT)); vol = np.zeros(8)
    # colours of cells: 3 x 3 x 3, so that no two threads write the same function
    col = np.empty(len(cells), np.int64)
    for i in range(len(cells)): col[i] = (cells[i, 0] % 3) * 9 + (cells[i, 1] % 3) * 3 + cells[i, 2] % 3
    for cc in range(27):
        L = np.nonzero(col == cc)[0]
        for il in nb.prange(8): work(D1, D2, cells, A, B, Q, off, n, pl, cut, D, deg, mode, nphi, lat, lo, sh, ds, los, shs, frc, rl, G, wg, T, wt, mass, KS, kinds, MS, il, L, CC, EE, FF, FE, TS, TW, TB, vol, ne, nl, nT, q1, Nq, nbd)
    E = np.zeros((ne, ne)); Fe = np.zeros((ne, nl))
    for i in range(8): E += EE[i]; Fe += FE[i]
    return CC, E, FF, Fe, TS, TW, TB, vol.sum()
