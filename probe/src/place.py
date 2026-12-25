"""Placement of the nested levels from closed curves only (class Wanted holds the rule).
Largest balls are in closed form against every segment and arc (first contact of a ball that grows from y along the normal); on y's own arc it is the arc's own radius.  Curve sampling is refined until it follows a, g and s."""
import numpy as np
from geo import jit, ends
NUM = dict(rho=1.6, gamma=2., kappa=8., beta=.125)

@jit
def at(p, t):
    """point at t in [0, 1] and the unit normal into the solid"""
    if p[0] == 0: dx, dy = p[4] - p[2], p[5] - p[3]; L = np.hypot(dx, dy); return p[2] + t * dx, p[3] + t * dy, -dy / L, dx / L
    a = p[5] + t * (p[6] - p[5]); c, s = np.cos(a), np.sin(a); return p[2] + p[4] * c, p[3] + p[4] * s, -p[7] * c, -p[7] * s
@jit
def length(p): return np.hypot(p[4] - p[2], p[5] - p[3]) if p[0] == 0 else p[4] * (p[6] - p[5])
@jit
def touch(p, x, y, mx, my, ex0, ey0, ex1, ey1):
    """radius of the ball that touches y with normal m and first meets piece p (inf: never).  Ends shared with y's own piece are skipped: that piece speaks for them."""
    r = np.inf; x0, y0, x1, y1 = ends(p)
    for zx, zy in ((x0, y0), (x1, y1)):
        if min(np.hypot(zx - ex0, zy - ey0), np.hypot(zx - ex1, zy - ey1)) < 1e-9: continue
        d = mx * (zx - x) + my * (zy - y)
        if d > 0: r = min(r, ((zx - x) ** 2 + (zy - y) ** 2) / (2 * d))
    if p[0] == 0:
        dx, dy = p[4] - p[2], p[5] - p[3]; L = np.hypot(dx, dy); tx, ty = dx / L, dy / L; nx, ny = -ty, tx; d = nx * (x - p[2]) + ny * (y - p[3])
        if abs(d) < 1e-14: return r
        if d < 0: nx, ny, d = -nx, -ny, -d
        q = 1 - (mx * nx + my * ny)
        if q > 1e-15:
            c = d / q; u = tx * (x + c * mx - p[2]) + ty * (y + c * my - p[3])
            if 0 <= u <= L: r = min(r, c)
        return r
    qx, qy, R = x - p[2], y - p[3], p[4]; q = np.hypot(qx, qy); num = (R - q) * (R + q); qm = qx * mx + qy * my; am = .5 * (p[5] + p[6])
    for s in (1., -1.):
        den = 2 * (qm + s * R)
        if abs(den) < 1e-15 * R: continue
        c = num / den
        if not c > 0: continue
        ux, uy = qx + c * mx, qy + c * my; o = 1. if (s < 0 or c <= R) else -1.
        a = np.arctan2(o * uy, o * ux); a = am + (a - am + np.pi) % (2 * np.pi) - np.pi
        if p[5] <= a <= p[6]: r = min(r, c)
    return r
@jit
def balls(P, own, J, T):
    """a (largest ball in the solid) and g (diameter of the largest fluid ball that also touches another owner; inf when the owner's own surface is met first) at piece J, parameter T"""
    n = len(J); A, Gp = np.empty(n), np.empty(n); X = np.empty((n, 2))
    for i in range(n):
        p = P[J[i]]; x, y, mx, my = at(p, T[i]); X[i] = x, y; e = ends(p); a = p[4] if p[0] == 1 and p[7] > 0 else np.inf; me = p[4] if p[0] == 1 and p[7] < 0 else np.inf; ot = np.inf
        for j in range(len(P)):
            if j == J[i]: continue
            if own[j] == own[J[i]]: a = min(a, touch(P[j], x, y, mx, my, *e)); me = min(me, touch(P[j], x, y, -mx, -my, *e))
            else: ot = min(ot, touch(P[j], x, y, -mx, -my, *e))
        A[i] = a; Gp[i] = 2 * ot if ot < me else np.inf
    return A, Gp, X
@jit
def doubling(X, g, I0, I1, cap):
    """D: distance from each sample to the nearest surface point with g at least twice its own (crossings inside an interval by interpolation of log g).  g above cap is not looked at"""
    n = len(g); D = np.full(n, np.inf)
    for i in range(n):
        if not g[i] < cap: D[i] = np.inf; continue
        t = 2 * g[i]; b = np.inf
        for k in range(len(I0)):
            u, v = I0[k], I1[k]; gu, gv = g[u], g[v]
            if gu > gv: u, v, gu, gv = v, u, gv, gu
            if gv < t: continue
            if gu >= t: b = min(b, np.hypot(X[u, 0] - X[i, 0], X[u, 1] - X[i, 1]), np.hypot(X[v, 0] - X[i, 0], X[v, 1] - X[i, 1])); continue
            f = 1. if gv == np.inf else np.log(t / gu) / np.log(gv / gu); b = min(b, np.hypot(X[u, 0] + f * (X[v, 0] - X[u, 0]) - X[i, 0], X[u, 1] + f * (X[v, 1] - X[u, 1]) - X[i, 1]))
        D[i] = b
    return D
@jit
def cellmin(Y, s, beta, X0, H):
    """least lam in each box (corner X0, size H); Y sorted by s"""
    o = np.full(len(X0), np.inf)
    for c in range(len(X0)):
        b = np.inf
        for i in range(len(s)):
            if s[i] >= b: break
            dx = max(X0[c, 0] - Y[i, 0], Y[i, 0] - X0[c, 0] - H, 0.); dy = max(X0[c, 1] - Y[i, 1], Y[i, 1] - X0[c, 1] - H, 0.); b = min(b, s[i] + beta * np.hypot(dx, dy))
        o[c] = b
    return o

class Wanted:
    """surface samples with their a, g, D, s.  P: pieces, own: owner of each piece (one rigid body, all fixed walls, or one soft body)"""
    def __init__(w, P, own, h, Kmax, fine=1., **num):
        w.num = {**NUM, **num}; rho, gam, kap, w.beta = [w.num[k] for k in ('rho', 'gamma', 'kappa', 'beta')]; own = np.asarray(own); lm = h / 2 ** Kmax / 4 / fine; Ln = np.array([length(p) for p in P]); J, T, I0, I1 = [], [], [], []; n = 0
        for j, L in enumerate(Ln): m = max(2, int(np.ceil(L / (h / 4)))); e = min(.02 / m, lm / 25 / L); J += [j] * (m + 1); T += list(np.clip(np.arange(m + 1) / m, e, 1 - e)); I0 += range(n, n + m); I1 += range(n + 1, n + m + 1); n += m + 1
        J, T, I0, I1 = np.array(J), np.array(T), np.array(I0), np.array(I1); a, g, X = balls(P, own, J, T); r = lambda u, v: np.maximum(np.minimum(u, 1e30), np.minimum(v, 1e30)) / np.minimum(np.minimum(u, 1e30), np.minimum(v, 1e30)); q = 1.15 ** (1 / fine); cap = 2 * gam * h * 1.01
        def split(m):
            nonlocal J, T, I0, I1, a, g, X
            k = np.flatnonzero(m); Jn, Tn = J[I0[k]], .5 * (T[I0[k]] + T[I1[k]]); an, gn, Xn = balls(P, own, Jn, Tn); i = len(J) + np.arange(len(k)); J, T, a, g, X = np.r_[J, Jn], np.r_[T, Tn], np.r_[a, an], np.r_[g, gn], np.r_[X, Xn]; I0, I1 = np.r_[I0, i], np.r_[I1, I1[k]]; I1[k] = i
        for it in range(40):
            l = Ln[J[I0]] * (T[I1] - T[I0]); m = (l > lm) & (((np.minimum(g[I0], g[I1]) < 4 * cap) & (r(g[I0], g[I1]) > q)) | ((np.minimum(a[I0], a[I1]) < 2 * rho * h) & (r(a[I0], a[I1]) > q)))
            if not m.any(): break
            split(m)
        for it in range(40):
            D = doubling(X, g, I0, I1, cap); s = np.minimum(a / rho, np.maximum(g / gam, D / kap)); l = Ln[J[I0]] * (T[I1] - T[I0]); b = np.minimum(s[I0], s[I1]); m = (l > lm) & (b < 2 * h) & (l > .5 * b / fine)
            if not m.any(): break
            split(m)
        w.X, w.a, w.g, w.D, w.s, w.J, w.T, w.h, w.K = X, a, g, D, s, J, T, h, Kmax; k = np.flatnonzero(s < h); k = k[np.argsort(s[k])]; w.Y, w.S = X[k], s[k]
    def lam(w, X0, H): return cellmin(w.Y, w.S, w.beta, np.asarray(X0, float), H)
    def cells(w, i0, nx, ny):
        """nested cell sets: list of integer cell indices (i, j) of level k (corner = i h_k), and the report of where K_max stopped the rule"""
        I, J = [q.ravel() for q in np.meshgrid(i0[0] + np.arange(nx), i0[1] + np.arange(ny), indexing='ij')]; C = [np.stack([I, J], 1)]
        for k in range(1, w.K + 1):
            H = w.h / 2 ** (k - 1); c = C[-1]; c = c[w.lam(c * H, H) < H * (1 - 1e-9)] if len(c) and len(w.S) else c[:0]
            if not len(c): break
            C.append(np.concatenate([2 * c + np.array(q) for q in ((0, 0), (0, 1), (1, 0), (1, 1))]))
        w.stop = dict(cells=0, levels=0., at=[])
        if len(C) == w.K + 1:
            H = w.h / 2 ** w.K; c = C[-1]; q = w.lam(c * H, H); m = q < H * (1 - 1e-9)
            if m.any(): z = c[m][np.argsort(q[m])[:4]] * H; w.stop = dict(cells=int(m.sum()), levels=float(np.log2(H / max(q.min(), 1e-300))), at=z.tolist())
        return C
