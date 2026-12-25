"""Plane Stokes flow on a graded square tree: biquadratic functions times a wall weight, linear pressure per leaf.

Convex bodies (discs, ellipses or boxes as polygons) inside a disc. Weight w = 1/(1 + L Phi), share of a body in the lift
L Phi_b w ('own') or Phi_b/Phi ('ratio'). L: a constant or the continuous leaf size. Phi: surface integral ('form') or 1/distance ('dist').
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.special import ellipk, ellipe


class Disc:
    def __init__(s, c, a): s.c = np.array(c, float); s.a = a; s.size = a
    def sdf(s, X): return np.hypot(*(X - s.c).T) - s.a
    def span(s, y):
        q = s.a ** 2 - (y - s.c[1]) ** 2; r = np.sqrt(np.maximum(q, 0))
        return s.c[0] - r, s.c[0] + r, q > 0
    def breaks(s, x0, x1):
        o = [s.c[1] - s.a, s.c[1] + s.a]
        for x in (x0, x1):
            q = s.a ** 2 - (x - s.c[0]) ** 2
            if q > 0: o += [s.c[1] - q ** .5, s.c[1] + q ** .5]
        return o
    def phi(s, X, inner=False):
        """value and gradient; inner: the fluid is inside the circle"""
        d = X - s.c; R = np.maximum(np.hypot(*d.T), 1e-14); a = s.a
        m = np.minimum(4 * a * R / (R + a) ** 2, 1); mc = ((R - a) / (R + a)) ** 2
        K = _K(mc); E = ellipe(m)
        # dE/dm = (E-K)/(2m); dK/dm = (E-(1-m)K)/(2m(1-m)); dm/dR = 4a(a-R)/(R+a)^3
        dm = 4 * a * (a - R) / (R + a) ** 3
        dE = (E - K) / (2 * m) * dm; dK = (E - mc * K) / (2 * m * mc) * dm
        g = -1 if inner else 1
        if inner:
            f = E / (a - R) + K / (a + R)
            df = dE / (a - R) + E / (a - R) ** 2 + dK / (a + R) - K / (a + R) ** 2
        else:
            f = E / (R - a) - K / (R + a)
            df = dE / (R - a) - E / (R - a) ** 2 - dK / (R + a) + K / (R + a) ** 2
            far = R > 60 * a
            if far.any():
                t = (a / R[far]) ** 2; r = R[far]; p = np.pi * a * a / 2
                # half the area integral of 1/r^3: 1 + (9/8) t + (75/64) t^2
                f[far] = p / r ** 3 * (1 + 9 / 8 * t + 75 / 64 * t * t)
                df[far] = -p / r ** 4 * (3 + 45 / 8 * t + 525 / 64 * t * t)
        return f, (df / R)[:, None] * d
    def dist(s, X, inner=False):
        d = X - s.c; R = np.maximum(np.hypot(*d.T), 1e-14); q = (s.a - R) if inner else (R - s.a)
        g = -1 if inner else 1
        return 1 / q, (-g / q ** 2 / R)[:, None] * d


def _K(mc):
    from scipy.special import ellipkm1
    return ellipkm1(mc)


class Poly:
    """convex polygon, counterclockwise"""
    def __init__(s, V, size):
        s.V = np.array(V, float); s.size = size; s.c = s.V.mean(0); s.W = np.roll(s.V, -1, 0)
        t = s.W - s.V; s.l = np.hypot(*t.T); s.t = t / s.l[:, None]; s.n = np.c_[s.t[:, 1], -s.t[:, 0]]
    def sdf(s, X):
        X = np.atleast_2d(X); o = np.empty(len(X))
        for i in range(0, len(X), 20000):
            D = X[i:i + 20000, None] - s.V[None]; u = (D * s.t).sum(2); v = (D * s.n).sum(2)
            q = np.clip(u, 0, s.l); e = np.hypot(u - q, v).min(1); o[i:i + 20000] = np.where((v < 0).all(1), -e, e)
        return o
    def span(s, y):
        lo = np.full(y.shape, np.inf); hi = -lo; A, B = s.V, s.W
        for a, b in zip(A, B):
            if a[1] == b[1]: continue
            k = (y >= min(a[1], b[1])) & (y <= max(a[1], b[1])); x = a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1])
            lo = np.where(k, np.minimum(lo, x), lo); hi = np.where(k, np.maximum(hi, x), hi)
        return lo, hi, hi > lo
    def breaks(s, x0, x1):
        o = []
        for a, b in zip(s.V, s.W):
            if x0 <= a[0] <= x1: o.append(a[1])
            for x in (x0, x1):
                if (a[0] - x) * (b[0] - x) < 0: o.append(a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]))
        return o + [s.V[:, 1].min(), s.V[:, 1].max()]
    def phi(s, X, inner=False):
        f = np.zeros(len(X)); G = np.zeros((len(X), 2))
        for i in range(0, len(X), 20000):
            D = X[i:i + 20000, None] - s.V[None]; u = (D * s.t).sum(2); d = (D * s.n).sum(2)
            p = -u; q = s.l - u; r1 = np.hypot(p, d); r2 = np.hypot(q, d)          # along-edge from p to q
            same = p * q > 0
            with np.errstate(all='ignore'):
                h1 = 1 / (r1 * (r1 + abs(p))); h2 = 1 / (r2 * (r2 + abs(q)))
                F = np.where(same, d * np.sign(q) * (h1 - h2), (q / r2 - p / r1) / d) / 2
            # d/du of int d/(d^2+s^2)^1.5 ds = -(value at q minus value at p); d/dd by parts, stable off the edge's line
            Fu = -(d / r2 ** 3 - d / r1 ** 3) / 2
            with np.errstate(all='ignore'):
                Ja = (q / r2 - p / r1) / d ** 2
                Jb = np.sign(q) * (h1 - h2)
                J = np.where(same, Jb, Ja)
                # F = d J/2, J = int (d^2+s^2)^-1.5; dF/dd = J/2 - (3/2) d^2 I5; I5 d^2 = (2 J + [s/r^3])/3
                Fd = J / 2 - (2 * J + q / r2 ** 3 - p / r1 ** 3) / 2
            f[i:i + 20000] = F.sum(1); G[i:i + 20000] = Fu @ s.t + Fd @ s.n
        return f, G
    def dist(s, X, inner=False):
        f = np.empty(len(X)); G = np.empty((len(X), 2))
        for i in range(0, len(X), 20000):
            Y = X[i:i + 20000]; D = Y[:, None] - s.V[None]; u = np.clip((D * s.t).sum(2), 0, s.l)
            P = D - u[:, :, None] * s.t; e = np.hypot(P[..., 0], P[..., 1]); j = e.argmin(1); k = np.arange(len(Y))
            f[i:i + 20000] = 1 / e[k, j]; G[i:i + 20000] = -P[k, j] / e[k, j][:, None] ** 3
        return f, G


def ellipse(c, a, b, th, n=192, size=None):
    t = 2 * np.pi * np.arange(n) / n; f = (2 * np.pi / n / np.sin(2 * np.pi / n)) ** .5     # equal area
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return Poly(np.c_[a * f * np.cos(t), b * f * np.sin(t)] @ R.T + c, size or a)


def box(c, a, b, th, size=None):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return Poly(np.array([[-a, -b], [a, -b], [a, b], [-a, b]]) @ R.T + c, size or a)


def tree(bodies, wall, org, n, rho, beta, kappa=0, kmax=24, extra=None):
    """leaves as (level, i, j) on n x n unit cells from org; two-to-one across sides and corners"""
    big = {(0, i, j) for i in range(n) for j in range(n)}; todo = big; leaves = set()
    while todo:
        T = np.array(sorted(todo)); H = .5 ** T[:, 0]; C = org + (T[:, 1:] + .5) * H[:, None]; s = np.zeros(len(T), bool)
        dw = -wall.sdf(C)
        for b in bodies:
            d = b.sdf(C); s |= H > b.size / rho + beta * np.maximum(d - H * .7072, 0)
            if kappa:
                K = 1 / b.size - 1 / wall.a; g = np.maximum(d + dw, 0)
                s |= (d < H) & (dw < H) & (g < (kappa * H) ** 2 * K / 2)
        if extra is not None:
            q = np.min([np.hypot(*(C - v).T) for v in extra[0]], 0); s |= H > extra[1] + beta * np.maximum(q - H * .7072, 0)
        s &= (dw > -H * .7072) & (T[:, 0] < kmax); todo = set()
        for t, q in zip(map(tuple, T), s):
            if q: k, i, j = t; todo |= {(k + 1, 2 * i + a, 2 * j + c) for a in (0, 1) for c in (0, 1)}
            else: leaves.add(t)
    ch = sorted(leaves, reverse=True)
    while ch:
        new = []
        for k, i, j in ch:
            if (k, i, j) not in leaves: continue
            for a in (-1, 0, 1):
                for c in (-1, 0, 1):
                    I, J = i + a, j + c
                    if k < 2 or not (0 <= I < n << k and 0 <= J < n << k): continue
                    for m in range(k - 2, -1, -1):
                        q = (m, I >> (k - m), J >> (k - m))
                        if q in leaves:
                            leaves.remove(q); new += [(m + 1, 2 * q[1] + e, 2 * q[2] + f) for e in (0, 1) for f in (0, 1)]
                            leaves |= set(new[-4:]); break
        ch = sorted(new, reverse=True) + ([x for x in ch if x in leaves] if new else [])
    return sorted(leaves)


def gauss(n): x, w = np.polynomial.legendre.leggauss(n); return (x + 1) / 2, w / 2


def points(L, org, bodies, wall, nq):
    """points, weights, leaf index, over the fluid in each leaf"""
    g, wg = gauss(nq); s = g; # ends clustered: y = s^2(3-2s)
    e, we = s * s * (3 - 2 * s), wg * 6 * s * (1 - s)
    H = .5 ** L[:, 0]; X0 = org + L[:, 1:] * H[:, None]; C = X0 + H[:, None] / 2; r = H * .70711
    sd = np.min([b.sdf(C) for b in bodies] + [-wall.sdf(C)], axis=0); full = sd > r * 1.0001; dry = sd < -r * 1.0001
    X, W, I = [], [], []
    gx, gy = np.meshgrid(g, g, indexing='ij'); ww = np.outer(wg, wg).ravel(); k = np.flatnonzero(full)
    X.append((X0[k, None] + H[k, None, None] * np.c_[gx.ravel(), gy.ravel()][None]).reshape(-1, 2)); W.append((H[k, None] ** 2 * ww).ravel()); I.append(np.repeat(k, nq * nq))
    for i in np.flatnonzero(~full & ~dry):
        x0, y0 = X0[i]; h = H[i]; br = [y0, y0 + h]
        for b in bodies + [wall]: br += [y for y in b.breaks(x0, x0 + h) if y0 < y < y0 + h]
        br = np.unique(br); br = br[np.r_[True, np.diff(br) > 1e-14 * h]]
        y = (br[:-1, None] + np.diff(br)[:, None] * e).ravel(); wy = (np.diff(br)[:, None] * we).ravel()
        l, u, ok = wall.span(y); iv = [(np.maximum(l, x0), np.where(ok, np.minimum(u, x0 + h), x0))]
        for b in bodies:
            l, u, ok = b.span(y); l = np.where(ok, l, np.inf); u = np.where(ok, u, np.inf)
            iv = [z for p, q in iv for z in ((p, np.minimum(q, l)), (np.maximum(p, u), q))]
        for p, q in iv:
            k = q - p > 1e-15 * h
            if not k.any(): continue
            x = p[k, None] + (q - p)[k, None] * e; X.append(np.c_[x.ravel(), np.repeat(y[k], nq)]); W.append(((q - p)[k, None] * we * wy[k, None]).ravel()); I.append(np.full(x.size, i))
    return np.concatenate(X), np.concatenate(W), np.concatenate(I)


def q2(t):
    return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], 1), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], 1)


def leafsize(leaves, S, how='min'):
    """corner values of the continuous leaf size: smallest leaf at the corner; a hanging corner takes the mean of the coarser side's ends"""
    v = {}; hang = {}
    for k, i, j in leaves:
        s = S >> k
        for a in (0, 1):
            for b in (0, 1):
                q = ((i + a) * s, (j + b) * s); v[q] = (max if how == 'max' else min)(v.get(q, .5 ** k), .5 ** k)
    for k, i, j in leaves:
        s = S >> k
        for a, b, p, q in ((1, 0, (0, 0), (2, 0)), (1, 2, (0, 2), (2, 2)), (0, 1, (0, 0), (0, 2)), (2, 1, (2, 0), (2, 2))):
            m = (2 * i + a) * s // 2, (2 * j + b) * s // 2
            if m in v: hang[m] = tuple(((2 * i + c) * s // 2, (2 * j + d) * s // 2) for c, d in (p, q))
    def val(q):
        if q in hang: r = hang.pop(q); v[q] = .5 * (val(r[0]) + val(r[1]))
        return v[q]
    for q in list(hang): val(q)
    return v


def solve(bodies, wall, leaves, org, n, Lw='h', Ll=None, share='own', kind='form', nq=8, modes=('x', 'y', 'spin', 'swell'), info=None, own=None):
    """own: a radius for each body, put in series with the leaf size. Lw: length in the weight, Ll: in the lift ('h', 'leaf' or a number). Returns the matrix of dissipation between unit motions."""
    Ll = Lw if Ll is None else Ll
    L = np.array(leaves); km = L[:, 0].max() + 1; S = 1 << km; H = .5 ** L[:, 0]; X0 = org + L[:, 1:] * H[:, None]
    X, W, I = points(L, org, bodies, wall, nq); T = (X - X0[I]) / H[I, None]; nb = len(bodies)
    fs = [b.phi(X) if kind == 'form' else b.dist(X) for b in bodies]; fs.append(wall.phi(X, True) if kind == 'form' else wall.dist(X, True))
    Ph = sum(f for f, _ in fs); dPh = sum(g for _, g in fs)
    def length(k):
        if not str(k).startswith('leaf'): c = 1. if k == 'h' else float(k); return np.full(len(X), c), np.zeros((len(X), 2))
        f = str(k)[4:]; v = leafsize(leaves, S, f); c = np.array([[v[((i + a) * (S >> k), (j + b) * (S >> k))] for a in (0, 1) for b in (0, 1)] for k, i, j in leaves])[I] * (float(f[1:]) if f[:1] == '*' else 1)
        x, y = T.T; B = np.stack([(1 - x) * (1 - y), (1 - x) * y, x * (1 - y), x * y], 1)
        return (B * c).sum(1), np.stack([(np.stack([y - 1, -y, 1 - y, y], 1) * c).sum(1), (np.stack([x - 1, 1 - x, -x, x], 1) * c).sum(1)], 1) / H[I, None]
    if own is not None:
        l0, dl0 = length(Lw)
        for b in range(nb):
            q = 1 / (1 + l0 / own[b]); fs[b] = (fs[b][0] * q, fs[b][1] * q[:, None] - (fs[b][0] * q * q / own[b])[:, None] * dl0)
        Ph = sum(f for f, _ in fs); dPh = sum(g for _, g in fs)
    lw, dlw = length(Lw); w = 1 / (1 + lw * Ph); dw = -(w * w)[:, None] * (dlw * Ph[:, None] + lw[:, None] * dPh)
    if share == 'own':
        ll, dll = length(Ll); wl = 1 / (1 + ll * Ph); dwl = -(wl * wl)[:, None] * (dll * Ph[:, None] + ll[:, None] * dPh)
        sh = [(ll * f * wl, (dll * f[:, None] + ll[:, None] * g) * wl[:, None] + (ll * f)[:, None] * dwl) for f, g in fs]
    else: sh = [(f / Ph, g / Ph[:, None] - (f / Ph ** 2)[:, None] * dPh) for f, g in fs]
    # functions
    ax, bx = q2(T[:, 0]); ay, by = q2(T[:, 1]); h1 = 1 / H[I]
    N = np.einsum('pi,pj->pij', ax, ay).reshape(-1, 9); Nx = np.einsum('pi,pj->pij', bx, ay).reshape(-1, 9) * h1[:, None]; Ny = np.einsum('pi,pj->pij', ax, by).reshape(-1, 9) * h1[:, None]
    F = [Nx * w[:, None] + N * dw[:, :1], Ny * w[:, None] + N * dw[:, 1:]]
    # node numbers with hanging mid nodes
    key = {}; rows, cols, vals = [], [], []; fine = {}
    lv = set(leaves); num = lambda q: key.setdefault(q, len(key))
    for e, (k, i, j) in enumerate(leaves):
        s = S >> (k + 1)
        for a in range(3):
            for b in range(3):
                p = ((2 * i + a) * s, (2 * j + b) * s); r = 3 * a + b + 9 * e; par = None
                if k and (a == 1) != (b == 1):
                    di, dj = (0, b - 1) if a == 1 else (a - 1, 0); q = (k - 1, (i + di) >> 1, (j + dj) >> 1)
                    if q in lv and (q[1], q[2]) != (i >> 1, j >> 1): par = q
                if par is None: rows.append(r); cols.append(num(p)); vals.append(1.)
                else:
                    t = i % 2 if a == 1 else j % 2; c = (3 / 8, 3 / 4, -1 / 8); c = c[::-1] if t else c
                    for m in range(3):
                        g = ((2 * (i >> 1) + m) * 2 * s, p[1]) if a == 1 else (p[0], (2 * (j >> 1) + m) * 2 * s)
                        rows.append(r); cols.append(num(g)); vals.append(c[m])
    Nn = len(key); P = sp.csr_matrix((vals, (rows, cols)), (9 * len(L), Nn))
    # lifts of the unit motions
    names, U, dU = [], [], []
    for b in range(nb):
        s, ds = sh[b]; d = X - bodies[b].c; o = np.zeros(len(X))
        fld = dict(x=(o + 1, o, 0, 0, 0, 0), y=(o, o + 1, 0, 0, 0, 0), spin=(-d[:, 1], d[:, 0], 0, -1, 1, 0), swell=(d[:, 0], d[:, 1], 1, 0, 0, 1))
        for m in modes:
            u, v, ux, uy, vx, vy = fld[m]; names.append(m + str(b)); G = [s * ux + u * ds[:, 0], s * uy + u * ds[:, 1], s * vx + v * ds[:, 0], s * vy + v * ds[:, 1]]
            if m == 'swell':      # the outer circle lets the same volume out
                al = (bodies[b].a / wall.a) ** 2 if isinstance(bodies[b], Disc) else 0; s2, d2 = sh[-1]; z = (X - wall.c) * al
                G = [G[0] + al * s2 + z[:, 0] * d2[:, 0], G[1] + z[:, 0] * d2[:, 1], G[2] + z[:, 1] * d2[:, 0], G[3] + al * s2 + z[:, 1] * d2[:, 1]]
            dU.append(np.stack(G))
    dU = np.array(dU)                      # mode, (ux,uy,vx,vy), point
    ne = len(L); order = np.argsort(I, kind='stable'); st = np.searchsorted(I[order], np.arange(ne + 1))
    A = np.zeros((ne, 18, 18)); B = np.zeros((ne, 3, 18)); f = np.zeros((ne, 18, len(dU))); gq = np.zeros((ne, 3, len(dU))); E0 = np.zeros((len(dU),) * 2); wet = np.diff(st) > 0
    for e in np.flatnonzero(wet):
        k = order[st[e]:st[e + 1]]; om = W[k]; z = np.zeros((len(k), 9)); a, b = F[0][k], F[1][k]
        D = np.stack([np.c_[a, z], np.c_[z, b], np.c_[b, a] * .5 ** .5]); D2 = D * om[None, :, None] * 2
        A[e] = np.einsum('cpi,cpj->ij', D2, D, optimize=True)
        g = dU[:, :, k]; G = np.stack([g[:, 0], g[:, 3], (g[:, 1] + g[:, 2]) * .5 ** .5]); f[e] = np.einsum('cpi,cmp->im', D2, G, optimize=True); E0 += np.einsum('cmp,cnp,p->mn', G, G, 2 * om, optimize=True)
        t = T[k]; V = np.c_[np.ones(len(k)), t]; q, r = np.linalg.qr(V * om[:, None] ** .5); q *= om[:, None] ** .5
        B[e] = q.T @ np.c_[a, b]; gq[e] = q.T @ (g[:, 0] + g[:, 3]).T
    P2 = sp.bmat([[P, None], [None, P]]).tocsr(); idx = (np.arange(ne)[:, None] * 9 + np.arange(9)); idx = np.c_[idx, idx + 9 * ne]
    Ag = sp.csr_matrix((A.ravel(), (np.repeat(idx, 18, 1).ravel(), np.tile(idx, (1, 18)).ravel())), (18 * ne, 18 * ne)); Ag = (P2.T @ Ag @ P2).tocsr()
    we = np.flatnonzero(wet); ri = np.arange(3 * len(we)).reshape(-1, 3); Bg = sp.csr_matrix((B[we].ravel(), (np.repeat(ri, 18, 1).ravel(), np.tile(idx[we], (1, 3)).ravel())), (3 * len(we), 18 * ne)) @ P2
    ff = np.zeros((18 * ne, len(dU))); ff[idx.ravel()] = f.reshape(-1, len(dU)); ff = P2.T @ ff; gg = gq[we].reshape(-1, len(dU))
    d = Ag.diagonal(); act = np.flatnonzero(d > 1e-26 * d.max()); s = 1 / np.sqrt(d[act]); Q = sp.diags(s); Aa = Q @ Ag[act][:, act] @ Q; Ba = Bg[:, act] @ Q; fa = s[:, None] * ff[act]
    eps = 1e-11; K = sp.bmat([[Aa + 1e-14 * sp.eye(len(act)), Ba.T], [Ba, -eps * sp.eye(Ba.shape[0])]]).tocsc(); lu = sla.splu(K); K0 = sp.bmat([[Aa, Ba.T], [Ba, None]]).tocsr(); rhs = -np.r_[fa, gg]
    x = lu.solve(rhs)
    for _ in range(6): x += lu.solve(rhs - K0 @ x)
    res = np.linalg.norm(rhs - K0 @ x, axis=0) / np.linalg.norm(rhs, axis=0); y = x[:len(act)]
    R = E0 + y.T @ fa + fa.T @ y + y.T @ (Aa @ y)
    if info is not None: info.update(leaves=int(wet.sum()), all=ne, unknowns=len(act), rows=Ba.shape[0], res=float(res.max()), vol=float(W.sum()), points=len(W), kmax=int(L[:, 0].max()))
    return names, R
