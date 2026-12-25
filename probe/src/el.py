"""Plane solid elements for one convex law in stretch and volume, places X + e y, e = root(softness). Every element is a list of points: nodes, gradients, weight. Kinds:
T3 three nodes, volume number averaged at the nodes; T6 six nodes (3 or 6 points), volume number averaged at the corners; T6c the same averaged over the triangle; E3 three nodes, gradient averaged over the pair of triangles at each edge; Q9 nine-node quads, volume number at corners;
T6p six nodes, no averaging (area ratio at the 3 points); T7 six nodes and a bubble, 6 points or 7 (corners, middles, centre), volume number the best straight-line fit in each triangle; Q9d the same for the nine-node quad.
Energy G/2 (|F|^2 - 2 - 2 ln J) + K (Jb - 1 - ln Jb), a tenth of G taken from K and put on the same barrier at the points. (The mean slopes are those of an earlier code of ours.)"""
import numpy as np, scipy.sparse as sp
def g1(z):                                                # ln(1 + z) / z
    with np.errstate(all='ignore'): return np.where(z == 0, 1., np.log1p(z) / np.where(z == 0, 1., z))
def g2(z):                                                # (z - ln(1 + z)) / z^2
    ser = .5 - z / 3 + z * z / 4 - z ** 3 / 5 + z ** 4 / 6 - z ** 5 / 7 + z ** 6 / 8
    with np.errstate(all='ignore'): return np.where(abs(z) < 3e-3, ser, (z - np.log1p(z)) / np.where(z == 0, 1., z) ** 2)
GT, GW = np.polynomial.legendre.leggauss(8); GT, GW = (GT + 1) / 2, GW / 2
def rot(r): return np.stack([-r[:, 1], r[:, 0]], 1)
def tri_rule(n):
    if n == 1: return np.array([[1 / 3, 1 / 3]]), np.array([1.])
    if n == 3: return np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]]), np.ones(3) / 3
    if n == 7: return np.array([[0, 0], [1, 0], [0, 1], [.5, 0], [.5, .5], [0, .5], [1 / 3, 1 / 3]]), np.array([1 / 20] * 3 + [2 / 15] * 3 + [9 / 20])          # third degree, corners and middles included
    if n == 16: z, w = np.polynomial.legendre.leggauss(4); z, w = (z + 1) / 2, w / 2; a, b = np.repeat(z, 4), np.tile(z, 4); return np.stack([a, b * (1 - a)], 1), 2 * np.repeat(w, 4) * np.tile(w, 4) * (1 - a)          # sixth degree, for the mass
    if n == 45: m = 8; q = np.array([[i / m, j / m] for i in range(m + 1) for j in range(m + 1 - i)]); return q, np.ones(45) / 45
    a, b = .445948490915965, .091576213509771; return np.array([[a, a], [1 - 2 * a, a], [a, 1 - 2 * a], [b, b], [1 - 2 * b, b], [b, 1 - 2 * b]]), np.array([.223381589678011] * 3 + [.109951743655322] * 3)
def shape(kind, p):
    x, y = p.T; o, z = np.ones_like(x), 0 * x
    if kind == 3: return np.stack([1 - x - y, x, y], 1), np.stack([np.stack([-o, -o], 1), np.stack([o, z], 1), np.stack([z, o], 1)], 1)
    if kind == 6:
        l = 1 - x - y; N = np.stack([l * (2 * l - 1), x * (2 * x - 1), y * (2 * y - 1), 4 * l * x, 4 * x * y, 4 * y * l], 1)          # middles: 01, 12, 20
        return N, np.stack([np.stack([1 - 4 * l, 1 - 4 * l], 1), np.stack([4 * x - 1, z], 1), np.stack([z, 4 * y - 1], 1), np.stack([4 * (l - x), -4 * x], 1), np.stack([4 * y, 4 * x], 1), np.stack([-4 * y, 4 * (l - y)], 1)], 1)
    if kind == 7: N, D = shape(6, p); l = 1 - x - y; b = 27 * l * x * y; db = 27 * np.stack([y * (l - x), x * (l - y)], 1); m = np.array([-1, -1, -1, 4, 4, 4]) / 9; return np.c_[N - b[:, None] * m, b], np.concatenate([D - db[:, None] * m[None, :, None], db[:, None]], 1)
    f = lambda t: (np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], 1), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], 1)); a, da = f(x); b, db = f(y); return np.einsum('qi,qj->qij', a, b).reshape(len(x), 9), np.stack([np.einsum('qi,qj->qij', da, b).reshape(-1, 9), np.einsum('qi,qj->qij', a, db).reshape(-1, 9)], 2)
def middles(X, T, curve=None):
    "six-node triangles from three-node ones; curve(edge middles on the rim) puts them on the true outline"
    E = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1); u, i, c = np.unique(E, axis=0, return_inverse=True, return_counts=True); i = i.ravel(); m = X[u].mean(1)
    if curve: m[c == 1] = curve(m[c == 1])
    return np.concatenate([X, m]), np.c_[T, len(X) + i.reshape(-1, 3)]
def six(X, T, kind, curve=None):
    if kind[:2] not in ('T6', 'T7'): return X, T
    X, T = middles(X, T, curve)
    if kind[:2] == 'T7': m = shape(6, np.array([[1 / 3, 1 / 3]]))[0][0]; T = np.c_[T, len(X) + np.arange(len(T))]; X = np.concatenate([X, np.einsum('a,cak->ck', m, X[T[:, :6]])])
    return X, T
def strip(L, t, nx, ny, kind, jit=0., seed=0):
    "L long, t thick, nx by ny squares, each two triangles, diagonals alternating (jit: inner corners moved by this share of a square)"
    if kind[:2] == 'Q9':
        gx, gy = np.meshgrid(np.linspace(-L / 2, L / 2, 2 * nx + 1), np.linspace(-t / 2, t / 2, 2 * ny + 1), indexing='ij'); X = np.stack([gx.ravel(), gy.ravel()], 1); m = 2 * ny + 1; o = np.array([i * m + j for i in range(3) for j in range(3)]); return X, np.concatenate([(2 * i * m + 2 * j + o)[None] for i in range(nx) for j in range(ny)])
    gx, gy = np.meshgrid(np.linspace(-L / 2, L / 2, nx + 1), np.linspace(-t / 2, t / 2, ny + 1), indexing='ij'); X = np.stack([gx.ravel(), gy.ravel()], 1); m = ny + 1
    if jit: r = np.random.default_rng(seed).uniform(-1, 1, X.shape) * jit * np.array([L / nx, t / ny]); r[(abs(abs(X[:, 0]) - L / 2) < 1e-12)] = 0; r[abs(abs(X[:, 1]) - t / 2) < 1e-12, 1] = 0; X = X + r
    T = []
    for i in range(nx):
        for j in range(ny): a, b, c, d = i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1; T += [[a, b, c], [a, c, d]] if (i + j) % 2 else [[a, b, d], [b, c, d]]
    T = np.array(T); return six(X, T, kind)
def disc(R, H, kind):
    from scipy.spatial import Delaunay
    P = [np.zeros((1, 2))]; nr = max(1, int(round(R / H)))
    for k in range(1, nr + 1): r = R * k / nr; n = max(6, int(round(2 * np.pi * r / H))); th = 2 * np.pi * (np.arange(n) + .37 * k) / n; P.append(r * np.stack([np.cos(th), np.sin(th)], 1))
    X = np.concatenate(P); T = Delaunay(X).simplices; p = X[T]; a = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]); T[a < 0] = T[a < 0][:, ::-1]; T = T[abs(a) > 1e-9 * R * R]
    return six(X, T, kind, lambda m: R * m / np.hypot(*m.T)[:, None])
class Solid:
    def __init__(s, X, T, kind, rho=1., G=1., lam=1.5, soft=1., el=.1, nq=0):
        N = s.N = len(X); s.kind, s.e = kind, np.sqrt(soft); s.T = T; n = T.shape[1]; nc = 4 if n == 9 else 3
        def points(rule):
            p, w = rule; Sh, D = shape(n, p); F = np.einsum('cai,qaj->cqij', X[T], D); a = np.linalg.det(F); assert a.min() > 0, 'mesh'; W = a * w * (1. if n == 9 else .5); g = np.einsum('qaj,cqji->cqai', D, np.linalg.inv(F)); return Sh, W, g, p
        gl = np.polynomial.legendre.leggauss(3); z = (gl[0] + 1) / 2; q9 = (np.stack([np.repeat(z, 3), np.tile(z, 3)], 1), np.outer(gl[1], gl[1]).ravel() / 4)
        Sh, W, g, p = points(q9 if n == 9 else tri_rule(16 if n == 7 else 6)); m = np.einsum('cq,qa,qb->cab', W, Sh, Sh) * rho; s.M1 = sp.csr_matrix((m.ravel(), (np.repeat(T, n, 1).ravel(), np.tile(T, n).ravel())), (N, N))
        if n < 9: Sh, W, g, p = points(tri_rule(nq or {3: 1, 6: 3, 7: 6}[n]))
        nt, q = W.shape; cv = T[:, [0, 2, 6, 8]] if n == 9 else T[:, :3]; hat = np.stack([(1 - p[:, 0]) * (1 - p[:, 1]), (1 - p[:, 0]) * p[:, 1], p[:, 0] * (1 - p[:, 1]), p[:, 0] * p[:, 1]], 1) if n == 9 else np.stack([1 - p.sum(1), p[:, 0], p[:, 1]], 1)
        s.Ta, s.Aa, s.ga = np.repeat(T, q, 0), W.ravel(), g.reshape(-1, n, 2); ne = nt * q; I = np.repeat(cv, q, 0); V = s.Aa[:, None] * np.tile(hat, (nt, 1))
        fit = None
        if kind == 'T6p': I, V = np.arange(ne)[:, None], s.Aa[:, None]
        if kind in ('T7', 'Q9d'):          # values of the best linear fit at three points of equal weight
            c = p - (.5 if n == 9 else 1 / 3); th = 2 * np.pi * np.arange(3) / 3; w0 = (W / W.sum(1)[:, None])[0]; V2 = np.linalg.cholesky(np.einsum('q,qa,qb->ab', w0, c, c)); ph = c @ np.linalg.inv(V2).T; fit = w0[None] * (1 + np.sqrt(2) * (np.cos(th)[:, None] * ph[:, 0] + np.sin(th)[:, None] * ph[:, 1]))
        if kind == 'T6c': I, V = np.repeat(np.arange(nt), q)[:, None], s.Aa[:, None]
        if kind == 'E3':
            E = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1); u, i = np.unique(E, axis=0, return_inverse=True); i = i.ravel(); o = T[:, [2, 0, 1]].ravel(); c = np.repeat(np.arange(nt), 3); A = W[:, 0]; ne = len(u); s.Aa = np.bincount(i, A[c] / 3, ne)
            D = [sp.csr_matrix(((g[c, 0, :, k] * (A[c] / 3)[:, None]).ravel(), (np.repeat(i, 3), T[c].ravel())), (ne, N)) for k in (0, 1)]; Ta = np.c_[u, u]; first = np.full(ne, -1)
            for a, b in zip(i, o):
                if first[a] < 0: first[a] = b; Ta[a, 2] = b
                else: Ta[a, 3] = b
            G_ = np.stack([np.stack([np.asarray(D[k][np.arange(ne), Ta[:, a]]).ravel() for k in (0, 1)], 1) for a in range(4)], 1) / s.Aa[:, None, None]; one = np.bincount(i, minlength=ne) == 1; G_[one, 3] = 0; s.Ta, s.ga = Ta, G_; I, V = u, np.stack([s.Aa / 2] * 2, 1)
        k_, i_ = np.unique(I, return_inverse=True); i_ = i_.reshape(I.shape); s.An = np.bincount(i_.ravel(), V.ravel(), len(k_)); s.Pn = sp.csr_matrix((V.ravel() / s.An[i_.ravel()], (i_.ravel(), np.repeat(np.arange(ne), I.shape[1]))), (len(k_), ne))
        if fit is not None: s.An = np.repeat(W.sum(1) / 3, 3); s.Pn = sp.block_diag([fit] * nt).tocsr()
        w = s.w = np.asarray(s.M1.sum(1)).ravel(); s.mass = w.sum(); s.X = X - w @ X / s.mass; s.M = sp.kron(s.M1, np.eye(2)).tocsr(); s.G = G; s.K1 = el * G; s.lam = lam - s.K1; s.rho = rho; s.d = s.Ta.shape[1]; s.dof = np.stack([2 * s.Ta, 2 * s.Ta + 1], 2).reshape(ne, -1); s.I, s.J = np.repeat(s.dof, 2 * s.d, 1).ravel(), np.tile(s.dof, 2 * s.d).ravel(); s.size = 2 * np.sqrt((s.X ** 2).sum(1).max())
        if n != 3: s.pc = tri_rule(45)[0] if n < 9 else np.stack([np.repeat([0, .5, 1], 3), np.tile([0, .5, 1], 3)], 1); D = shape(n, s.pc)[1]; F = np.einsum('cai,qaj->cqij', X[T], D); s.gc = np.einsum('qaj,cqji->cqai', D, np.linalg.inv(F))
        else: s.gc = g
    def r(s, y): return s.X + s.e * y.reshape(-1, 2)
    def H(s, y): return np.einsum('tai,taj->tij', y.reshape(-1, 2)[s.Ta], s.ga)
    def jj(s, H): return H[..., 0, 0] + H[..., 1, 1] + s.e * (H[..., 0, 0] * H[..., 1, 1] - H[..., 0, 1] * H[..., 1, 0])
    def st(s, H): return H + H.transpose(0, 2, 1) + s.e * np.einsum('tki,tkj->tij', H, H)
    def cof(s, H): c = -s.e * H.transpose(0, 2, 1); t = 1 + s.e * (H[:, 0, 0] + H[:, 1, 1]); c[:, 0, 0] += t; c[:, 1, 1] += t; return c
    def jmin(s, y): j = s.jj(s.H(y)); return float(1 + s.e * min(j.min(), (s.Pn @ j).min()))
    def jall(s, y): return float(1 + s.e * s.jj(np.einsum('cai,cqaj->cqij', y.reshape(-1, 2)[s.T], s.gc)).min())          # least area ratio also at corners and middles
    def energy(s, y):
        H = s.H(y); A = s.st(H); j = s.jj(H); e = s.e; jb = s.Pn @ j
        if min((1 + e * j).min(), (1 + e * jb).min()) <= 0: return np.inf
        t = A[:, 0, 0] + A[:, 1, 1]; d = np.hypot(A[:, 0, 0] - A[:, 1, 1], 2 * A[:, 0, 1]); l = np.stack([t + d, t - d], 1) / 2; W = s.G * (l * l * g2(e * l)).sum(1) / 2 + s.K1 * j * j * g2(e * j); return float(s.Aa @ W + s.lam * s.An @ (jb * jb * g2(e * jb)))
    def bar(s, j0, j1, two):
        e = s.e
        if not two: return j1 / (1 + e * j1), 1 / (1 + e * j1) ** 2
        x = e * (j1 - j0) / (1 + e * j0); return (j0 * g1(x) + (j1 - j0) * g2(x)) / (1 + e * j0), .5 / ((1 + e * j0) * (1 + e * j1))
    def share(s, dt): return dt / (dt + s.size * s.e * np.sqrt(s.rho / s.G))          # the earlier form's share of the end slope
    def factor(s, y):
        "root of the curvature of the law at y: symmetric inverse root of the stretch, and 1 / J at the points and for the volume numbers"
        H = s.H(y); A = s.st(H); j = s.jj(H); C = np.eye(2) + s.e * A; q = np.sqrt(np.linalg.det(C)); t = np.sqrt(C[:, 0, 0] + C[:, 1, 1] + 2 * q); R = (C + q[:, None, None] * np.eye(2)) / t[:, None, None]; return np.linalg.inv(R), 1 / (1 + s.e * j), 1 / (1 + s.e * (s.Pn @ j))
    def change(s, y0, y1, F):
        H0, H1 = s.H(y0), s.H(y1); X, a, b = F; dj = s.jj(H1) - s.jj(H0); return np.sqrt(s.G / 2) * X @ (s.st(H1) - s.st(H0)) @ X, np.sqrt(s.K1) * a * dj, np.sqrt(s.lam) * b * (s.Pn @ dj)
    def store(s, P): return .5 * float(s.Aa @ ((P[0] ** 2).sum((1, 2)) + P[1] ** 2) + s.An @ P[2] ** 2)
    def zero(s): return np.zeros((len(s.Aa), 2, 2)), np.zeros(len(s.Aa)), np.zeros(len(s.An))
    def force(s, y0, y1, parts, mat=True, filt=None, geo=False):
        """parts: ((two, weight), ...) mean slope (two 1) or end slope (two 0); filt = (g, F, P): plus g x root curvature x (change - P). Returns nodal force and a symmetric matrix that is not negative (geo: the exact second derivative for y0 = y1 instead)"""
        n2 = 2 * s.N; H0, H1 = s.H(y0), s.H(y1); e = s.e; I = np.eye(2); A0, A1 = s.st(H0), s.st(H1); j0, j1 = s.jj(H0), s.jj(H1); Hm = (H0 + H1) / 2; Gm = I + e * Hm; c = s.cof(Hm); nt = len(s.Ta); S, D4, q, h, qn, hn = 0., 0., 0., 0., 0., 0.
        for two, wt in parts:
            if not wt: continue
            if two:
                C0 = I + e * A0; a = np.sqrt(C0[:, 0, 0]); b = C0[:, 1, 0] / a; d = np.sqrt(np.maximum(C0[:, 1, 1] - b * b, 1e-300)); U = np.zeros_like(C0); U[:, 0, 0] = 1 / a; U[:, 1, 0] = -b / a / d; U[:, 1, 1] = 1 / d
                D = e * (A1 - A0); X = U @ D @ U.transpose(0, 2, 1); x, V = np.linalg.eigh(.5 * (X + X.transpose(0, 2, 1))); x = np.maximum(x, -1 + 1e-14); P = U.transpose(0, 2, 1) @ V; PT = P.transpose(0, 2, 1); S_ = (P * g1(x)[:, None, :]) @ PT @ A0 + (P * g2(x)[:, None, :]) @ PT @ (A1 - A0); z = 1 / (1 + GT * x[..., None]); w = np.einsum('t,nit,njt->nij', GT * GW, z, z); D_ = np.einsum('nia,nka,njb,nlb,nab->nijkl', P, P, P, P, w, optimize=True)
            else: Ci = np.linalg.inv(I + e * A1); S_ = Ci @ A1; D_ = np.einsum('tik,tjl->tijkl', Ci, Ci)
            S = S + wt * s.G / 4 * (S_ + S_.transpose(0, 2, 1)); D4 = D4 + wt * s.G / 2 * D_; a, b = s.bar(j0, j1, two); q = q + wt * s.K1 * a; h = h + wt * s.K1 * b; a, b = s.bar(s.Pn @ j0, s.Pn @ j1, two); qn = qn + wt * s.lam * a; hn = hn + wt * s.lam * b
        if filt:
            g, F, P0 = filt; X, a, b = F; dj = j1 - j0; Z = np.sqrt(s.G / 2) * X @ (A1 - A0) @ X; S = S + g * np.sqrt(s.G / 2) * X @ (Z - P0[0]) @ X; Ci = X @ X; D4 = D4 + g * s.G / 2 * np.einsum('tik,tjl->tijkl', Ci, Ci); r = np.sqrt(s.K1) * a; q = q + g * r * (r * dj - P0[1]); h = h + g * r * r; r = np.sqrt(s.lam) * b; qn = qn + g * r * (r * (s.Pn @ dj) - P0[2]); hn = hn + g * r * r
        q = q + s.Pn.T @ (s.An * qn) / s.Aa; P = 2 * Gm @ S + q[:, None, None] * c; f = np.bincount(s.dof.ravel(), np.einsum('t,tij,taj->tai', s.Aa, P, s.ga).ravel(), n2)
        if not mat: return f, None
        k = 2 * s.d; B = np.einsum('tki,taj->tijak', Gm, s.ga); B = (B + B.transpose(0, 2, 1, 3, 4)).reshape(nt, 4, k); D4 = D4.reshape(nt, 4, 4) * s.Aa[:, None, None]; K = B.transpose(0, 2, 1) @ (.5 * (D4 + D4.transpose(0, 2, 1))) @ B; cg = np.einsum('tij,taj->tai', c, s.ga).reshape(-1, k); K = K + (s.Aa * h)[:, None, None] * cg[:, :, None] * cg[:, None, :]
        if geo:
            gg = 2 * e * np.einsum('t,tij,tai,tbj->tab', s.Aa, S, s.ga, s.ga); K[:, 0::2, 0::2] += gg; K[:, 1::2, 1::2] += gg; x = (s.Aa * q * e)[:, None, None] * (s.ga[:, :, None, 0] * s.ga[:, None, :, 1] - s.ga[:, :, None, 1] * s.ga[:, None, :, 0]); K[:, 0::2, 1::2] += x; K[:, 1::2, 0::2] += x.transpose(0, 2, 1)
        L = s.Pn @ sp.csr_matrix((cg.ravel(), (np.repeat(np.arange(nt), k), s.dof.ravel())), (nt, n2)); return f, sp.csr_matrix((K.ravel(), (s.I, s.J)), (n2, n2)) + L.T @ sp.diags(s.An * hn) @ L
