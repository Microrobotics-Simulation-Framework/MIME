"""A soft block in water, velocity form on a fade of two grids. Quadratic velocity, continuous bilinear pressure (one set in the block, one in the coat, both with nodes on the skin), room grid of square cells.
The body's grid (straight graded lines in rest coordinates) moves: in the block its nodes are the matter's own places; in the coat a node = best straight map of the block + (offset of the nearest skin node) x (straight fall to 0 over the coat's depth).
Step: stage 1 moving and carrying (skew, own volume rows at both ends), stage 2 a middle part (1-e) dt and a part e dt with inertia backward and a loss on the stretching speed only.
python vso.py CASE OUT cell=.4 dt=.05 [h0=.03 g=.6 coat=.5 e=.25 Gx=1 fault=none|onep|guess|share G= T= gp=4]"""
import sys, json, time, resource, numpy as np, scipy.sparse as sp, scipy.sparse.linalg
from two import split, fill, smooth, grade, GX
import pypardiso
DBG = 0; I2 = np.eye(2); rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); S_ = np.array([[1., .2], [0., 1.]])
CASE = dict(release=dict(G=1000., th=0., F0=S_, T=2.), dense=dict(G=1000., th=.3, F0=I2, T=1., f0=250.), stiff=dict(G=1e5, th=.3, F0=I2, T=1., f0=250.),
            hard=dict(G=1e4, th=.3, F0=I2, T=1., f0=2500., rho=1000.), softer=dict(G=100., th=.3, F0=I2, T=1., f0=250.))
C0, PA, PB = np.array([3.87, 3.06]), np.array([1., .3]), np.array([[0, .5], [.5, 0]]); gt = lambda t: np.sin(np.pi * t / .6)**2 if 0 < t < .6 else 0.
def bern(L, x, k):                                   # functions of degree k (Bernstein) on lines L at x: cell, values, slopes
    i = np.clip(np.searchsorted(L, x, 'right') - 1, 0, len(L) - 2); h = L[i + 1] - L[i]; t = (x - L[i]) / h
    if k == 2: return i, np.stack([(1 - t)**2, 2 * t * (1 - t), t * t], 1), np.stack([2 * t - 2, 2 - 4 * t, 2 * t], 1) / h[:, None]
    return i, np.stack([1 - t, t], 1), np.stack([0 * t - 1, 0 * t + 1], 1) / h[:, None]
def tens(Lx, Ly, X, k):                              # tensor functions: numbers, values, two slopes
    i, a, da = bern(Lx, X[:, 0], k); j, b, db = bern(Ly, X[:, 1], k); f = lambda p, q: (p[:, :, None] * q[:, None, :]).reshape(len(X), (k + 1)**2); r = np.arange(k + 1); my = k * (len(Ly) - 1) + 1
    return ((k * i[:, None] + r)[:, :, None] * my + (k * j[:, None] + r)[:, None, :]).reshape(len(X), (k + 1)**2), f(a, b), f(da, b), f(a, db)
def mids(L): return np.sort(np.r_[L, (L[1:] + L[:-1]) / 2])
class Saddle:                                        # [A B'; B -eps Q], rounds take eps out (R9VE2's)
    def __init__(s, A, B, Q, eps=1e-8, parts=1, C=None):
        s.sol = pypardiso.PyPardisoSolver(mtype=11); d = 1 / np.sqrt(A.diagonal()); e = 1 / np.sqrt(Q.diagonal()); D, E = sp.diags(d), sp.diags(e); s.A, s.Q = (D @ A @ D).tocsr(), E @ Q @ E; b = abs(E @ B @ D).max(); s.e = e / b; s.B = (sp.diags(s.e) @ B @ D).tocsr(); s.Bt = s.B.T.tocsr(); s.d, s.nv = d, len(d); q = np.asarray(Q.sum(1)).ravel(); k = np.arange(len(q)) * max(parts, 1) // len(q); s.all = [(k == i, s.e * q * (k == i), q[k == i].sum()) for i in range(parts)]
        s.C = 0 * s.Q if C is None else sp.diags(s.e) @ C @ sp.diags(s.e); s.K = sp.bmat([[s.A, s.Bt], [s.B, -eps * s.Q - s.C]], 'csr'); s.K.sort_indices(); s.sol.factorize(s.K)
    def __call__(s, f, g=0., tol=1e-11, most=30):
        z = np.zeros(s.nv + len(s.e)); F = f * s.d; h = []
        for i in range(most):
            u, p = z[:s.nv], z[s.nv:]; r = g * s.e - s.B @ u + s.C @ p
            for k, a, b in s.all: r = r - a * ((r / s.e)[k].sum() / b)      # an even pressure does no work in a closed room: its row is no condition
            c = s.sol.solve(s.K, np.r_[F - s.A @ u - s.Bt @ p, r]); z += c; h.append(np.linalg.norm(c[:s.nv]) / max(np.linalg.norm(z[:s.nv]), 1e-300))
            if h[-1] < tol or (i > 2 and h[-1] > .5 * h[-2] and h[-1] < 1e-8): break
        s.rounds, s.last, s.h = i + 1, h[-1], h; print(np.array2string(np.array(h), precision=1)) if DBG else 0; s.sol.free_memory(everything=True); return z[:s.nv] * s.d, z[s.nv:] * s.e
class Soft:
    def __init__(s, cell=.4, h0=.03, g=.6, coat=.5, band=2., L=(8, 6), rho=100., nu=1., gp=4, box=(2., 1.6), onep=False, plain=0):
        s.plain = plain; s.H, s.L, s.rho, s.nu, s.gp = cell, L, rho, nu, int(gp); s.xl, s.yl = [np.linspace(0, l, round(l / cell) + 1) for l in L]; s.box = a = np.array(box) / 2; s.Bw = band * cell; s.b0 = a + coat; s.R1 = s.b0 + s.Bw; e = 1e-9
        def axis(h): i = h - grade(h, h0, g, cell, 1.); o = h + grade(coat, h0, g, cell, 1.); m = max(round(band), 1); u = np.r_[o, o[-1] + s.Bw * np.arange(1, m + 1) / m]; p = np.r_[i[::-1][1:-1], u]; return np.r_[-p[::-1], 0, p]
        s.lx, s.ly = axis(a[0]), axis(a[1]); s.nx, s.ny = 2 * len(s.lx) - 1, 2 * len(s.ly) - 1; s.nb = s.nx * s.ny; s.rx, s.ry = 2 * len(s.xl) - 1, 2 * len(s.yl) - 1; s.nr = s.rx * s.ry; s.N = s.nb + s.nr
        X, Y = [q.ravel() for q in np.meshgrid(mids(s.lx), mids(s.ly), indexing='ij')]; s.Xn = np.c_[X, Y]; blk = (abs(X) < a[0] + e) & (abs(Y) < a[1] + e); s.blk = np.flatnonzero(blk); k = -np.ones(s.nb, int); k[s.blk] = np.arange(len(s.blk))
        near = lambda l, h: np.clip(np.arange(2 * len(l) - 1), *[np.flatnonzero(abs(mids(l) - q) < e)[0] for q in (-h, h)]); ci, cj = near(s.lx, a[0]), near(s.ly, a[1]); i, j = np.divmod(np.arange(s.nb), s.ny); s.skin = k[ci[i] * s.ny + cj[j]]; s.eta = np.prod([1 - np.clip((abs(q) - h) / coat, 0, 1) for q, h in ((X, a[0]), (Y, a[1]))], 0)      # nearest skin node, fall
        wall = np.zeros((s.rx, s.ry), bool); wall[[0, -1]] = 1; wall[:, [0, -1]] = 1; s.wall = np.r_[np.zeros(s.nb, bool), wall.ravel()]
        s.d = np.zeros((s.nb, 2)); s.mpb = len(s.lx) * len(s.ly); s.m = 2 * s.mpb + len(s.xl) * len(s.yl); s.onep = onep                                    # pressures: block, coat, room
        g1, w1 = GX[s.gp]; f = lambda l: ((l[:-1, None] + np.diff(l)[:, None] * (g1 + 1) / 2), np.diff(l)[:, None] * w1 / 2); inside = lambda l, h: abs(l[1:] + l[:-1]) / 2 < h
        def pts(sel, q=None, wq=None):                        # points of the cells sel (nx x ny flags): Gauss, or a closed even set
            i, j = np.nonzero(sel); (px, wx), (py, wy) = f(s.lx), f(s.ly)
            if q is not None: px, py = [l[:-1, None] + np.diff(l)[:, None] * q for l in (s.lx, s.ly)]; wx, wy = [np.diff(l)[:, None] * (q if wq is None else wq) for l in (s.lx, s.ly)]
            t = lambda p, r: (p[i][:, :, None] * np.ones(r.shape[1])).ravel(); return np.c_[t(px, py), (py[j][:, None, :] * np.ones((px.shape[1], 1))).ravel()], (wx[i][:, :, None] * wy[j][:, None, :]).ravel()
        B = inside(s.lx, a[0])[:, None] & inside(s.ly, a[1]); Ne = inside(s.lx, s.b0[0])[:, None] & inside(s.ly, s.b0[1]); s.Xb, s.m_ = pts(B); s.Xc, s.wc = pts(Ne & ~B); i, j = np.nonzero(~Ne); s.cells = np.stack([np.c_[s.lx[i], s.ly[j]], np.c_[s.lx[i + 1], s.ly[j]], np.c_[s.lx[i + 1], s.ly[j + 1]], np.c_[s.lx[i], s.ly[j + 1]]], 1)
        s.tc = tens(s.lx, s.ly, s.Xc, 2); s.qc = tens(s.lx, s.ly, s.Xc, 1); t = np.array([1e-9, .1, .3, .5, .7, .9, 1 - 1e-9]); lo = np.array([0, .5 - 5**-.5 / 2, .5 + 5**-.5 / 2, 1]); X_, s.wl = pts(Ne & ~B, np.clip(lo, 1e-9, 1 - 1e-9), np.array([1, 5, 5, 1]) / 12); s.tl = tens(s.lx, s.ly, X_, 2); s.shut = [tens(s.lx, s.ly, pts(q, t)[0], 2) for q in (B, Ne & ~B)]
        i, v, d1, d2 = tens(s.lx, s.ly, s.Xb, 2); mk = lambda i, d, n: sp.csr_matrix((d.ravel(), i.ravel(), np.arange(0, i.size + 1, i.shape[1])), (len(i), n)); s.mk = mk; s.Bv, s.B1, s.B2 = [mk(i, z, s.N) for z in (v, d1, d2)]; W = sp.diags(s.m_); s.Mb = s.Bv.T @ W @ s.Bv; s.Sb = s.B1.T @ W @ s.B1 + s.B2.T @ W @ s.B2
        i, v = tens(s.lx, s.ly, s.Xb, 1)[:2]; s.Qb = mk(i + (s.mpb if onep else 0), v, s.m); s.QQ = s.Qb.T @ W @ s.Qb; s.pin = np.flatnonzero(blk)
        s.area = s.m_.sum(); s.Xi = np.linalg.inv((s.m_[:, None] * s.Xb).T @ s.Xb); s.cor = [int(np.flatnonzero((abs(X - q[0]) < e) & (abs(Y - q[1]) < e))[0]) for q in a * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])]
    def put(s, xb): z = np.zeros((s.N, 2)); z[s.blk] = xb; return z
    def F(s, xb): z = s.put(xb); return np.stack([s.B1 @ z, s.B2 @ z], 2)
    def frame(s, xb): x = s.Bv @ s.put(xb); c = s.m_ @ x / s.area; return c, (s.m_[:, None] * (x - c)).T @ s.Xb @ s.Xi
    def grid(s, xb):
        """block's places -> frame (middle, best straight map) and places of all nodes of the body's grid; coat: the least distorted map, skin given, straight at the band"""
        c, A = s.frame(xb)
        if s.plain == 1: xi = c + s.Xn @ A.T; xi = xi + ((xb - xi[s.blk])[s.skin]) * s.eta[:, None]; xi[s.blk] = xb; return c, A, xi
        s.d = s.relax(s.d, (xb - c) @ np.linalg.inv(A).T - s.Xn[s.blk]); xi = c + (s.Xn + s.d) @ A.T; xi[s.blk] = xb; return c, A, xi
    def relax(s, d, db):
        """offsets d of all nodes (frame) -> those with the block's offsets db: least integral of |F|^2 / (2 det F) over the coat, Newton with the convex part of each point's matrix"""
        i, _, d1, d2 = s.tl; w = s.wl; free = np.flatnonzero((s.eta > 0) & (s.eta < 1)); n = len(free); num = -np.ones(s.nb, int); num[free] = np.arange(n); fr = num[i] >= 0; R = np.repeat(np.arange(len(i)), 9)[fr.ravel()]; mk = lambda z: sp.csr_matrix((z[fr], (R, num[i][fr])), (len(i), n)); G = [mk(d1), mk(d2)]; Z = lambda: sp.csr_matrix((len(i), n)); B = sp.vstack([sp.hstack([G[0], Z()]), sp.hstack([G[1], Z()]), sp.hstack([Z(), G[0]]), sp.hstack([Z(), G[1]])]).tocsr(); m = len(i)
        slopes = lambda d: np.stack([np.einsum('pi,pic->pc', q, d[i]) for q in (d1, d2)], 2) + I2; phi = (lambda J: (1 / J, -1 / J**2, 2 / J**3)) if s.plain == -1 else (lambda J: (1 + 1 / J**2, -2 / J**3, 6 / J**4)); en = lambda F: float(w @ ((F**2).sum((1, 2)) * phi(det(F))[0])) / 2 if det(F).min() > 0 else np.inf; s.its = 0; left = 1.
        while left > 1e-12:
            a = left                                 # share of the skin's way that keeps every cell open
            while True:
                q = d + (a * (db - d[s.blk]))[s.skin] * s.eta[:, None]; q[s.blk] = d[s.blk] + a * (db - d[s.blk]); F = slopes(q)
                if np.isfinite(en(F)): break
                a /= 2
                if a < 1e-3: s.its = -1; return q
            left = 0. if a == left else left; d = q; e0 = en(F)
            for k in range(30):
                J = det(F); C = np.stack([F[:, 1, 1], -F[:, 1, 0], -F[:, 0, 1], F[:, 0, 0]], 1); f = F.reshape(-1, 4); ff = (f**2).sum(1); p0, p1, p2 = [z[:, None, None] for z in phi(J)]; P = f * p0[:, 0] + (ff[:, None] * p1[:, 0] / 2) * C; ff = ff[:, None, None]; dC = np.zeros((4, 4)); dC[0, 3] = dC[3, 0] = 1; dC[1, 2] = dC[2, 1] = -1; o = lambda a, b: a[:, :, None] * b[:, None, :]
                H = p0 * np.eye(4) + p1 * (o(f, C) + o(C, f)) + ff * p2 / 2 * o(C, C) + ff * p1 / 2 * dC; l, V = np.linalg.eigh(H); H = np.einsum('pik,pk,pjk->pij', V, np.maximum(l, 0) * w[:, None], V)
                K = B.T @ sp.bmat([[sp.diags(H[:, a, b]) for b in range(4)] for a in range(4)], 'csr') @ B; g = B.T @ (P * w[:, None]).T.ravel(); y = -sp.linalg.splu(K.tocsc()).solve(g).reshape(2, n).T; h = 1.; s.its += 1
                while h > 1e-6:
                    q = d.copy(); q[free] += h * y; Fq = slopes(q); e = en(Fq)
                    if e <= e0 * (1 + 1e-13): break
                    h /= 2
                if h <= 1e-6: break
                d, F, e0 = q, Fq, e
                if h * abs(y).max() < 1e-7: break
            if left: left = 1.                        # (db - d) already holds what is left
            if left and abs(db - d[s.blk]).max() < 1e-13: break
        return d
    def reach(s, c, A):
        """how far each room function (velocity, pressure) comes past the fade's inner rim: most over the corners of its cells"""
        Q = np.linalg.inv(A); X, Y = np.meshgrid(s.xl, s.yl, indexing='ij'); u = (np.stack([X, Y], 2) - c) @ Q.T; d = np.maximum(abs(u[..., 0]) - s.b0[0], abs(u[..., 1]) - s.b0[1]); C = np.maximum(np.maximum(d[1:, 1:], d[:-1, 1:]), np.maximum(d[1:, :-1], d[:-1, :-1])); o = []
        for k in (2, 1):
            z = np.full((k * C.shape[0] + 1, k * C.shape[1] + 1), -np.inf)
            for i in range(k + 1):
                for j in range(k + 1): q = z[i:i + k * (C.shape[0] - 1) + 1:k, j:j + k * (C.shape[1] - 1) + 1:k]; np.maximum(q, C, out=q)
            o.append(z.ravel())
        return o
    def pieces(s, c, A):
        """band: its cells (straight in the room) cut by the room's lines; water beyond: the room's cells cut by the rim (R9SOB's)"""
        Q = np.linalg.inv(A); P, n = s.cells @ A.T + c, np.full(len(s.cells), 4); pad = lambda a, w: np.concatenate([a, np.repeat(a[:, -1:], w - a.shape[1], 1)], 1)
        for p, d in [(np.array([v, 0]), np.array([1., 0])) for v in s.xl] + [(np.array([0, v]), np.array([0, 1.])) for v in s.yl]:
            g = (P - p) @ d; hit = (g.min(1) < -1e-14) & (g.max(1) > 1e-14)
            if not hit.any(): continue
            R = [(P[~hit], n[~hit])] + [q[:2] for q in split(P[hit], n[hit], p, d)]; w = max(q[0].shape[1] for q in R); P = np.concatenate([pad(q[0], w) for q in R]); n = np.concatenate([q[1] for q in R])
        assert ((P > 0) & (P < s.L)).any(1).all() and (P.min() > -1e-9) and (P.max((0, 1)) < np.array(s.L) + 1e-9).all(), "the body's grid passes a wall"
        ring = fill(P, n, 5); X, Y = s.xl, s.yl; i, j = [q.ravel() for q in np.meshgrid(np.arange(len(X) - 1), np.arange(len(Y) - 1), indexing='ij')]; G = np.stack([np.c_[X[i], Y[j]], np.c_[X[i + 1], Y[j]], np.c_[X[i + 1], Y[j + 1]], np.c_[X[i], Y[j + 1]]], 1); U = (G - c) @ Q.T
        far = (U[..., 0].min(1) >= s.R1[0]) | (U[..., 0].max(1) <= -s.R1[0]) | (U[..., 1].min(1) >= s.R1[1]) | (U[..., 1].max(1) <= -s.R1[1]); out = [fill(G[far], np.full(far.sum(), 4), 4)]; R, n = G[~far], np.full((~far).sum(), 4)
        for k, sg in ((0, 1), (0, -1), (1, 1), (1, -1)):
            (a, na, _), (R, n, _) = split(R, n, c + sg * s.R1[k] * A[:, k], sg * Q[k])
            if len(a): out.append(fill(a, na, 4))
        return ring, tuple(np.concatenate([q[i] for q in out]) for i in (0, 1))
    def weight(s, y, Q):                             # 1 inside b0, 0 at the rim; slopes in the room
        f = lambda k: (lambda q: (q[0], np.sign(y[:, k]) * q[1] / s.Bw))(smooth((abs(y[:, k]) - s.b0[k]) / s.Bw)[:2]); (a, da), (b, db) = f(0), f(1); g, h = da * b, a * db; return a * b, Q[0, 0] * g + Q[1, 0] * h, Q[0, 1] * g + Q[1, 1] * h
    def room(s, x, k=2): i, v, a, b = tens(s.xl, s.yl, x, k); return i + (s.nb if k == 2 else 2 * s.mpb), v, a, b
    def read(s, old, x):                             # the old field at places of the room (grid of the body straight there)
        c, A, v = old; y = (x - c) @ np.linalg.inv(A).T; inn = (abs(y) < s.R1).all(1); w = np.zeros(len(x)); u = np.zeros((len(x), 2)); w[inn] = s.weight(y[inn], I2)[0]; i, f = s.room(x)[:2]; u = (1 - w)[:, None] * np.einsum('pi,pic->pc', f, v[i]); i, f = tens(s.lx, s.ly, y[inn], 2)[:2]; u[inn] += w[inn][:, None] * np.einsum('pi,pic->pc', f, v[i]); return u
    def sets(s, g):
        """coat, band and room points of a grid (c, A, xi): function numbers, values, two slopes in the room, weights, places in the frame, fade"""
        c, A, xi = g; Q = np.linalg.inv(A); i, v, d1, d2 = s.tc; q = xi[i]; J = np.stack([np.einsum('pi,pic->pc', d, q) for d in (d1, d2)], 2); det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]; s.J = det / np.linalg.det(A); gx, gy = (J[:, 1, 1, None] * d1 - J[:, 1, 0, None] * d2) / det[:, None], (-J[:, 0, 1, None] * d1 + J[:, 0, 0, None] * d2) / det[:, None]
        out = [dict(i=i, v=v, x=gx, y=gy, w=s.wc * det, k='coat')]; (x, w), (xo, wo) = s.pieces(c, A); y = (x - c) @ Q.T; W, wx, wy = s.weight(y, Q); i, v, d1, d2 = tens(s.lx, s.ly, y, 2); gx, gy = d1 * Q[0, 0] + d2 * Q[1, 0], d1 * Q[0, 1] + d2 * Q[1, 1]; j, r, rx, ry = s.room(x); W_, wx_, wy_ = W[:, None], wx[:, None], wy[:, None]; U = 1 - W_
        out.append(dict(i=np.concatenate([i, j], 1), v=np.concatenate([W_ * v, U * r], 1), x=np.concatenate([W_ * gx + wx_ * v, U * rx - wx_ * r], 1), y=np.concatenate([W_ * gy + wy_ * v, U * ry - wy_ * r], 1), w=w, k='band', Y=y, X=x, W=W, dW=(wx, wy), r=r))
        i, v, gx, gy = s.room(xo); out.append(dict(i=i, v=v, x=gx, y=gy, w=wo, k='room', X=xo)); s.npt = [len(q['w']) for q in out]; return out
    def mats(s, g):
        """water at one grid: mass (with the block's), viscous, volume rows of band and room, pressure mass"""
        M = s.rho * s.Mb; K = [0, 0, 0]; D = [0, 0]; QQ = s.QQ
        for o in s.sets(g):
            V, X, Y = [s.mk(o['i'], o[k], s.N) for k in 'vxy']; w = sp.diags(o['w']); wX, wY = w @ X, w @ Y; M = M + s.rho * (V.T @ (w @ V)); K = [K[0] + X.T @ wX, K[1] + X.T @ wY, K[2] + Y.T @ wY]
            if o['k'] == 'coat': i, v = s.qc[0] + s.mpb, s.qc[1]
            else:
                i, v = s.room(o['X'], 1)[:2]
                if o['k'] == 'band': a, b = tens(s.lx, s.ly, o['Y'], 1)[:2]; i = np.concatenate([a + s.mpb, i], 1); v = np.concatenate([o['W'][:, None] * b, (1 - o['W'])[:, None] * v], 1)
            P = s.mk(i, v, s.m); D = D if o['k'] == 'coat' else [D[0] + P.T @ wX, D[1] + P.T @ wY]; QQ = QQ + P.T @ (w @ P)
        return M.tocsr(), visc(*K, s.nu), sp.hstack(D, 'csr'), QQ.tocsr()
    def near(s, g, xb): xi = g[2] + (xb - g[2][s.blk])[s.skin] * s.eta[:, None]; xi[s.blk] = xb; return xi      # the same grid with the block a little moved
    def volume(s, g, xb):
        """volume rows of block and coat with the block at the places xb (same skin on both sides, so nothing is lost at it), the rest of the coat's grid as in g"""
        xi = s.near(g, xb); i, _, d1, d2 = s.tc; q = xi[i]; J = np.stack([np.einsum('pi,pic->pc', d, q) for d in (d1, d2)], 2); w = s.wc[:, None]; P = s.mk(s.qc[0] + s.mpb, s.qc[1], s.m).T
        return s.inner(s.F(xb)) + sp.hstack([P @ s.mk(i, w * (J[:, 1, 1, None] * d1 - J[:, 1, 0, None] * d2), s.N), P @ s.mk(i, w * (J[:, 0, 0, None] * d2 - J[:, 0, 1, None] * d1), s.N)], 'csr')
    def inner(s, F): w = s.Qb.T @ sp.diags(s.m_); return sp.hstack([w @ (sp.diags(F[:, 1, 1]) @ s.B1 - sp.diags(F[:, 1, 0]) @ s.B2), w @ (sp.diags(F[:, 0, 0]) @ s.B2 - sp.diags(F[:, 0, 1]) @ s.B1)], 'csr')
    def local(s, F, j): B = sp.hstack([sp.diags(F[:, 1, 1]) @ s.B1 - sp.diags(F[:, 1, 0]) @ s.B2, sp.diags(F[:, 0, 0]) @ s.B2 - sp.diags(F[:, 0, 1]) @ s.B1], 'csr'); return B.T @ sp.diags(s.m_) @ B, B.T @ (s.m_ * j)      # way out under test: volume error charged at every point
    def stretch(s, F): J = det(F); X = sp.diags(F[:, 1, 1] / J) @ s.B1 - sp.diags(F[:, 1, 0] / J) @ s.B2; Y = sp.diags(F[:, 0, 0] / J) @ s.B2 - sp.diags(F[:, 0, 1] / J) @ s.B1; W = sp.diags(s.m_); return visc(X.T @ W @ X, X.T @ W @ Y, Y.T @ W @ Y, 1.)
    def carry(s, g, rate, old, vc):
        """mass, and rate + transport along the old flow, at a grid g whose nodes move at `rate` (nodes; frame c, A)"""
        dc, dA, dxi = rate; M = s.rho * s.Mb; N = 0
        for o in s.sets(g):
            V, X, Y = [s.mk(o['i'], o[k], s.N) for k in 'vxy']; n = 0
            if o['k'] == 'coat': f = lambda z: np.einsum('pi,pic->pc', o['v'], z[o['i']]); u = f(vc) - f(dxi)
            elif o['k'] == 'room': u = s.read(old, o['X'])
            else:
                U = dc + o['Y'] @ dA.T; W = o['W'][:, None]; i, b = tens(s.lx, s.ly, o['Y'], 2)[:2]; j, r = s.room(old[0] + o['Y'] @ old[1].T)[:2]; ride = W * np.einsum('pi,pic->pc', b, old[2][i]) + (1 - W) * np.einsum('pi,pic->pc', r, old[2][j]); u = W * ride + (1 - W) * s.read(old, o['X'])
                T = np.concatenate([-(U[:, :1] * o['x'][:, :9] + U[:, 1:] * o['y'][:, :9]), o['r'] * (U[:, :1] * o['dW'][0][:, None] + U[:, 1:] * o['dW'][1][:, None])], 1); n = s.mk(o['i'], T, s.N)
            w = sp.diags(s.rho * o['w']); M = M + V.T @ (w @ V); N = N + V.T @ (w @ (sp.diags(u[:, 0]) @ X + sp.diags(u[:, 1]) @ Y + n))
        return M.tocsr(), N.tocsr()
def visc(a, b, c, nu): return nu * sp.bmat([[2 * a + c, b.T], [b, a + 2 * c]], 'csr')
det = lambda F: F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
two = lambda M: sp.block_diag([M, M], 'csr'); vec = lambda v: v.T.ravel(); un = lambda y: y.reshape(2, -1).T
def closed(t, xi): i, _, d1, d2 = t; q = xi[i]; return det(np.stack([np.einsum('pi,pic->pc', d, q) for d in (d1, d2)], 2))
def run(case, out, cell=.4, dt=.05, e=.25, G=None, Gx=1., T=None, h0=.03, g=.6, coat=.5, gp=4, fault='none', thr=.5, plain=0, tol=1e-6, most=12, say=1, carry=1, shift=1, mix=5, bulk=0, aug=0):
    o = CASE[case]; G = float(G or o['G']) * Gx; T = float(T or o['T']); t0 = time.time(); s = Soft(cell, h0, g, coat, rho=o.get('rho', 100.), gp=gp, onep=fault == 'onep', plain=plain); N = s.N; xb = s.Xn[s.blk] @ (rot(o['th']) @ o['F0']).T + C0
    kb = np.flatnonzero(np.asarray(s.QQ.sum(1)).ravel()); Qb = s.QQ[kb][:, kb].tocsc(); swell = lambda F: s.Qb.T @ (s.m_ * (det(F) - 1))      # bulk > 0: the block can be squeezed, energy + bulk/2 x (projected volume change)^2
    def E_(xb):
        F = s.F(xb)
        if not bulk: return G / 2 * float(s.m_ @ ((F**2).sum((1, 2)) - 2)) + aug * G / 2 * float(s.m_ @ (det(F) - 1)**2)
        a = swell(F)[kb]; return G / 2 * float(s.m_ @ ((F**2).sum((1, 2)) - 2 * det(F))) + bulk / 2 * float(a @ sp.linalg.spsolve(Qb, a))
    kin = lambda M, v: float((v * (M @ v)).sum()) / 2; push = lambda t: o.get('f0', 0.) * gt(t) * (s.Bv.T @ (s.m_[:, None] * (PA + s.Xb @ PB.T))); C12 = s.B1.T @ sp.diags(s.m_) @ s.B2; Sb = G * two(s.Sb); Sc = Sb if shift == 0 else Sb - G * sp.bmat([[None, C12 - C12.T], [C12.T - C12, None]], 'csr')      # |F|^2 - 2 det F: the same energy where volume is kept, the block's pressure then small
    v = np.zeros((N, 2)); g0 = s.grid(xb); M0, K, Dw, Q0 = s.mats(g0); r0, p0 = s.reach(*g0[:2]); D0 = Dw + s.volume(g0, xb); E = E0 = E_(xb); tot = 0.; rows = []
    print('N', N, 'body', s.nb, 'block', len(s.blk), 'pressures', s.m, 'lines', len(s.lx), len(s.ly), 'E0', round(E0, 4), 'sec', round(time.time() - t0, 1), flush=True)
    for n in range(1, round(T / dt) + 1):
        t = n * dt; g1 = s.grid(xb + dt * v[s.blk]); M1, K, Dw, Q1 = s.mats(g1); lat = s.J.min()
        if lat <= 0: print('broken coat before', t); break
        r1, p1 = s.reach(*g1[:2]); K0 = kin(M0, v); vs = v; l1 = 0.; r1_ = 0; ok = (M0.diagonal() > 1e-60) & (M1.diagonal() > 1e-60) & ~s.wall
        if v.any() and carry:                        # stage 1
            f = ok.copy(); f[s.nb:] &= np.minimum(r0, r1) > thr * cell; pf = (Q0.diagonal() > 1e-60) & (Q1.diagonal() > 1e-60); pf[2 * s.mpb:] &= np.minimum(p0, p1) > thr * cell; pf[kb] &= not bulk; rate = [(b - a) / dt for a, b in zip(g0, g1)]; vc = v.copy(); vc[:s.nb] += (rate[2][s.blk] - v[s.blk])[s.skin] * s.eta[:, None]; A = [[M0 / 2, 0], [0, M1 / 2]]
            for u in (.5 - 12**-.5, .5 + 12**-.5):
                Mq, Nq = s.carry([(1 - u) * a + u * b for a, b in zip(g0, g1)], rate, (*g0[:2], v), vc); S = dt / 2 * (Nq - Nq.T) / 2; p = (1 - u, u)
                for i in (0, 1):
                    for j in (0, 1): A[i][j] = A[i][j] + p[i] * p[j] * S + (j - i) * Mq / 4
            A = [[two(q) for q in r] for r in A]; ff = np.tile(f, 4); B = sp.block_diag([D0[pf], (Dw + s.volume(g1, g1[2][s.blk]))[pf]], 'csr'); S = Saddle(sp.bmat(A, 'csr')[ff][:, ff], B[:, ff], sp.block_diag([Q0[pf][:, pf], Q1[pf][:, pf]], 'csr'), parts=0 if bulk else 2); z = np.zeros(4 * N); z[ff] = S(np.r_[vec(M0 @ v), np.zeros(2 * N)][ff])[0]; vs = un(z[2 * N:]); l1 = K0 - kin(M1, vs); r1_ = S.rounds
        # stage 2
        f = np.tile((M1.diagonal() > 1e-60) & ~s.wall, 2); pf = Q1.diagonal() > 1e-60; Qp = Q1[pf][:, pf]; vn, xn, tn, P, D, W, l2, lE = vs, xb, t - dt, [], 0., 0., 0., 0.; Eo = E; er = []
        for tau, mid in ((1 - e) * dt, True), (e * dt, False):
            if tau <= 0: continue
            z = 2 / tau if mid else 1 / tau; ld = push(tn + tau / 2 if mid else tn + tau); A0 = z * two(M1) + K + tau / 2 * Sc; rh = vec(z * (M1 @ vn) + ld) - Sc @ vec(s.put(xn)); y = vn; Ys, Rs = [], []
            if fault == 'share' and not mid: A0 = A0 + tau / 2 * Sb
            for it in range(1, int(most) + 1):
                xm = xn + tau / 2 * y[s.blk]; Fm = s.F(xm); Dn = Dw + s.volume(g1, xm); R = G * tau / 2 * s.stretch(Fm) if not mid and fault != 'share' else 0 * Sb; H, h = s.local(Fm, det(s.F(xn)) - 1) if aug else (0 * Sb, 0.); Sd = Saddle((A0 + R + aug * G * tau / 2 * H)[f][:, f], Dn[pf][:, f], Qp, **(dict(parts=0, C=(2 / (bulk * tau) * s.QQ)[pf][:, pf]) if bulk else {})); q = np.zeros(2 * N); q[f], pr = Sd((rh - aug * G * h)[f], (-2 / tau * swell(s.F(xn)))[pf] if bulk else 0.); new = un(q); r_ = new - y; err = abs(r_[s.blk]).max() * tau
                if err < tol or fault == 'guess' or it == most: y = new; break
                Ys.append(y[s.blk].ravel()); Rs.append(r_[s.blk].ravel()); Ys, Rs = Ys[-int(mix) - 1:], Rs[-int(mix) - 1:]; y = new.copy()
                if len(Rs) > 1: dR, dY = np.diff(Rs, axis=0).T, np.diff(Ys, axis=0).T; y[s.blk] -= ((dY + dR) @ np.linalg.lstsq(dR, Rs[-1], rcond=1e-10)[0]).reshape(-1, 2)      # mix the last passes
            P.append(it); er.append(err); D += tau * float(q @ (K @ q)); W += tau * float((ld * y).sum()); xn = xn + tau * y[s.blk]; E1 = E_(xn); lE += tau * float(q @ (R @ q)) if not mid else 0.
            if fault == 'share' and not mid: lE += tau**2 / 2 * float(q @ (Sb @ q))
            l2 += 0. if mid else kin(M1, y - vn); vn = 2 * y - vn if mid else y; Eo = E1; tn += tau
        off = abs(xn - g1[2][s.blk]).max(); D0 = Dn; xb, v = xn, vn; Kn = kin(M1, v); step = Kn + Eo - K0 - E + D - W; tot += step; J = det(s.F(xb)); xi = s.near(g1, xb); c, A = s.frame(xb); dA = np.linalg.det(A); ib, ic = [closed(q, xi) for q in s.shut]
        rows.append(dict(t=t, E=Eo, K=Kn, D=D, W=W, step=step, total=tot, loss1=l1, loss2=l2, lossE=lE, handE=step + l1 + l2 + lE, vol=[J.min(), J.max()], where=s.Xb[J.argmin()].tolist(), latJ=[float(min(lat, (ic / dA).min())), float((ic / dA).max())], shut=[float(ib.min()), float(ib.max())], vol_rms=float(np.sqrt(s.m_ @ (J - 1)**2 / s.area)), area=float(s.m_ @ J / s.area), off=off, strain_off=0., pose=[*c.tolist(), float(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))], corners=xi[s.cor].ravel().tolist(), passes=P, left=max(er), n=int(f.sum() + pf.sum()), pts=len(s.m_) + sum(s.npt), rounds=[r1_, Sd.rounds]))
        r = rows[-1]; g0, M0, Q0, r0, p0, E = g1, M1, Q1, r1, p1, Eo
        if say: print('%.4f E %.4f K %.4f step %+.1e | loss1 %.1e loss2 %.1e lossE %.1e hand %+.0e | vol %.3f %.3f (closed %.3f %.3f) rms %.1e area-1 %+.0e coat %.3f (its %d) off %.1e pass %s left %.0e rounds %s n %d c %.4f %.4f %.4f %ds' % (t, Eo, Kn, step, l1, l2, lE, r['handE'], *r['vol'], *r['shut'], r['vol_rms'], r['area'] - 1, r['latJ'][0], getattr(s, 'its', 0), off, P, r['left'], r['rounds'], r['n'], *r['pose'], time.time() - t0), flush=True)
        json.dump(dict(case=case, args=sys.argv[1:], E0=E0, N=N, rows=rows), open(out, 'w'))
        if not np.isfinite(Eo + Kn) or Eo + Kn > 5e4 or min(r['latJ'][0], r['vol'][0]) <= 0: print('broken', r['where'] if r['vol'][0] <= 0 else 'coat'); break
    print('sec %.0f, GB %.2f' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
def pair(cell=.4, h0=.03, g=.6, coat=.5, th=.3, fault='none', k=3):
    """smallest constants of the pair, |grad v| norm, walls held, block free; constant pressure is a true zero and left out"""
    import scipy.sparse.linalg as sla; s = Soft(cell, h0, g, coat, rho=1., onep=fault == 'onep'); xb = s.Xn[s.blk] @ rot(th).T + C0; gr = s.grid(xb); F = s.F(xb); M, _, D, Q = s.mats(gr); D = D + s.volume(gr, xb); L = s.Sb
    for o in s.sets(gr): X, Y = [s.mk(o['i'], o[q], s.N) for q in 'xy']; w = sp.diags(o['w']); L = L + X.T @ w @ X + Y.T @ w @ Y
    f = np.tile((M.diagonal() > 1e-60) & ~s.wall, 2); pf = Q.diagonal() > 1e-60; Q = Q[pf][:, pf]; S = Saddle(two(L)[f][:, f], D[pf][:, f], Q, 1e-2); z = S.e * np.sqrt(Q.diagonal()); b = z[0]; m = len(z); q = lambda r: -S.sol.solve(S.K, np.r_[np.zeros(S.nv), r.ravel()])[S.nv:]; S.sol.factorize(S.K)
    lam = sla.eigsh(S.Q, k=k + 1, M=S.Q, sigma=-1e-2, OPinv=sla.LinearOperator((m, m), matvec=q, dtype=float), which='LM', return_eigenvectors=False, tol=1e-9); print('pair', dict(cell=cell, h0=h0, th=th, fault=fault, n=int(f.sum()), m=m), np.sqrt(np.maximum(np.sort(lam), 0)) / b, flush=True)
if __name__ == '__main__':
    k = 3 if sys.argv[1] != 'pair' else 2; kv = dict(z.split('=') for z in sys.argv[k:]); kv = {a: b if a == 'fault' else float(b) for a, b in kv.items()}; pair(**kv) if k == 2 else run(sys.argv[1], sys.argv[2], **kv)
