"""Contact inside the solid step: soft plane bodies, flat walls, thin fluid films and a closing-gap law in ONE loop of convex passes.
Unknown of a step: the mean rate V of every node, move = dt V.  A pass freezes the shape-dependent directions at the last guess (elastic matrix, gap gradients, film resistance) and finds the least point of a convex function; the only matrix ever factored is symmetric and positive (checked at each factorisation).
Solid: mean slope + 1/16 of (this change - last change), the same for the rate (constant stiffness, energy + store never rises).
Gap law: energy phi(g) = - p0 s ln(1 - exp(-g / s)) per rest length of the first face; force = [(1 - th) x (exact mean slope of phi) + th x (slope at the end)] x (mean over the path of the gap's gradient).
Film: the flow through each cross line of the gap follows from the volume the faces sweep; its loss is a quadratic form of the node rates, not negative.
Hold: a travel z a point pair kept in the face, energy k z^2 / 2, bounded by k |z| <= mu p."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, json, sys, time
import el, law as La
from el import rot
class Stop(RuntimeError): pass
G3 = np.polynomial.legendre.leggauss(3); T3, W3 = (G3[0] + 1) / 2, G3[1] / 2
def N2(t): return np.stack([(1 - t) * (1 - 2 * t), t * (2 * t - 1), 4 * t * (1 - t)], -1)          # edge: first corner, second corner, middle
def D2(t): return np.stack([4 * t - 3, 4 * t - 1, 4 - 8 * t], -1)
def dD2(t): return np.stack([4 + 0 * t, 4 + 0 * t, -8 + 0 * t], -1)
class Body:
    """disc of radius R, lowest point at place `at`, turned by `ang` (fine side first at the bottom)"""
    def __init__(b, R, at, Hc, half, grow, Hmax, rho, G, lam, ang=0., both=False):
        X, T, loop, E = La.graded_disc(R, Hc, half, grow, Hmax); X = X - [0, R]
        if both:                                                                 # fine at the bottom and at the top: the two halves mirrored
            from scipy.spatial import Delaunay
            nb = len(loop); th = np.arctan2(X[:nb, 0], -X[:nb, 1]); lo = np.sort(th[abs(th) < np.pi / 2 - .5 * Hmax / R]); up = np.pi - lo; an = np.r_[lo, np.pi / 2, up[::-1], -np.pi / 2]; B = R * np.stack([np.sin(an), -np.cos(an)], 1); I = X[nb:]; I = I[I[:, 1] < -.4 * Hmax]; m = np.arange(-R, R, Hmax); m = m[abs(m) < R - .6 * Hmax]; X = np.concatenate([B, I, I * [1, -1], np.stack([m, 0 * m], 1)]); T = Delaunay(X).simplices; p = X[T]; a = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]); T[a < 0] = T[a < 0][:, ::-1]; L = np.hypot(*(p[:, 0] - p[:, 1]).T); T = T[abs(a) > 1e-9 * L * L]
            loop = np.arange(len(B))
        nb = len(loop); X6, T6 = el.middles(X, T, lambda m: R * m / np.hypot(*m.T)[:, None]); key = {}
        for t in T6:
            for k in range(3):
                key[(t[k], t[(k + 1) % 3])] = t[3 + k]
        b.F = np.array([[i, (i + 1) % nb, key[(i, (i + 1) % nb)]] for i in range(nb)])                 # face edges, counter-clockwise
        X7, T7 = el.six(X, T, 'T7', lambda m: R * m / np.hypot(*m.T)[:, None]); c, q = np.cos(ang), np.sin(ang); X7 = X7 @ np.array([[c, q], [-q, c]]); S = b.S = el.Solid(X7, T7, 'T7', rho, G, lam, 1.); b.R = R; b.X = S.X; b.x0 = S.X + np.array([at[0], at[1] + R]); b.N = S.N; b.n2 = 2 * S.N
def interleave(i): return np.stack([2 * i, 2 * i + 1], -1)
def closest(P, x, F):
    """nearest point of the closed chain of curved edges F (nodes x) to each P: edge, parameter"""
    m = len(F); t = np.array([0, .25, .5, .75]); Y = np.einsum('tk,mkj->mtj', N2(t), x[F]).reshape(-1, 2); out = None
    k = np.argmin(((P[:, None] - Y[None]) ** 2).sum(2), 1) if len(P) * len(Y) < 4e6 else np.concatenate([np.argmin(((q[:, None] - Y[None]) ** 2).sum(2), 1) for q in np.array_split(P, 1 + len(P) * len(Y) // 4000000)]); e0 = k // 4; best = np.full(len(P), np.inf); E = e0.copy(); X = t[k % 4].copy()
    for o in (0, -1, 1):
        e = (e0 + o) % m; xi = np.clip(t[k % 4] - o, 0, 1); q = x[F[e]]
        for _ in range(12): y = np.einsum('nk,nkj->nj', N2(xi), q); d = np.einsum('nk,nkj->nj', D2(xi), q); dd = np.einsum('nk,nkj->nj', dD2(xi), q); r = y - P; f = (r * d).sum(1); h = np.maximum((d * d).sum(1) + (r * dd).sum(1), .3 * (d * d).sum(1)); xi = np.clip(xi - f / h, 0, 1)
        y = np.einsum('nk,nkj->nj', N2(xi), q); r2 = ((y - P) ** 2).sum(1); z = r2 < best * (1 - 1e-13); best = np.where(z, r2, best); E = np.where(z, e, E); X = np.where(z, xi, X)
    return E, X
def ray(P, d, x, F):
    """place where the line from each P against its fixed direction d meets the closed chain: moves without jumps when the chain has corners"""
    m = len(F); t = np.array([0, .25, .5, .75]); Y = np.einsum('tk,mkj->mtj', N2(t), x[F]).reshape(-1, 2); n = 4 * m; D = P[:, None] - Y[None]; a = D[..., 0] * -d[:, 1:] + D[..., 1] * d[:, :1]; r = (D * d[:, None]).sum(2); j = np.arange(n); b = a[:, (j + 1) % n]; hit = (a <= 0) != (b <= 0); k = np.argmin(np.where(hit, abs(r), np.inf), 1); i = np.arange(len(P)); e = k // 4; q = x[F[e]]; lo = t[k % 4]; hi = lo + .25; f = lambda z: (lambda D: D[:, 0] * -d[:, 1] + D[:, 1] * d[:, 0])(P - np.einsum('nk,nkj->nj', N2(z), q)); fl, fh = f(lo), f(hi); z = lo - fl * (hi - lo) / (fh - fl)
    for _ in range(8): T = np.einsum('nk,nkj->nj', D2(z), q); g = T[:, 0] * d[:, 1] - T[:, 1] * d[:, 0]; z = np.clip(z - f(z) / g, lo, hi)
    return e, z
class Pair:
    """face of body a against body b, or against a wall (point, normal into the free side) when b is a tuple"""
    def __init__(p, W, a, b, p0, s, reach=.7, nq=5, m=2, muf=0., kt=0.):
        p.W, p.a, p.b, p.p0, p.s, p.reach, p.m, p.muf, p.kt = W, a, b, p0, s, reach, m, muf, kt; A = W.B[a]; t, w = np.polynomial.legendre.leggauss(nq); p.t = (t + 1) / 2; w = w / 2; q = A.X[A.F]; J = np.hypot(*np.einsum('tk,ekj->jet', D2(p.t), q)); p.w = (J * w).ravel(); p.ne = len(A.F); p.Na = np.tile(N2(p.t), (p.ne, 1)); p.Ia = np.repeat(A.F, nq, 0) + W.o[a]; p.z = np.zeros(len(p.w)); p.wall = isinstance(b, tuple)
        if not p.wall: p.Fb = W.B[b].F + W.o[b]
    def look(p, x):
        "gap of every point, unit direction from the other face, and the stencil on the other face"
        P = np.einsum('nk,nkj->nj', p.Na, x[p.Ia])
        if p.wall: n = np.tile(p.b[1], (len(P), 1)); return (P - p.b[0]) @ p.b[1], n, None, None
        e, xi = closest(P, x, p.Fb); Nb = N2(xi); I = p.Fb[e]; d = P - np.einsum('nk,nkj->nj', Nb, x[I]); T = np.einsum('nk,nkj->nj', D2(xi), x[I]); g = np.hypot(*d.T); out = np.stack([T[:, 1], -T[:, 0]], 1); sg = np.sign((out * d).sum(1)); g = g * np.where(sg == 0, 1, sg); return g, d / np.where(g == 0, 1, g)[:, None], I, Nb
    def near(p, P, x): e, xb = closest(P, x, p.Fb); p.foot = np.einsum('nk,nkj->nj', N2(xb), x[p.Fb[e]]); return np.hypot(*(P - p.foot).T)
    def rows(p, x0, x1):
        "mean over the straight path of the gap's gradient (three points) and of the direction along the face"
        N = p.W.N; n = len(p.w); R, C, V, U = [], [], [], []
        for t, w in zip(T3, W3) if not p.wall else ((.5, 1.),):
            g, d, I, Nb = p.look(x0 + t * (x1 - x0)); tt = np.stack([-d[:, 1], d[:, 0]], 1); r = np.repeat(np.arange(n), 6)
            R.append(r); C.append(interleave(p.Ia).ravel()); V.append(w * np.einsum('nk,nj->nkj', p.Na, d).ravel()); U.append(w * np.einsum('nk,nj->nkj', p.Na, tt).ravel())
            if not p.wall: R.append(r); C.append(interleave(I).ravel()); V.append(-w * np.einsum('nk,nj->nkj', Nb, d).ravel()); U.append(-w * np.einsum('nk,nj->nkj', Nb, tt).ravel())
        R, C = np.concatenate(R), np.concatenate(C); return [sp.csr_matrix((np.concatenate(v), (R, C)), (n, 2 * N)) for v in (V, U)]
    # the law
    def phi(p, g): return -p.p0 * p.s * np.log(-np.expm1(-np.minimum(g / p.s, 700.)))
    def pr(p, g): return p.p0 * La.pressure(np.maximum(g, 1e-300) / p.s)
    def dpr(p, g): return -p.p0 / p.s * La.slope(np.maximum(g, 1e-300) / p.s)
    def push(p, g0, g1, th):
        "pressure of the step and minus its slope to g1 (never negative)"
        P1, K1 = p.pr(g1), -p.dpr(g1)
        if th == 1: return P1, K1
        if th == -1: return p.pr(g0), 0 * K1                                               # control only: the force at the start of the step
        d = g1 - g0; near = abs(d) < 1e-3 * np.minimum(p.s, np.minimum(g0, g1)); dd = np.where(near, 1., d); gm = .5 * (g0 + g1); P = np.where(near, p.pr(gm), (p.phi(g0) - p.phi(g1)) / dd); K = np.where(near, -.5 * p.dpr(gm), (P - P1) / dd); return (1 - th) * P + th * P1, (1 - th) * np.maximum(K, 0) + th * K1
    def energy(p, x):
        g = p.look(x)[0]
        if g.min() <= 0: return np.inf
        return float(p.w @ p.phi(g)) + .5 * p.kt * float(p.w @ p.z ** 2)
    def film(p, x, mu, xs):
        """resistance about the shape x: rows C (one a cross line, scaled) with loss = |C v|^2 after the best through-flow.  Cross lines: from places on face a to the nearest places of the other side"""
        W = p.W; A = W.B[p.a]; F = A.F + W.o[p.a]; ne, m = len(F), p.m; ed = np.repeat(np.arange(ne), m); xi = np.tile(np.arange(m) / m, ne); Na = N2(xi); Ia = F[ed]; P = np.einsum('nk,nkj->nj', Na, x[Ia]); n = len(P)
        if p.wall: q, nn = p.b; tau = np.array([nn[1], -nn[0]]); g = (P - q) @ nn; Yb = P - g[:, None] * nn
        Ps = np.einsum('nk,nkj->nj', Na, xs[Ia]); gs = (Ps - p.b[0]) @ p.b[1] if p.wall else p.near(Ps, xs); i0 = int(np.argmin(gs)); Ys = Ps if p.wall else p.foot; nn = nn if p.wall else (Ps[i0] - Ys[i0]) / gs[i0]; tau = np.array([nn[1], -nn[0]])
        if not p.wall: e, xb = ray(P, (Ps - Ys) / gs[:, None], x, p.Fb); Nb = N2(xb); Ib = p.Fb[e]; Yb = np.einsum('nk,nkj->nj', Nb, x[Ib]); g = np.hypot(*(P - Yb).T)
        u = (Ps - Ps[i0]) @ tau; Rr = p.reach * A.R; T = np.einsum('nk,nkj->nj', D2(xi), xs[Ia]) @ tau; ok = lambda i: abs(u[i]) < Rr and T[i] > 0; a = b = i0
        while ok((a - 1) % n) and i0 - a < n // 2: a -= 1
        while ok((b + 1) % n) and b - i0 < n // 2: b += 1
        k = np.arange(a, b + 1) % n; M = len(k); d = P[k] - Yb[k]; h = g[k]; mid = .5 * (P[k] + Yb[k]); s_ = np.hypot(*np.diff(mid, axis=0).T); ell = np.zeros(M); ell[:-1] += s_ / 2; ell[1:] += s_ / 2
        nu = np.stack([-d[:, 1], d[:, 0]], 1)                                          # h x direction of the flow (against tau x ...), per cross line
        nu = nu * np.sign((nu @ tau).sum()); N = W.N; dof = np.concatenate([interleave(np.unique(W.B[j].F + W.o[j])).ravel() for j in ([p.a] if p.wall else [p.a, p.b])]); row = np.arange(M)
        def mat(R, C, V, r): return sp.csr_matrix((np.concatenate([v.ravel() for v in V]), (np.concatenate([q.ravel() for q in R]), np.concatenate([c.ravel() for c in C]))), (r, 2 * N))[:, dof].toarray()
        # area swept by face a between neighbours (outward from a = into the fluid)
        R, C, V = [], [], []; gz = np.array([.5 - np.sqrt(1 / 12), .5 + np.sqrt(1 / 12)])
        def area(I, x0, x1, r, sg):
            for z in gz: xx = x0 + z * (x1 - x0); Q = x[I]; t = np.einsum('nk,nkj->nj', D2(xx), Q) * ((x1 - x0) / 2)[:, None]; S = N2(xx); R.append(np.repeat(r, 6)); C.append(interleave(I)); V.append(sg * np.einsum('nk,nj->nkj', S, np.stack([t[:, 1], -t[:, 0]], 1)))
        c = k[:-1]; area(Ia[c], xi[c], xi[c] + 1 / m, np.arange(M - 1), 1.)
        if not p.wall:
            sb = (e + xb)[k]; nb = len(p.Fb)
            for j in range(M - 1):                                                     # the other face runs the other way
                z1, z0 = sb[j], sb[j + 1]; z1 = z1 + nb if z1 < z0 - nb / 2 else z1; z0 = z0 + nb if z0 < z1 - nb / 2 else z0; sg = 1.
                if z1 < z0: z0, z1, sg = z1, z0, -1.
                cut = np.r_[z0, np.arange(np.floor(z0) + 1, np.ceil(z1)), z1]
                for l, r_ in zip(cut[:-1], cut[1:]):
                    if r_ - l > 1e-14: f = int(np.floor(.5 * (l + r_))); area(p.Fb[[f % nb]], np.array([l - f]), np.array([r_ - f]), np.array([j]), sg)
        Sw = mat(R, C, V, M - 1); Qc = np.r_[np.zeros((1, len(dof))), np.cumsum(Sw, 0)]         # flow in the direction of growing place = first + sum of the areas swept into the gap
        mean = [np.einsum('nk,nj->nkj', Na[k], nu / 2)]; slip = [np.einsum('nk,nj->nkj', Na[k], nu / h[:, None])]; Rr_ = [np.repeat(row, 6)]; Cc = [interleave(Ia[k])]
        if not p.wall: mean.append(np.einsum('nk,nj->nkj', Nb[k], nu / 2)); slip.append(-np.einsum('nk,nj->nkj', Nb[k], nu / h[:, None])); Rr_.append(np.repeat(row, 6)); Cc.append(interleave(Ib[k]))
        turn = 1.; Mean = mat(Rr_, Cc, mean, M); Slip = mat(Rr_, Cc, slip, M)
        if not p.wall:                                                                 # turning of the pair as a whole shears nothing: take out h x mean turning rate of the two faces' tangents
            for I, X_, c_ in ((Ia[k], xi[k], .5), (Ib[k], xb[k], .5)): t = np.einsum('nk,nkj->nj', D2(X_), x[I]); L2 = (t * t).sum(1); om = np.einsum('nk,nj->nkj', D2(X_), np.stack([-t[:, 1], t[:, 0]], 1) / L2[:, None]); s0 = -np.sign((np.stack([d[:, 1], -d[:, 0]], 1) * nu).sum(1)); Slip -= mat([np.repeat(row, 6)], [interleave(I)], [om * (c_ * h * s0)[:, None, None]], M)
        w = 12 * mu * ell / h ** 3; D = Qc - Mean; D = D - (w @ D)[None] / w.sum(); Cm = np.r_[np.sqrt(w)[:, None] * D, np.sqrt(mu * ell / h)[:, None] * Slip]; kp = np.flatnonzero(np.abs(Cm).sum(0)); p.info = (M, float(h.min())); Cm = Cm[:, kp]; dof = dof[kp]; full = lambda Rm: sp.csr_matrix((Rm.ravel(), (np.repeat(dof, len(dof)), np.tile(dof, len(dof)))), (2 * N, 2 * N)); Rm = full(Cm.T @ Cm)
        return Rm
class World:
    def __init__(w, bodies, mu=1., tol=1e-9, itmax=60, acc=5, th=1.): w.B = bodies; w.o = np.r_[0, np.cumsum([b.N for b in bodies])]; w.N = int(w.o[-1]); w.x = np.concatenate([b.x0 for b in bodies]); w.v = np.zeros(2 * w.N); w.Q = np.zeros(2 * w.N); w.P = [b.S.zero() for b in bodies]; w.g = 1 / 16; w.M = sp.block_diag([b.S.M for b in bodies]).tocsr(); w.pairs = []; w.mu, w.tol, w.itmax, w.acc, w.th = mu, tol, itmax, acc, th; w.F0 = [b.S.factor(np.zeros(b.n2)) for b in bodies]; w.push = np.zeros(2 * w.N); w.t = 0.; w.minpiv = np.inf; w.nfac = 0; w.fluid = None; w.guide = np.zeros(2 * w.N)
    def y(w, x, i): b = w.B[i]; return (x[w.o[i]:w.o[i + 1]] - b.X).ravel()
    def parts(w):
        kin = .5 * w.v @ (w.M @ w.v); ela = sum(b.S.energy(w.y(w.x, i)) for i, b in enumerate(w.B)); con = sum(p.energy(w.x) for p in w.pairs); sto = w.g * sum(b.S.store(P) for b, P in zip(w.B, w.P)) + .5 * w.g * w.Q @ (w.M @ w.Q); return np.array([kin, ela, con, sto, -w.push @ w.x.ravel()])
    def factor(w, A):
        d = 1 / np.sqrt(A.diagonal()); D = sp.diags(d); lu = spl.splu((D @ A @ D).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); pv = lu.U.diagonal().min(); w.minpiv = min(w.minpiv, pv); w.nfac += 1
        if pv <= 0 or (lu.perm_r != lu.perm_c).any(): raise Stop('matrix not positive: %.1e' % pv)
        def f(r): z = lu.solve(d * r); z += lu.solve(d * r - d * (A @ (d * z))); return d * z
        return f, d
    def forces(w, x1, V, dt):
        "everything that depends on the shape, about the guess x1"
        F = np.zeros(2 * w.N); K = []
        for i, b in enumerate(w.B): f, k = b.S.force(w.y(w.x, i), w.y(x1, i), ((1, 1.),), filt=(w.g, w.F0[i], w.P[i])); F[2 * w.o[i]:2 * w.o[i + 1]] = f; K.append(k)
        K = sp.block_diag(K).tocsr(); xm = .5 * (w.x + x1); C = [p.rows(w.x, x1) for p in w.pairs]
        Z = sp.csr_matrix((2 * w.N,) * 2); L = [w.fluid(w, xm)] if w.fluid else [p.film(xm, w.mu, w.x) for p in w.pairs if w.mu]; return F, K, C, sum(L, Z) + sp.diags(w.guide)
    def step(w, dt):
        k = 1 / (.5 + w.g); bs = w.v - w.g * w.Q; x0 = w.x; V = w.V.copy() if w.t else 0 * w.v; e0 = w.parts(); g0 = [p.look(x0)[0] for p in w.pairs]; s = min([p.s for p in w.pairs]) if w.pairs else 1.; Ma = k * w.M; hist = w.hist = []; H = []; w.nin = 0; ok = False; at = lambda V: x0 + dt * V.reshape(-1, 2)
        def fine(V, lo=.02):
            x = at(V); return all(b.S.jmin(w.y(x, i)) > .02 for i, b in enumerate(w.B)) and all(p.look(x)[0].min() > lo * g.min() for p, g in zip(w.pairs, g0))
        while not fine(V, .5):
            V = V / 2
            if abs(V).max() * dt < 1e-14: V = 0 * V; break
        for it in range(w.itmax + 1):
            F, K, C, R = w.forces(at(V), V, dt); Vk = V; fr = []; pl = []
            for p, g, c in zip(w.pairs, g0, C): P, Kp = p.push(g, g + dt * (c[0] @ V), w.th); pl.append(P)
            def grad(U, hess=True, pl=pl):
                r = Ma @ (U - bs) + dt * (F + dt * (K @ (U - Vk)) + R @ U - w.push); A = []
                for p, g, c, P0 in zip(w.pairs, g0, C, pl):
                    g1 = g + dt * (c[0] @ U)
                    if g1.min() <= 0: return None, None
                    P, Kp = p.push(g, g1, w.th); r = r - dt * (c[0].T @ (p.w * P)); A.append((c[0], p.w * Kp))
                    if p.kt: z = p.z + dt * (c[1] @ U); tr = p.kt * z; lim = p.muf * P0; sl = abs(tr) > lim; r = r + dt * (c[1].T @ (p.w * np.where(sl, lim * np.sign(tr), tr))); A.append((c[1], p.w * np.where(sl, 0., p.kt)))
                return r, (sum((dt * dt * (c.T @ sp.diags(q) @ c) for c, q in A), Ma + dt * dt * K + dt * R) if hess else None)
            r, A = grad(V)
            if r is None:                                                              # the frozen gap closes at this guess: nearer to the start
                V = V / 2; H = []; ok = False; hist.append(np.inf); continue
            w.bal = np.abs(r.reshape(-1, 2).sum(0) / dt)
            if ok: break
            if it == w.itmax: break
            U = V.copy(); first = None; q0 = np.inf
            for inn in range(80):                                                      # least point of the convex function of this pass
                f, d = w.factor(A); dU = -f(r); q = float(np.sqrt(abs(r @ dU))); w.nin += 1; first = first or q; st = 1.; s0 = r @ dU
                while True:
                    r1, _ = grad(U + st * dU, False)
                    if r1 is not None and (r1 @ dU) <= .5 * abs(s0): break
                    st /= 2
                    if st < 1e-12 and q <= 1e-3 * first: st = 0.; break                     # rounding
                    if st < 1e-12: raise Stop('inner search')
                U = U + st * dU; mv = dt * abs(dU).max() / s; r, A = grad(U)
                if (st == 1 and mv < max(.03 * w.tol, min(1e-2, 1e-2 * hist[-1]) if hist else 1e-2)) or q <= 1e-3 * first or (q >= .3 * q0 and mv < 1e-3): break
                q0 = q
            else: raise Stop('inner least point not found')
            dV = U - V; hist.append(dt * abs(dV).max() / s); Vn = U
            if w.acc:
                H.append((U.copy(), dV)); H = H[-w.acc - 1:]
                if len(H) > 1: Fm = np.array([H[-1][1] - h[1] for h in H[:-1]]).T; Z = np.array([H[-1][0] - h[0] for h in H[:-1]]).T; Vn = U - Z @ np.linalg.lstsq(Fm / d[:, None], dV / d, rcond=1e-10)[0]
            if not fine(Vn): Vn = U; H = []
            al = 1.
            while not fine(V + al * (Vn - V)):
                al /= 2
                if al < 1e-8: raise Stop('passes: a gap or an element closes')
            V = V + al * (Vn - V); ok = al == 1 and (hist[-1] < w.tol or (it > 5 and hist[-1] < 100 * w.tol and hist[-1] > .3 * hist[-2]))
        w.hist = hist; w.it = len(hist)
        if not ok: raise Stop('passes: not settled in %d, last move %.1e s' % (len(hist), hist[-1]))
        w.x = at(V); dv = k * (V - bs)
        for i, b in enumerate(w.B): w.P[i] = b.S.change(w.y(x0, i), w.y(w.x, i), w.F0[i])
        for p, g, c, P0 in zip(w.pairs, g0, C, pl):
            if p.kt: z = p.z + dt * (c[1] @ V); p.z = np.sign(z) * np.minimum(abs(z), p.muf * P0 / p.kt)
        w.v = w.v + dv; w.Q = dv; w.t += dt; w.loss = dt * float(V @ (R @ V)); w.V = V; w.Rm = R; w.F = [p.w * P for p, P in zip(w.pairs, pl)]; w.C = C; w.Fr = sum((c[1].T @ (p.w * p.kt * p.z) for p, c in zip(w.pairs, C) if p.kt), np.zeros(2 * w.N)); e1 = w.parts(); return e1, float(e1.sum() - e0.sum())
