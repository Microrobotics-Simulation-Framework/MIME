"""One solid step (first-order 'C' and second-order 'C2'): body frame + scaled shape, convex law in stretch and volume.
Quadratic bricks (2-D or 3-D), discontinuous linear pressure, dense algebra. Own code, no imports but numpy."""
import numpy as np
GL = {n: ((x + 1) / 2, w / 2) for n in (3, 10) for x, w in [np.polynomial.legendre.leggauss(n)]}

def _int(x, p):
    "int_0^1 t^p/(1+t x) dt, stable: p = 0 or 1"
    t, w = GL[10]; t = t.astype(x.dtype); w = w.astype(x.dtype)
    s = np.sum(w * t**p / (1 + t * x[..., None]), -1)
    big = np.abs(x) > .5
    if big.any():
        xb = x[big].astype(np.float64); f0 = np.log1p(xb) / xb
        s[big] = f0 if p == 0 else (1 - f0) / xb
    return s

def cof(G):
    if G.shape[-1] == 2:
        C = np.empty_like(G); C[..., 0, 0] = G[..., 1, 1]; C[..., 1, 1] = G[..., 0, 0]; C[..., 0, 1] = -G[..., 1, 0]; C[..., 1, 0] = -G[..., 0, 1]; return C
    a, b, c = G[..., 0, :], G[..., 1, :], G[..., 2, :]
    return np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], -2)

def hat(w): return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], w.dtype)
def cay(w):
    "Cayley turn for angle vector w"
    I = np.eye(3, dtype=w.dtype); H = hat(w) / 2
    return np.linalg.solve(I - H, I + H)

class Mesh:
    def __init__(s, ax, a=None, rho=None, mu=1., K=1., K1=0., dt=np.float64):
        """ax: list of cell edges per direction. a: stiffness factor a cell (function of centre). K cell volume modulus (inf ok),
        K1: modulus of a barrier term K1 (J - 1 - ln J) at the points."""
        s.dim = n = len(ax); s.dt = dt
        nc = [len(x) - 1 for x in ax]; npt = [2 * m + 1 for m in nc]
        x1 = [np.interp(np.arange(2 * m + 1) / 2, np.arange(m + 1), x) for m, x in zip(nc, ax)]
        s.X = np.stack([g.ravel() for g in np.meshgrid(*x1, indexing='ij')], -1); idx = np.arange(len(s.X)).reshape(npt)
        cells = np.stack([g.ravel() for g in np.meshgrid(*[np.arange(m) for m in nc], indexing='ij')], -1)
        loc = np.stack([g.ravel() for g in np.meshgrid(*[range(3)] * n, indexing='ij')], -1)
        s.T = np.array([[idx[tuple(2 * c + l)] for l in loc] for c in cells])
        q, w = GL[3]
        N1 = np.stack([(1 - q) * (1 - 2 * q), 4 * q * (1 - q), q * (2 * q - 1)], -1); D1 = np.stack([4 * q - 3, 4 - 8 * q, 4 * q - 1], -1)
        qp = np.stack([g.ravel() for g in np.meshgrid(*[range(3)] * n, indexing='ij')], -1)
        N = np.ones((len(qp), len(loc))); dN = np.ones((len(qp), len(loc), n)); wq = np.ones(len(qp))
        for k in range(n):
            f = N1[qp[:, k]][:, loc[:, k]]; N *= f; wq *= w[qp[:, k]]
            for j in range(n): dN[..., j] *= D1[qp[:, k]][:, loc[:, k]] if j == k else f
        h = np.stack([np.diff(x)[cells[:, k]] for k, x in enumerate(ax)], -1); vol = h.prod(-1)
        s.g = (dN[None] / h[:, None, None, :]).astype(dt)              # cell, point, node, dir
        s.w = (vol[:, None] * wq).astype(dt)
        s.cen = s.X[s.T].mean(1)
        s.a = np.ones(len(cells), dt) if a is None else np.array([a(c) for c in s.cen], dt)
        r = np.ones(len(cells)) if rho is None else np.array([rho(c) for c in s.cen])
        nn = len(s.X); M = np.zeros((nn, nn)); me = np.einsum('c,cq,qa,qb->cab', r, vol[:, None] * wq, N, N)
        for c in range(len(cells)): M[np.ix_(s.T[c], s.T[c])] += me[c]
        s.m = M.sum(); s.X = s.X - M.sum(0) @ s.X / s.m
        s.M = M.astype(dt); s.X = s.X.astype(dt); s.nn = nn
        s.Md = np.kron(M, np.eye(n)).astype(dt)
        s.dof = (s.T[..., None] * n + np.arange(n)).reshape(len(cells), -1)
        s.phi = np.concatenate([np.ones((len(qp), 1)), np.sqrt(12) * (q[qp] - .5)], 1).astype(dt)   # orthonormal in the cell mean
        s.vol = vol.astype(dt); s.mu, s.K, s.K1 = mu, K, K1; s.np = s.phi.shape[1]
    def grad(s, y): return np.einsum('cak,cqaj->cqkj', y[s.T], s.g)

def e3(v):
    return v if v.shape[-1] == 3 else np.concatenate([v, np.zeros(v.shape[:-1] + (1,), v.dtype)], -1)

class Body:
    """state: c, vc (centre, trivially straight), Q, L (body frame), y, b. e = root softness."""
    def __init__(s, me, e, L=(0, 0, 0), scheme='C2', frame=True, tol=1e-12, maxp=60, start='b', accel=0, tangent='spd', damp=1., mean=False, inner=0):
        s.me = me; T = me.dt; s.e = T(e); s.L = np.array(L, T); s.Q = np.eye(3, dtype=T)
        s.y = np.zeros_like(me.X); s.b = np.zeros_like(me.X); s.scheme = scheme; s.frame = frame
        s.tol, s.maxp, s.start, s.accel, s.tangent, s.damp = tol, maxp, start, accel, tangent, damp
        s.inner = inner
        s.mean = frame or scheme == 'C2' or mean      # False: the plain version, slopes at the end of the step only
        s.passes = 0; s.ok = True; s.jmin = 1.; s.t = 0.; s.res = 0.; s.d = np.zeros_like(me.X)
    def r(s, y=None): return s.me.X + s.e * (s.y if y is None else y)
    def inertia(s, r):
        r = e3(r); P = r.T @ s.me.M @ r; return np.trace(P) * np.eye(3, dtype=P.dtype) - P
    def dinertia(s, rm, d):
        P = e3(rm).T @ s.me.M @ e3(d); P = s.e * (P + P.T); return np.trace(P) * np.eye(3, dtype=P.dtype) - P
    def strain(s, y):
        Y = s.me.grad(y); e = s.e; n = s.me.dim; YT = np.swapaxes(Y, -1, -2)
        A = Y + YT + e * YT @ Y; tr = np.trace(Y, axis1=-2, axis2=-1)
        if n == 2: j = tr + e * (Y[..., 0, 0] * Y[..., 1, 1] - Y[..., 0, 1] * Y[..., 1, 0])
        else:
            j = tr + e * (tr**2 - np.trace(Y @ Y, axis1=-2, axis2=-1)) / 2 + e * e * np.linalg.det(Y)
        return Y, A, j
    def jbar(s, j): return np.einsum('cq,cq,qm->cm', s.me.w, j, s.me.phi) / s.me.vol[:, None]
    def parts(s, y=None, b=None):
        "energies: turn, vibration, elastic"
        me = s.me; y = s.y if y is None else y; b = s.b if b is None else b
        _, A, j = s.strain(y); l = np.linalg.eigvalsh(A)
        W = me.mu * np.sum(l * l * _int(s.e * l, 1), -1) / 2
        if me.K1: W = W + me.K1 * j * j * _int(s.e * j, 1)
        E = np.einsum('c,cq,cq->', me.a, me.w, W)
        if np.isfinite(me.K): E += .5 * me.K * np.sum(me.a[:, None] * me.vol[:, None] * s.jbar(j)**2)
        s.jmin = min(s.jmin, float(1 + s.e * j.min()))
        rot = .5 * s.L @ np.linalg.solve(s.inertia(s.r(y)), s.L) if s.frame else 0.
        return float(rot), float(.5 * s.e**2 * np.sum(b * (me.M @ b))), float(E)
    def energy(s): return sum(s.parts())
    def rows(s, r):
        me = s.me; n = me.dim; Mr = me.M @ r; m1 = me.M.sum(0); C = []
        for k in range(n): v = np.zeros_like(r); v[:, k] = m1; C.append(v.ravel())
        for i, j in ([(0, 1)] if n == 2 else [(1, 2), (2, 0), (0, 1)]):
            v = np.zeros_like(r); v[:, j] = Mr[:, i]; v[:, i] = -Mr[:, j]; C.append(v.ravel())
        return np.array(C)
    def project(s, b, r):
        "mass-orthogonal removal of shift and turn"
        r3 = e3(r); b3 = e3(b); m1 = s.me.M.sum(0); b3 = b3 - m1 @ b3 / m1.sum()
        w = np.linalg.solve(s.inertia(r), np.sum(np.cross(r3, s.me.M @ b3), 0))
        return (b3 - np.cross(w, r3))[:, :s.me.dim]
    def turn(s, h):
        "free turn (implicit midpoint) and the Coriolis turn of b"
        I = s.inertia(s.r()); L0 = s.L; Lm = L0.copy(); one = np.eye(3, dtype=I.dtype); Ii = np.linalg.inv(I)
        for _ in range(30):
            w = Ii @ Lm; R = Lm - L0 - h / 2 * np.cross(Lm, w)
            J = one - h / 2 * (hat(Lm) @ Ii - hat(w)); dL = np.linalg.solve(J, R); Lm = Lm - dL
            if np.abs(dL).max() <= 4 * np.finfo(I.dtype).eps * np.abs(L0).max(): break
        w = Ii @ Lm; R = cay(h * w); s.Q = s.Q @ R; s.L = R.T @ L0
        s.b = (e3(s.b) @ cay(-2 * h * w).T)[:, :s.me.dim]
    def frozen(s, d, dm, st):
        me = s.me; I = np.eye(me.dim); Gm = I + s.e * (st[0] + me.grad(dm) / 2); q = np.swapaxes(Gm, -1, -2) @ me.grad(d); return st[1] + q + np.swapaxes(q, -1, -2)
    # ---- the solve
    def sys(s, d, bs, h, st, want=True, dm=None):
        "dm: the change that the means are frozen at (None: d itself, so the stretch is the true one)"
        me, e, n = s.me, s.e, s.me.dim; two = s.scheme == 'C2'; Y0, A0, j0, jb0 = st; k = 2 if two else 1
        Y1, A1, j1 = s.strain(s.y + (d if dm is None else dm)); I = np.eye(n, dtype=me.dt); G0 = I + e * Y0; G1 = I + e * Y1
        Gm = (G0 + G1) / 2 if s.mean else G1
        cb = cof(Gm) if n == 2 or not s.mean else (cof(G0) + 4 * cof(Gm) + cof(G1)) / 6
        aw = me.a[:, None] * me.w
        if dm is not None:
            D = me.grad(d); GD = np.swapaxes(Gm, -1, -2) @ D; A1 = A0 + GD + np.swapaxes(GD, -1, -2); j1 = j0 + np.einsum('cqij,cqij->cq', cb, D)
        if not two:
            Ci = np.linalg.inv(I + e * A1); S = Ci @ A1 / 2; H = np.einsum('cqik,cqjl->cqijkl', Ci, Ci) / 2
        else:
            C0 = I + e * A0; U = np.linalg.inv(np.linalg.cholesky(C0)); Dl = e * (A1 - A0)
            x, V = np.linalg.eigh(U @ Dl @ np.swapaxes(U, -1, -2)); P = np.swapaxes(U, -1, -2) @ V; PT = np.swapaxes(P, -1, -2)
            S = ((P * _int(x, 0)[..., None, :]) @ PT @ A0 + (P * _int(x, 1)[..., None, :]) @ PT @ (A1 - A0)) / 2
            t, tw = GL[10]; q = 1 / (1 + t.astype(me.dt) * x[..., None]); m = np.einsum('t,cqit,cqjt->cqij', (t * tw).astype(me.dt), q, q)
            H = np.einsum('cqia,cqka,cqjb,cqlb,cqab->cqijkl', P, P, P, P, m, optimize=True) / 2
        S = me.mu * (S + np.swapaxes(S, -1, -2)) / 2; H = me.mu * H
        nl = me.T.shape[1]; g = me.g
        def Bm(G):
            B = np.einsum('cqki,cqaj->cqijak', G, g); B = B + np.swapaxes(B, 2, 3); return B.reshape(B.shape[:2] + (n * n, nl * n))
        B = Bm(Gm); Bj = np.einsum('cqkj,cqaj->cqak', cb, g).reshape(B.shape[:2] + (nl * n,))
        fl = np.einsum('cq,cqs,cqsa->ca', aw, S.reshape(B.shape[:3]), B, optimize=True)
        if me.K1:
            if two: x = e * (j1 - j0) / (1 + e * j0); pq = (j0 * _int(x, 0) + (j1 - j0) * _int(x, 1)) / (1 + e * j0); hq = .5 / ((1 + e * j0) * (1 + e * j1))
            else: pq = j1 / (1 + e * j1); hq = 1 / (1 + e * j1)**2
            fl = fl + me.K1 * np.einsum('cq,cq,cqa->ca', aw, pq, Bj)
        jb1 = s.jbar(j1); jt = (jb0 + jb1) / 2 if two and np.isfinite(me.K) else jb1
        rm = s.r(s.y + (d if dm is None else dm) / 2)
        R = k * e * e * (me.M @ (d / h - bs)) / h
        if s.frame:
            I0 = s.inertia(s.r()); I1 = s.inertia(s.r(s.y + d)) if dm is None else I0 + s.dinertia(rm, d)
            if two:
                t, tw = GL[10]; ws = [np.linalg.solve(I0 + tt * (I1 - I0), s.L) for tt in t.astype(me.dt)]
                Pw = sum(q * np.outer(v, v) for q, v in zip(tw.astype(me.dt), ws))
            else: w = np.linalg.solve(I1, s.L); Pw = np.outer(w, w)
            r3 = e3(rm); R = R - e * (me.M @ (np.trace(Pw) * r3 - r3 @ Pw))[:, :n]
        R = R.ravel(); np.add.at(R, me.dof, fl)
        Bp = np.einsum('cq,qm,cqa->cma', aw, me.phi, Bj)
        if not want: return R, Bp, jt, jb1
        Hl = np.einsum('cq,cqsa,cqst,cqtb->cab', aw, B, H.reshape(H.shape[:2] + (n * n, n * n)), B if s.tangent == 'spd' else Bm(G1), optimize=True)
        if me.K1: Hl = Hl + me.K1 * np.einsum('cq,cq,cqa,cqb->cab', aw, hq, Bj, Bj)
        if s.tangent != 'spd':
            f = (.5 if s.mean else 1.) * 2 * e
            gg = np.einsum('cq,cqij,cqai,cqbj->cab', aw, S, g, g, optimize=True) * f
            Hl = Hl + np.einsum('cab,kl->cakbl', gg, I).reshape(Hl.shape)
        Km = k * e * e / h**2 * me.Md; Km = Km.copy()
        for c in range(len(me.T)): Km[np.ix_(me.dof[c], me.dof[c])] += Hl[c]
        if s.frame:
            w = np.linalg.solve(I1, s.L); Mr = me.M @ e3(rm); Z = np.zeros((3, s.me.nn, 3), me.dt)
            # dI w = e (2 rm.d w - rm (d.w) - d (rm.w)), summed with the mass
            for q in range(3):
                Z[q] = 2 * Mr * w[q] - np.outer(Mr[:, q], w); Z[q][:, q] -= Mr @ w
            Z = e * Z[:, :, :n].reshape(3, -1); Km += (1 / k) * Z.T @ np.linalg.solve(I1, Z)
        return R, Bp, jt, jb1, Km
    def solve(s, bs, h):
        me, e, n = s.me, s.e, s.me.dim; two = s.scheme == 'C2'; st = s.strain(s.y); st = st + (s.jbar(st[2]),); s.st = st
        inc = not np.isfinite(me.K); nd = me.nn * n; nc = len(me.T); npn = nc * me.np
        Cr = s.rows(s.r()) if s.frame else np.zeros((0, nd), me.dt)
        d = {'0': 0 * bs, 'b': h * (s.project(bs, s.r()) if s.frame else bs), 'd': s.d}[s.start].copy()
        E0 = max(s.energy(), 1e-300); hist = []; s.res = np.inf; p = 0; s.trace = []; dm = 0 * d if s.inner else None; s.outer = 0; s.otrace = []
        pd = (np.arange(nc)[:, None] * me.np + np.arange(me.np))
        while p < s.maxp:
            p += 1; R, Bp, jt, jb1, Km = s.sys(d, bs, h, st, dm=dm)
            N = nd + npn + len(Cr); F = np.zeros((N, N), me.dt); rhs = np.zeros(N, me.dt); F[:nd, :nd] = Km
            for c in range(nc): F[np.ix_(pd[c] + nd, me.dof[c])] = Bp[c]
            va = np.repeat(me.a * me.vol, me.np); q = np.arange(nd, nd + npn); F[q, q] = 0 if inc else -va * (2 if two else 1) / me.K
            # unknown pressure p = K jt (finite K: slope mean); row: vol (jt(d) + dj/k) = vol p / K
            jj = jt if not two or inc else jt
            rhs[:nd] = -R; rhs[q] = -(jj.ravel() * va) * (2 if two and not inc else 1); 
            F[:nd, nd:nd + npn] = F[nd:nd + npn, :nd].T
            F[nd + npn:, :nd] = Cr; F[:nd, nd + npn:] = Cr.T; rhs[nd + npn:] = -Cr @ d.ravel()
            sc = np.sqrt(np.concatenate([np.abs(np.diag(Km)), np.full(npn + len(Cr), 1., me.dt)])); 
            for i in range(nd, N): sc[i] = max(np.linalg.norm(F[i, :nd] / sc[:nd]), 1e-30)
            try: z = np.linalg.solve(F / sc[:, None] / sc, rhs / sc) / sc
            except np.linalg.LinAlgError: break
            dd = z[:nd].reshape(-1, n)
            if not np.isfinite(dd).all(): break
            s.res = float(np.sqrt(abs(dd.ravel() @ Km @ dd.ravel()) / E0)); s.trace.append(s.res)
            if s.inner:      # damped Newton on the frozen convex function (its slope along the step must not turn positive too far)
                f = 1.; sl0 = None
                for _ in range(40):
                    C1 = np.eye(n) + e * s.frozen(d + f * dd, dm, st)
                    ev = np.linalg.eigvalsh(C1).min()
                    if me.K1:      # the volume barrier is infinite at and below zero volume
                        Gm = np.eye(n) + e * (st[0] + me.grad(dm) / 2); G0 = np.eye(n) + e * st[0]; cb = cof(Gm) if n == 2 else (cof(G0) + 4 * cof(Gm) + cof(2 * Gm - G0)) / 6
                        ev = min(ev, float((1 + e * (st[2] + np.einsum('cqij,cqij->cq', cb, me.grad(d + f * dd)))).min()))
                    if ev > 0:
                        Rn = s.sys(d + f * dd, bs, h, st, want=False, dm=dm); sl1 = float(Rn[0] @ dd.ravel()) + float(np.sum(me.K * me.a[:, None] * me.vol[:, None] * Rn[2] * np.einsum('cma,ca->cm', Rn[1], dd.ravel()[me.dof]) / me.vol[:, None] / me.a[:, None]) if not inc else 0.)
                        if sl0 is None: sl0 = abs(float(R @ dd.ravel()) + (float(np.sum(me.K * jt * np.einsum('cma,ca->cm', Bp, dd.ravel()[me.dof]))) if not inc else 0.))
                        if sl1 <= .5 * sl0 + 1e-14 * E0: break
                    f /= 2
                d = d + f * dd
                if s.res < s.inner:
                    s.outer += 1; q = d - dm; s.ores = float(np.sqrt(abs(q.ravel() @ Km @ q.ravel()) / E0)); s.otrace.append(s.ores); dm = dm + s.damp * q
                    s.res = s.ores
                    if s.ores < s.tol: break
                    while f > 0:      # new means move the walls of the convex problem: go back towards no change, which is always inside
                        Gm = np.eye(n) + e * (st[0] + me.grad(dm) / 2); G0 = np.eye(n) + e * st[0]; cb = cof(Gm) if n == 2 else (cof(G0) + 4 * cof(Gm) + cof(2 * Gm - G0)) / 6
                        if np.linalg.eigvalsh(np.eye(n) + e * s.frozen(d, dm, st)).min() > 0 and (not me.K1 or (1 + e * (st[2] + np.einsum('cqij,cqij->cq', cb, me.grad(d)))).min() > 0): break
                        d = d / 2
                else: s.res = np.inf
                continue
            dn = d + s.damp * dd
            if s.accel:   # Anderson mixing in the mass + stiffness diagonal
                D = sc[:nd]; hist.append((dn.ravel().copy(), s.damp * dd.ravel())); hist = hist[-s.accel - 1:]
                if len(hist) > 1:
                    Fd = np.array([hist[-1][1] - q[1] for q in hist[:-1]]).T; Xd = np.array([hist[-1][0] - q[0] for q in hist[:-1]]).T
                    g = np.linalg.lstsq(D[:, None] * Fd, D * hist[-1][1], rcond=1e-10)[0]; dn = (hist[-1][0] - Xd @ g).reshape(-1, n)
            if me.K1:     # stay inside the barrier
                f = 1.
                while (1 + e * s.strain(s.y + d + f * (dn - d))[2]).min() <= .05 * (1 + e * s.strain(s.y + d)[2]).min() and f > 1e-9: f /= 2
                dn = d + f * (dn - d)
            d = dn
            if s.res < s.tol: break
        s.passes = p; s.ok = bool(s.res < s.tol); s.d = d; return d
    def step(s, h):
        h = s.me.dt(h); two = s.scheme == 'C2'
        if s.frame: s.turn(h / 2 if two else h)
        bs = s.b; d = s.solve(bs, h); s.y = s.y + d; s.b = 2 * d / h - bs if two else d / h
        if s.frame:
            if two: s.turn(h / 2)
            s.b = s.project(s.b, s.r())
        s.t += float(h); return s.ok
    # ---- outside view
    def world(s): return e3(s.r()) @ s.Q.T
    def vel(s):
        r = e3(s.r()); w = np.linalg.solve(s.inertia(s.r()), s.L) if s.frame else np.zeros(3, s.me.dt)
        return (np.cross(w, r) + s.e * e3(s.b)) @ s.Q.T
    def Lw(s): return s.Q @ s.L if s.frame else np.sum(np.cross(e3(s.r()), s.me.M @ s.vel()), 0)
    def set_vel(s, u):
        "start velocity (body axes = world axes at t = 0), nodes x dim"
        u = u.astype(s.me.dt); r = s.r(); m1 = s.me.M.sum(0); u = u - m1 @ u / m1.sum()
        if s.frame:
            s.L = np.sum(np.cross(e3(r), s.me.M @ e3(u)), 0); s.b = s.project(u, r) / s.e if s.e else 0 * u
        else: s.b = u / s.e
