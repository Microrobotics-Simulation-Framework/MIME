"""Free elastic body in 3-D in its mean rotating frame: 27-node bricks, 3x3x3 points, lumped mass, 4 volume numbers a cell.
Places r = X + e y, e = sqrt(softness). Forms of the convex step: H, F, T, C (order 1), C2 (order 2), E (true energy, not convex)."""
import numpy as np
NGT = 6
EPS = np.zeros((3, 3, 3))
for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): EPS[i, j, k] = 1; EPS[i, k, j] = -1
C3 = 1 / (3 * np.sqrt(3.0))

def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=w.dtype)
def cay(h):  # rotation of the half-turn vector h = dt W / 2
    H = hat(h); return np.eye(3, dtype=h.dtype) + (2 / (1 + h @ h)) * (H + H @ H)
def cof(G): return 0.5 * np.einsum('imn,jpq,...mp,...nq->...ij', EPS, EPS, G, G, optimize=True)
def cross2(G):  # second derivative of det: 9x9 a point
    return np.einsum('ikm,jln,...mn->...ijkl', EPS, EPS, G, optimize=True).reshape(G.shape[:-2] + (9, 9))
def phi(x):  # (x - ln(1+x)) / x^2
    s = np.abs(x) < 1e-2
    xs = np.where(s, x, 0); ser = 0.5 - xs / 3 + xs**2 / 4 - xs**3 / 5 + xs**4 / 6 - xs**5 / 7 + xs**6 / 8
    xl = np.where(s, 1, x); return np.where(s, ser, (xl - np.log1p(xl)) / xl**2).astype(np.asarray(x).dtype)

class Mesh:
    def __init__(m, n, size, dt=np.float64, mod=None, parts=(), rot=None):
        n = np.array(n); size = np.array(size, float); h = size / n; N = 2 * n + 1
        ax = [np.linspace(-size[a] / 2, size[a] / 2, N[a]) for a in range(3)]
        X = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
        idx = np.arange(len(X)).reshape(N)
        m.cells = np.array([idx[2*i:2*i+3, 2*j:2*j+3, 2*k:2*k+3].ravel() for i in range(n[0]) for j in range(n[1]) for k in range(n[2])])
        g, wg = np.polynomial.legendre.leggauss(3)
        L = lambda t: np.array([t * (t - 1) / 2, 1 - t * t, t * (t + 1) / 2]); dL = lambda t: np.array([t - .5, -2 * t, t + .5])
        dN, w, psi = [], [], []
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    l = [L(g[a]), L(g[b]), L(g[c])]; d = [dL(g[a]), dL(g[b]), dL(g[c])]
                    dN.append(np.stack([np.einsum('i,j,k->ijk', d[0], l[1], l[2]).ravel() * 2 / h[0], np.einsum('i,j,k->ijk', l[0], d[1], l[2]).ravel() * 2 / h[1],
                                        np.einsum('i,j,k->ijk', l[0], l[1], d[2]).ravel() * 2 / h[2]], -1))
                    w.append(wg[a] * wg[b] * wg[c] * h.prod() / 8); psi.append([1, g[a] * 3**.5, g[b] * 3**.5, g[c] * 3**.5])
        m.dN = np.array(dN).astype(dt); m.w = np.array(w).astype(dt); m.psi = (np.array(psi) / h.prod()**.5).astype(dt)
        s = np.array([1, 4, 1]) / 6; lum = np.einsum('i,j,k->ijk', s, s, s).ravel() * h.prod()
        mass = np.zeros(len(X)); np.add.at(mass, m.cells.ravel(), np.tile(lum, len(m.cells)))
        X = X - (mass @ X) / mass.sum(); m.X = X.astype(dt); m.m = mass.astype(dt); m.T = dt; m.n = len(X); m.nc = len(m.cells); m.h = h
        cen = X[m.cells].mean(1); m.cen = cen
        m.mod = (np.ones((m.nc, 27)) if mod is None else np.stack([mod(X[c].T @ np.einsum('gi->gi', m.shape(g)).T if 0 else cen[i]) * np.ones(27) for i, c in enumerate(m.cells)])).astype(dt)
        m.dof = (m.cells[:, :, None] * 3 + np.arange(3)).reshape(m.nc, 81)
        # B9[g, 9, 81]: D_iJ = sum_a dy_ai dN_aJ
        m.B9 = np.einsum('gaJ,ik->giJak', m.dN, np.eye(3)).reshape(27, 9, 81).astype(dt)
        m.parts = [np.array(p) for p in parts]; free = np.ones(m.n, bool)
        for p in m.parts: free[p] = False
        m.free = np.flatnonzero(free)
        m.act = np.array([not any(np.isin(c, p).all() for p in m.parts) for c in m.cells])
    def grad(m, y): return np.einsum('cai,gaJ->cgiJ', y[m.cells], m.dN, optimize=True)

def inertia(m, r):
    return (np.einsum('a,ai,ai', m, r, r) * np.eye(3, dtype=r.dtype) - np.einsum('a,ai,aj->ij', m, r, r))

class Body:
    def __init__(b, mesh, softness, K, form, dt, y=None, v=None, Om=(0, 0, 1.), L=None, midcof=False, tol=None, maxit=60, fixedpoint=False, mixed=False):
        b.fixedpoint = fixedpoint; T = mesh.T; b.M = mesh; b.s = T(softness); b.e = T(np.sqrt(softness)); b.K = K; b.form = form; b.dt = T(dt); b.midcof = midcof
        b.inf = np.isinf(K); b.mixed = b.inf or (mixed and form in ('C', 'C2')); b.y = (np.zeros((mesh.n, 3)) if y is None else y).astype(T); b.Q = np.eye(3, dtype=T)
        r = b.r(b.y); b.L = (inertia(mesh.m, r) @ np.array(Om, T)) if L is None else np.array(L, T)
        b.p = np.zeros((mesh.nc, 4), T); b.ng = 3 * len(mesh.free) + 6 * len(mesh.parts); b.tol = tol or (1e-11 if T is np.float64 else 2e-6); b.maxit = maxit
        v = np.zeros((mesh.n, 3), T) if v is None else np.array(v, T); b.g = np.zeros(b.ng, T)
        b.Bm(r); A = b.Mg(b.B); b.g = np.linalg.solve(A, b.B.T @ (np.repeat(mesh.m, 3) * v.ravel())); b.g = b.project(b.g, r)
        b.its = 0; b.rise_state = None
    def r(b, y): return b.M.X + b.e * y
    def Bm(b, r):  # generalized rates -> nodal scaled rates, arms from places r
        m = b.M; B = np.zeros((3 * m.n, b.ng), m.T); nf = len(m.free)
        for k in range(3): B[3 * m.free + k, 3 * np.arange(nf) + k] = 1
        for q, p in enumerate(m.parts):
            c = m.m[p] @ r[p] / m.m[p].sum(); o = 3 * nf + 6 * q
            for a in p:
                B[3*a:3*a+3, o:o+3] = np.eye(3); B[3*a:3*a+3, o+3:o+6] = -hat(r[a] - c)
        b.B = B; b.id = len(m.parts) == 0; return B
    def Mg(b, B): return (B.T * np.repeat(b.M.m, 3)) @ B
    def gauge(b, r, B):
        m = b.M; R = np.zeros((6, 3 * m.n), m.T)
        for k in range(3): R[k, k::3] = m.m
        for a in range(m.n): R[3:, 3*a:3*a+3] = m.m[a] * hat(r[a])
        return R @ B
    def project(b, g, r):
        B = b.Bm(r); A = b.Mg(B); R = b.gauge(r, B); Z = np.linalg.solve(A, R.T); return g - Z @ np.linalg.solve(R @ Z, R @ g)
    # ---- energies
    def vol(b, y):  # projected scaled volume change per cell, and pieces
        H = b.M.grad(y); G = np.eye(3, dtype=b.M.T) + b.e * H; Np = b.Np(H); 
        tr = np.trace(H, axis1=-2, axis2=-1); q = .5 * (tr**2 - np.einsum('...ij,...ji', H, H)); d = np.linalg.det(H.astype(float)).astype(b.M.T)
        j = tr + b.e * q + b.e**2 * d; return H, G, Np, j, q + b.e * d, np.einsum('g,gk,cg->ck', b.M.w, b.M.psi, j, optimize=True)
    def Np(b, H):
        tr = np.trace(H, axis1=-2, axis2=-1); return tr[..., None, None] * np.eye(3, dtype=b.M.T) - np.swapaxes(H, -1, -2) + b.e * cof(H)
    def Wel(b, y):
        H, G, Np, j, N, th = b.vol(y); w = b.M.w * b.M.mod * b.M.act[:, None]
        E = np.sum(w * (.5 * np.einsum('...ij,...ij', H, H) - N + phi(b.e * j) * j**2))
        if not b.inf: E += .5 * b.K * np.sum(b.M.mod[:, :1] * b.M.act[:, None] * th**2)
        return E
    def energy(b):
        r = b.r(b.y); B = b.Bm(r); v = B @ b.g; kin = .5 * b.s * np.sum(np.repeat(b.M.m, 3) * v**2); I = inertia(b.M.m, r)
        rot = .5 * b.L @ np.linalg.solve(I, b.L); return float(rot), float(kin), float(b.Wel(b.y))
    # ---- outside moves
    def outside(b, dt):
        m = b.M; r = b.r(b.y); I = inertia(m.m, r); Ii = np.linalg.inv(I); W = Ii @ b.L
        if b.fixedpoint:
            for k in range(60):
                L1 = cay(-.5 * dt * W) @ b.L; Wn = Ii @ (.5 * (b.L + L1)); d = np.abs(Wn - W).max(); W = Wn
                if d <= 4 * np.finfo(m.T).eps * np.abs(W).max(): break
        else:  # Newton for the mean momentum: Lm + (dt/2) (Ii Lm) x Lm = L0
            Lm = b.L.copy(); I3 = np.eye(3, dtype=m.T); fr = lambda q: q + .5 * dt * np.cross(Ii @ q, q) - b.L
            for k in range(60):
                f0 = fr(Lm); st = -np.linalg.solve(I3 + .5 * dt * (hat(Ii @ Lm) - hat(Lm) @ Ii), f0); al = 1.
                while al > 1e-3 and np.linalg.norm(fr(Lm + m.T(al) * st)) > np.linalg.norm(f0) * (1 - .1 * al) + 8 * np.finfo(m.T).eps * np.linalg.norm(b.L): al /= 2
                Lm = Lm + m.T(al) * st
                if np.abs(st).max() <= 4 * np.finfo(m.T).eps * np.abs(b.L).max(): break
            W = Ii @ Lm; d = np.abs(fr(Lm)).max() / np.abs(b.L).max()
        b.turn = (k + 1, float(d)); b.axial = float(dt * np.linalg.norm(b.L) / np.linalg.eigvalsh(I)[0])
        C = cay(.5 * dt * W); b.Q = b.Q @ C; b.L = C.T @ b.L
        if b.s == 0 and not m.parts: return
        B = b.Bm(r); A = b.Mg(B); W3 = np.zeros_like(B); hW = hat(W); mm = m.m[:, None, None]
        BB = B.reshape(m.n, 3, -1); S = np.einsum('aig,ij,ajh->gh', BB * mm, 2 * hW, BB, optimize=True) if not b.id else None
        if b.id:
            S = np.zeros((b.ng, b.ng), m.T)
            for a in range(m.n): S[3*a:3*a+3, 3*a:3*a+3] = 2 * m.m[a] * hW
        nf = 3 * len(m.free)
        for q, p in enumerate(m.parts):
            c = m.m[p] @ r[p] / m.m[p].sum(); Ip = inertia(m.m[p], r[p] - c); o = nf + 6 * q + 3; S[o:o+3, o:o+3] -= b.e * hat(Ip @ b.g[o:o+3])
        R = b.gauge(r, B); n = b.ng
        KK = np.block([[A + .5 * dt * S, R.T], [R, np.zeros((6, 6), m.T)]]); rhs = np.concatenate([(A - .5 * dt * S) @ b.g, np.zeros(6, m.T)])
        b.g = np.linalg.solve(KK, rhs)[:n]
    # ---- the solve
    def step(b):
        m = b.M; T = m.T; two = b.form == 'C2'
        if two: b.outside(b.dt / 2)
        else: b.outside(b.dt)
        dt = b.dt; e = b.e; y0 = b.y; r0 = b.r(y0); I0 = inertia(m.m, r0); L = b.L; gs = b.g; B0 = b.Bm(r0).copy()
        A0 = b.Mg(B0) * (b.s / dt**2) * (2 if two else 1); R0 = b.gauge(r0, B0)
        H0, G0, Np0, j0, _, th0 = b.vol(y0); cof0 = np.eye(3, dtype=T) + e * Np0; act = b.M.act; w = (m.w * m.mod)[act]; km = m.mod[act][:, 0]
        H0, G0, Np0, j0, th0, cof0 = (a[act] for a in (H0, G0, Np0, j0, th0, cof0)); nc = len(w); dof = m.dof[act]; f = b.form
        nn = 3 * m.n; d = dt * gs if m.parts or 1 else 0; d = d.copy(); fc = f in ('C', 'C2'); lag = fc or bool(m.parts)
        Lb = (H0 - Np0).reshape(nc, 27, 9); c0v = cof0.reshape(nc, 27, 9)
        ps = j0 / (1 + e * j0); ptil = th0 * b.K if not b.inf else b.p[act]; pk = np.einsum('gk,ck->cg', m.psi, ptil)
        if f in 'HFT' and not fc:
            A2 = .5 * cross2(G0); I9 = np.eye(9, dtype=T)
            def pos(Mx):
                l, V = np.linalg.eigh(Mx); return np.einsum('...ik,...k,...jk->...ij', V, np.maximum(l, 0), V, optimize=True)
            if f == 'H': Nq = pos(-A2); 
            if f == 'F': M1 = pos(.5 * I9 - A2); Nm = pos(-A2); Nm2 = pos(A2)
            if f == 'T': cc = 1 - e * (ps + pk); M1 = pos(.5 * I9 - cc[..., None, None] * A2)
        if not fc and f != 'E':
            cs = cof0
            if b.midcof: cs = cof(G0 + .5 * e * m.grad((B0 @ d).reshape(-1, 3))[act])
            cv = cs.reshape(nc, 27, 9)
        def dot(a, c): return np.einsum('...i,...i', a, c)
        def outer(a, c): return a[..., :, None] * c[..., None, :]
        g3, w3 = np.polynomial.legendre.leggauss(NGT); ts = (.5 * (g3 + 1)).astype(T); ws = (.5 * w3).astype(T)
        def local(D, Gm, hess=True):
            """value, gradient 9, matrix 9x9 a point (soft part)"""
            n2 = dot(D, D); nr = np.sqrt(n2); nri = 1 / np.where(nr > 0, nr, 1)
            if fc:
                A_0 = H0 + np.swapaxes(H0, -1, -2) + e * np.einsum('...ki,...kj->...ij', H0, H0)
                S2 = np.einsum('...ki,...kj->...ij', Gm, D.reshape(H0.shape)); dA = S2 + np.swapaxes(S2, -1, -2)
                g = 0; K = 0
                tt, ww = (ts, ws) if two else (np.ones(1, T), np.ones(1, T))
                if two:  # mean slope of the soft law over the step, closed form
                    C0i = np.linalg.inv(np.eye(3, dtype=T) + e * A_0); S0 = .5 * C0i @ A_0; Lc = np.linalg.cholesky(np.eye(3, dtype=T) + e * A_0); Li = np.linalg.inv(Lc); LiT = np.swapaxes(Li, -1, -2)
                    Ms = Li @ dA @ LiT; mu, U = np.linalg.eigh(.5 * (Ms + np.swapaxes(Ms, -1, -2))); bad = 1 + e * mu <= 0; mu = np.where(bad, 0, mu)
                    P0 = LiT @ U; S = S0 + .5 * np.einsum('...ik,...k,...jk->...ij', P0, mu * phi(e * mu), P0); g = 2 * Gm @ (.5 * (S + np.swapaxes(S, -1, -2)))
                for t, wt in zip(tt, ww):
                    At = A_0 + t * dA; Ci = np.linalg.inv(np.eye(3, dtype=T) + e * At); S = .5 * Ci @ At; S = .5 * (S + np.swapaxes(S, -1, -2))
                    if not two: g = g + wt * 2 * Gm @ S
                    P = np.einsum('...ip,...pq->...iq', Gm, Ci)  # Gm Ci
                    Q_ = np.einsum('...ip,...kp->...ik', P, Gm)
                    K = K + wt * t * (np.einsum('...ik,...jl->...ijkl', Q_, Ci) + np.einsum('...il,...kj->...ijkl', P, P)) 
                return None, g.reshape(nc, 27, 9), K.reshape(nc, 27, 9, 9)
            if f == 'E':
                H = H0 + D.reshape(H0.shape); G = G0 + e * D.reshape(H0.shape); Np = b.Np(H); cf = np.eye(3, dtype=T) + e * Np; tr = np.trace(H, axis1=-2, axis2=-1)
                N = .5 * (tr**2 - np.einsum('...ij,...ji', H, H)) + e * np.linalg.det(H); j = tr + e * N; v1 = j / (1 + e * j)
                th = th0 * 0 + np.einsum('g,gk,cg->ck', m.w, m.psi, j); pp = (b.K * th if not b.inf else pcur[0]); pg = np.einsum('gk,ck->cg', m.psi, pp)
                cfv = cf.reshape(nc, 27, 9); g = (H - Np).reshape(nc, 27, 9) + v1[..., None] * cfv
                K = np.eye(9, dtype=T) - (1 - e * (v1 + pg))[..., None, None] * cross2(G) + (1 / (1 + e * j)**2)[..., None, None] * outer(cfv, cfv)
                return .5 * dot(H.reshape(nc, 27, 9), H.reshape(nc, 27, 9)) - N + phi(e * j) * j**2, g, K, cfv, th, pg
            def cub(c):
                return c * n2 * nr, 3 * c[..., None] * nr[..., None] * D, 3 * c[..., None, None] * (nr[..., None, None] * I9 + nri[..., None, None] * outer(D, D))
            one = np.ones_like(n2); vs = lambda j: phi(e * j) * j**2; v1 = lambda j: j / (1 + e * j); v2 = lambda j: 1 / (1 + e * j)**2
            c, gc, Kc = cub(C3 * e * (np.abs(cc) if f == 'T' else one))
            val = dot(Lb, D) + c; g = Lb + gc; K = Kc
            def add(j, dj, Hj, sel):
                nonlocal val, g, K
                sj = np.where(sel, j, 0); val = val + vs(sj); g = g + v1(sj)[..., None] * dj; K = K + (sel * v2(sj))[..., None, None] * outer(dj, dj) + v1(sj)[..., None, None] * Hj
            if f == 'H':
                ND = np.einsum('...ij,...j', Nq, D); val = val + .5 * n2 + dot(D, ND); g = g + D + 2 * ND; K = K + I9 + 2 * Nq
                c2, g2, K2 = cub(C3 * e * one); jl = j0 + dot(c0v, D) - e * (dot(D, ND) + c2); add(jl, c0v - e * (2 * ND + g2), -e * (2 * Nq + K2), True)
            else:
                MD = np.einsum('...ij,...j', M1, D); val = val + dot(D, MD); g = g + 2 * MD; K = K + 2 * M1
                if f == 'F':
                    c2, g2, K2 = cub(C3 * e * one); ND = np.einsum('...ij,...j', Nm, D); jl = j0 + dot(c0v, D) - e * (dot(D, ND) + c2); add(jl, c0v - e * (2 * ND + g2), -e * (2 * Nm + K2), jl <= 0)
                    ND = np.einsum('...ij,...j', Nm2, D); ju = j0 + dot(c0v, D) + e * (dot(D, ND) + c2); add(ju, c0v + e * (2 * ND + g2), e * (2 * Nm2 + K2), ju > 0)
                else:
                    t = j0 + dot(cv, D); val = val + dot((ps + pk)[..., None] * c0v, D) + vs(t) - vs(j0) - ps * (t - j0)
                    g = g + (ps + pk)[..., None] * c0v + (v1(t) - ps)[..., None] * cv; K = K + v2(t)[..., None, None] * outer(cv, cv)
            return val, g, K
        pcur = [ptil * 1]; conv = False; its = 0
        def assemble(d, Bm, rm, full=True):
            dy = (Bm @ d).reshape(-1, 3); D = m.grad(dy)[act].reshape(nc, 27, 9); Gm = G0 + .5 * e * D.reshape(H0.shape)
            out = local(D, Gm); val, g, K = out[:3]; vv = None
            if fc: cv_ = cof0 + .5 * e * cross_mat(G0, D.reshape(H0.shape)) + e * e / 3 * cof(D.reshape(H0.shape)); cv_ = cv_.reshape(nc, 27, 9)
            elif f == 'E': cv_ = out[3]
            else: cv_ = cv
            Vr = np.einsum('g,gk,cgi,gia->cka', m.w, m.psi, cv_, m.B9, optimize=True)  # 4 rows a cell
            th = out[4] if f == 'E' else th0 + np.einsum('cka,ca->ck', Vr, dy.ravel()[dof])
            fe = np.einsum('cg,cgi,gia->ca', w, g, m.B9, optimize=True)
            Ke = np.einsum('gia,cgib->cab', m.B9, np.einsum('cg,cgij,gjb->cgib', w, K, m.B9, optimize=True), optimize=True)
            if not b.mixed:
                pf = b.K * (.5 * (th0 + th) if two else th); 
                if f == 'T': pf = b.K * (th - th0)
                fe = fe + km[:, None] * np.einsum('ck,cka->ca', pf, Vr); Ke = Ke + (km * b.K * (.5 if two else 1))[:, None, None] * np.einsum('cka,ckb->cab', Vr, Vr)
            F = np.zeros(nn, T); np.add.at(F, dof.ravel(), fe.ravel()); KK = np.zeros((nn, nn), T)
            np.add.at(KK, (np.repeat(dof, 81, 1).ravel(), np.tile(dof, (1, 81)).ravel()), Ke.ravel())
            # turning energy, convex in the inertia
            rx = rm if fc else r0; mm = m.m; tr = 2 * e * np.einsum('a,ai,ai', mm, rx, dy); X_ = e * np.einsum('a,ai,aj->ij', mm, rx, dy); dI = tr * np.eye(3, dtype=T) - X_ - X_.T
            tt, ww = (ts, ws) if two else (np.ones(1, T), np.ones(1, T)); rot = 0
            for t, wt in zip(tt, ww):
                Ii = np.linalg.inv(I0 + t * dI); o = Ii @ L; rot = .5 * L @ o
                F -= wt * (e * mm[:, None] * ((o @ o) * rx - np.outer(rx @ o, o))).ravel()
                Jm = e * mm[:, None, None] * (2 * o[None, :, None] * rx[:, None, :] - rx[:, :, None] * o[None, None, :] - (rx @ o)[:, None, None] * np.eye(3, dtype=T))
                Jm = Jm.transpose(1, 0, 2).reshape(3, nn); KK += wt * t * Jm.T @ Ii @ Jm
            x = d - dt * gs; gr = A0 @ x + Bm.T @ F; HH = A0 + (KK if b.id else Bm.T @ KK @ Bm)
            obj = None
            if val is not None:
                kv = 0 if b.inf else (.5 * b.K * np.sum(km[:, None] * (th - th0)**2) if f == 'T' else .5 * b.K * np.sum(km[:, None] * th**2))
                obj = .5 * x @ A0 @ x + np.sum(w * val) + kv + rot
            Vg = None
            if b.mixed:
                Vg = np.zeros((nc * 4, nn), T)
                for c in range(nc): Vg[4*c:4*c+4, dof[c]] = Vr[c]
                Vg = Vg if b.id else Vg @ Bm
            return obj, gr, HH, Vg, th
        Bm = B0; rm = r0; dd_old = np.inf; lam = np.zeros(6 + (4 * nc if b.mixed else 0), T); prev = None
        for its in range(1, b.maxit + 1):
            if lag:
                dy = (Bm @ d).reshape(-1, 3); rm = r0 + .5 * e * dy
                if m.parts: Bm = b.Bm(rm).copy(); dy = (Bm @ d).reshape(-1, 3); rm = r0 + .5 * e * dy
            obj, gr, HH, Vg, th = assemble(d, Bm, rm)
            R = b.gauge(rm, Bm) if two else R0
            C = R if Vg is None else np.vstack([R, Vg]); rc = R @ d if Vg is None else np.concatenate([R @ d, th.ravel()])
            nC = len(C); sc = np.abs(np.diag(HH)).max(); Cs = C.copy(); 
            low = np.zeros((nC, nC), T)
            if b.mixed and not b.inf:  # pressure as unknown: V d + th0 = p / K, or the mean of start and end = p / K
                ff = 2 if two else 1; low[np.arange(6, nC), np.arange(6, nC)] = -ff / (b.K * np.repeat(km, 4)); rc = np.concatenate([R @ d, (th + (th0 if two else 0)).ravel()])
            KKT = np.block([[HH, Cs.T], [Cs, low]]); sol = np.linalg.solve(KKT, -np.concatenate([gr, rc])); step = sol[:b.ng]
            nd = np.abs(step).max(); size = np.abs(d + step).max() + np.abs(y0).max()
            al = T(1)
            if not lag and Vg is None and obj is not None:
                for _ in range(30):
                    o1 = assemble(d + al * step, Bm, rm)[0]
                    if np.isfinite(o1) and o1 <= obj + 1e-4 * al * (gr @ step) + 50 * np.finfo(T).eps * abs(obj): break
                    al = al / 2
            d = d + al * step
            if b.inf: pcur[0] = sol[b.ng + 6:].reshape(nc, 4)
            if nd <= b.tol * size or (its > 4 and nd <= 1e3 * b.tol * size and nd > .5 * dd_old): conv = True; break
            if not np.isfinite(nd) or nd > 1e8 * (1 + size): break
            dd_old = nd
        b.its = its; b.ok = conv; b.HH = HH; b.CC = C
        if lag and m.parts:
            dy = (Bm @ d).reshape(-1, 3); Bm = b.Bm(r0 + .5 * e * dy)
        b.y = y0 + (Bm @ d).reshape(-1, 3); g1 = d / dt
        t1 = b.vol(b.y)[5][act]; b.defect = 0. if b.inf else float(.5 * b.K * np.sum(km[:, None] * (t1 - th) * (t1 + th - (2 * th0 if f == 'T' else 0)))); b.dvol = float(b.e * np.abs(t1 - th).max())
        if two:
            gm = g1; g1 = 2 * g1 - gs
            for q in range(len(m.parts)):
                o = 3 * len(m.free) + 6 * q + 3; g1[o:o+3] = cay(.5 * dt * e * gm[o:o+3]) @ g1[o:o+3]
        if b.inf:
            p = np.zeros_like(b.p); p[act] = pcur[0] + (ptil if f == 'T' else 0); b.p = p
        r1 = b.r(b.y); b.g = b.project(g1, r1)
        if two: b.outside(b.dt / 2)
        return conv
    def mineig(b):
        q, _ = np.linalg.qr(b.CC.T.astype(float), mode='complete'); Z = q[:, len(b.CC):]; h = b.HH.astype(float); l = np.linalg.eigvalsh(Z.T @ h @ Z)
        return l[0], l[-1], np.abs(h - h.T).max() / np.abs(h).max()
    def places(b): return b.r(b.y) @ b.Q.T
    def vel(b):
        r = b.r(b.y); B = b.Bm(r); W = np.linalg.solve(inertia(b.M.m, r), b.L); return (np.cross(W, r) + b.e * (B @ b.g).reshape(-1, 3)) @ b.Q.T
    def Lspace(b): return np.einsum('a,ai->i', b.M.m, np.cross(b.places(), b.vel()))

def cross_mat(A, B): return np.einsum('imn,jpq,...mp,...nq->...ij', EPS, EPS, A, B, optimize=True)

def ref(mesh, softness, K, x, v, dt, n, every, fn):
    """independent: node places in space, velocity Verlet, true energy"""
    e = np.sqrt(softness); mm = mesh.m[:, None]; w = mesh.w * mesh.mod
    def acc(x):
        y = (x - mesh.X) / e; H = mesh.grad(y); G = np.eye(3) + e * H; cf = cof(G); J = np.einsum('...ij,...ij', G, cf) / 3
        P = (G - cf / J[..., None, None]) / e**2; th = np.einsum('g,gk,cg->ck', mesh.w, mesh.psi, (J - 1) / e**2)
        P = P * w[..., None, None] + (K * mesh.mod[:, :1] * mesh.w * np.einsum('gk,ck->cg', mesh.psi, th))[..., None, None] * cf
        f = np.einsum('cgiJ,gaJ->cai', P, mesh.dN, optimize=True); F = np.zeros_like(x); np.add.at(F, mesh.cells.ravel(), f.reshape(-1, 3)); return -F / mm
    a = acc(x); out = [fn(x, v)]
    for k in range(1, n + 1):
        v = v + .5 * dt * a; x = x + dt * v; a = acc(x); v = v + .5 * dt * a
        if k % every == 0: out.append(fn(x, v))
    return x, v, out
