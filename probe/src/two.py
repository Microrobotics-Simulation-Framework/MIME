"""Two stiff elastic bodies pressed together through a thin rough layer (closing-gap law), plane strain, implicit steps.
Unknowns: frames (rigid motions) + scaled deformation z of each body on its own mesh, displacement = sqrt(eps) z; eps = softness in units of density R^2 / step^2 over Young's modulus.
eps = 0: the bodies are rigid and z drops out. Frames: 'pair' = one for the pair + one for the upper body relative to the lower; 'own' = one a body.
Units: radius, density, step = 1. The gap is linear in the unknowns: facing points at the same x, vertical, exact outline + the mesh's own displacement (shape 'true') or straight mesh edges (shape 'poly')."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
import mesh, lawg
G4, W4 = np.polynomial.legendre.leggauss(4); G4 = .5 * (G4 + 1); W4 = .5 * W4
class Body:
    def __init__(b, kind, Hc, half, side, nu=.3, shift=0., grow=.15, Hmax=.12):
        X, T, nb, sh = mesh.make(kind, Hc, half, grow, Hmax, shift)
        if side < 0: X = X * [1, -1]; T = T[:, ::-1]
        b.X, b.T, b.nb, b.side, b.nu, b.kind = X, T, nb, side, nu, kind; b.shape = lambda x: side * sh(x); n = b.n = len(X); p = X[T]; d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; A = b.A = .5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); assert A.min() > 0
        g = b.g = np.stack([np.stack([p[:, j, 1] - p[:, k, 1], p[:, k, 0] - p[:, j, 0]], 1) for j, k in ((1, 2), (2, 0), (0, 1))], 1) / (2 * A)[:, None, None]
        mu = 1 / (2 * (1 + nu)); la = nu / ((1 + nu) * (1 - 2 * nu)); b.D = np.array([[la + 2 * mu, la, 0], [la, la + 2 * mu, 0], [0, 0, mu]]); B = np.zeros((len(T), 3, 6)); B[:, 0, 0::2] = g[:, :, 0]; B[:, 1, 1::2] = g[:, :, 1]; B[:, 2, 0::2] = g[:, :, 1]; B[:, 2, 1::2] = g[:, :, 0]; b.B = B
        dof = b.dof = np.stack([2 * T, 2 * T + 1], 2).reshape(-1, 6); k = np.einsum('t,tai,ab,tbj->tij', A, B, b.D, B); I = np.repeat(dof, 6, 1).ravel(); J = np.tile(dof, (1, 6)).ravel(); b.K = sp.csr_matrix((k.ravel(), (I, J)), (2 * n, 2 * n))
        m = np.einsum('t,ij->tij', A / 12, np.ones((3, 3)) + np.eye(3)); I = np.repeat(T, 3, 1).ravel(); J = np.tile(T, (1, 3)).ravel(); M1 = sp.csr_matrix((m.ravel(), (I, J)), (n, n)); b.M = sp.kron(M1, sp.eye(2)).tocsr(); w = np.asarray(M1.sum(1)).ravel(); b.m = w.sum(); b.c = w @ X / b.m; r = X - b.c
        R = np.zeros((2 * n, 3)); R[0::2, 0] = 1; R[1::2, 1] = 1; R[0::2, 2] = -r[:, 1]; R[1::2, 2] = r[:, 0]; b.R = R; b.I = R[:, 2] @ (b.M @ R[:, 2]); b.G = b.M @ R                       # gauge rows: no mean motion, no mean turn
        b.fy = np.zeros(2 * n); b.fy[1::2] = w                                                              # unit body force along y
    def face(b, xm):
        """face nodes towards the partner, sorted by x"""
        i = np.arange(b.nb); x, y = b.X[i].T; k = (abs(x) < min(xm + .45, .97)) & (abs(y) < (1. if b.kind != 'corner' else 1.2)); k &= abs(y - b.shape(np.clip(x, -1, 1))) < 1e-9; i = i[k]; return i[np.argsort(b.X[i, 0])]
class Pair:
    def __init__(s, up, lo, s_, p0, E, xm, shape='true', width=None, frames='pair'):
        """E: Young's modulus in units density R^2/step^2 (inf = rigid); s_, p0 in the same units"""
        s.up, s.lo, s.s, s.p0, s.eps, s.fr = up, lo, s_, p0, 0. if np.isinf(E) else 1 / E, frames; s.rigid = np.isinf(E); fu, fl = up.face(xm), lo.face(xm); xu, xl = up.X[fu, 0], lo.X[fl, 0]; a, c = max(-xm, xu[0], xl[0]), min(xm, xu[-1], xl[-1])
        xs = np.unique(np.r_[a, c, xu, xl]); xs = xs[(xs >= a) & (xs <= c)]; w = width or .5 * np.sqrt(s_ / 2); q = [];
        for u, v in zip(xs[:-1], xs[1:]):
            if v - u > 1e-13: k = int(np.ceil((v - u) / w)); q.append(np.linspace(u, v, k + 1)[:-1])
        xs = np.r_[np.concatenate(q), c]; h = np.diff(xs); s.xs = xs; s.x = (xs[:-1, None] + h[:, None] * G4).ravel(); s.w = (h[:, None] * W4).ravel(); s.nq = len(s.x)
        def hat(f, xf, n): j = np.clip(np.searchsorted(xf, s.x) - 1, 0, len(xf) - 2); t = (s.x - xf[j]) / (xf[j + 1] - xf[j]); I = np.arange(s.nq); return sp.csr_matrix((np.r_[1 - t, t], (np.r_[I, I], np.r_[2 * f[j] + 1, 2 * f[j + 1] + 1])), (s.nq, 2 * n)), (1 - t), t, j
        s.Nu, a1, a2, j = hat(fu, xu, up.n); yu = a1 * up.X[fu[j], 1] + a2 * up.X[fu[j + 1], 1]; s.Nl, a1, a2, j = hat(fl, xl, lo.n); yl = a1 * lo.X[fl[j], 1] + a2 * lo.X[fl[j + 1], 1]
        s.h = up.shape(s.x) - lo.shape(s.x) if shape == 'true' else yu - yl; one = np.ones(s.nq); z = 0 * one; s.gr = np.stack([z, one, s.x], 1)              # the relative motion (about the contact point) in the gap
        # body motions (centre x, y, turn) from the frame unknowns; frames turn about the contact point (0, 0)
        C = lambda b: np.array([[1, 0, -b.c[1]], [0, 1, b.c[0]], [0, 0, 1.]]); s.Ju, s.Jl = (np.hstack([C(up), C(up)]), np.hstack([C(lo), 0 * C(lo)])) if frames == 'pair' else (np.hstack([C(up), 0 * C(up)]), np.hstack([0 * C(lo), C(lo)]))
        s.Gq = np.hstack([0 * s.gr, s.gr]) if frames == 'pair' else np.hstack([s.gr, -s.gr]); s.Mq = s.Ju.T @ np.diag([up.m, up.m, up.I]) @ s.Ju + s.Jl.T @ np.diag([lo.m, lo.m, lo.I]) @ s.Jl
        s.nz = 0 if s.rigid else 2 * (up.n + lo.n); e = np.sqrt(s.eps)
        if not s.rigid:
            s.N = sp.hstack([s.Nu, -s.Nl]).tocsr(); s.K = sp.block_diag([up.K, lo.K]).tocsr(); s.Mz = sp.block_diag([up.M, lo.M]).tocsr(); s.Ga = sp.block_diag([sp.csr_matrix(up.G.T), sp.csr_matrix(lo.G.T)]).tocsr(); dg = 1 / np.sqrt(np.asarray(s.Ga.multiply(s.Ga).sum(1)).ravel()); s.Ga = sp.diags(dg) @ s.Ga
        s.A = sp.hstack([e * s.N, sp.csr_matrix(s.Gq)]).tocsr() if not s.rigid else sp.csr_matrix(s.Gq)                                                     # gap rate rows
        s.H0 = sp.block_diag([s.K + s.eps * s.Mz, sp.csr_matrix(s.Mq)]).tocsr() if not s.rigid else sp.csr_matrix(s.Mq); s.mu = 0.; s.Fh = None
    def load(s, F, Fc=(0., 0.)):
        """body forces: F squeezes (down on the upper, up on the lower), Fc on both (share of the mass)"""
        t = s.up.m + s.lo.m; f = np.zeros(s.nz + 6); fu, fl = np.array([Fc[0] * s.up.m / t, -F + Fc[1] * s.up.m / t, 0]), np.array([Fc[0] * s.lo.m / t, F + Fc[1] * s.lo.m / t, 0]); f[s.nz:] = s.Ju.T @ fu + s.Jl.T @ fl; return f                       # a uniform body force does no work on z (the gauge)
    def start(s, g0, dtype=np.float64): return dict(y=np.zeros(s.nz + 6, dtype), v=np.zeros(s.nz + 6, dtype), g00=g0)
    def cast(s, dt):
        s.dt = dt; s.A_, s.H0_, s.h_, s.w_ = s.A.astype(dt), s.H0.astype(dt), s.h.astype(dt), s.w.astype(dt); s.AT_ = s.A_.T.tocsr(); s.M_ = (sp.block_diag([s.eps * s.Mz, sp.csr_matrix(s.Mq)]) if not s.rigid else sp.csr_matrix(s.Mq)).tocsr().astype(dt); s.Ks_ = (sp.block_diag([s.K, sp.csr_matrix((6, 6))]) if not s.rigid else sp.csr_matrix((6, 6))).tocsr().astype(dt)
    def film(s, g, mu):
        """thin fluid film between the faces (Reynolds, start-of-step gap g at the points, no pressure at the ends): resistance of the gap's rate as rows C and matrix L, term C' L^-1 C"""
        n = len(s.xs); h = np.diff(s.xs); j = np.repeat(np.arange(n - 1), 4); t = np.tile(G4, n - 1); I = np.arange(s.nq); C = sp.csr_matrix((np.r_[s.w * (1 - t), s.w * t], (np.r_[j, j + 1], np.r_[I, I])), (n, s.nq)); c = np.bincount(j, s.w * g ** 3 / (12 * mu)) / h ** 2
        L = sp.diags([np.r_[c, 0] + np.r_[0, c], -c, -c], [0, 1, -1]).tocsc()[1:-1][:, 1:-1]; C = (C @ s.A).tocsr()[1:-1]; return C, L
    def set_film(s, st, mu):
        s.mu = mu; g = s.h + st['g00'] + s.A @ st['y'].astype(float); C, L = s.film(g, mu); k = np.flatnonzero(np.asarray(abs(C).sum(0)).ravel()); Cd = C[:, k].toarray(); D = Cd.T @ np.linalg.solve(L.toarray(), Cd); D = .5 * (D + D.T); I, J = np.repeat(k, len(k)), np.tile(k, len(k)); n = s.nz + 6; s.Fh = sp.csr_matrix((D.ravel(), (I, J)), (n, n)).astype(s.dt); s.C, s.L = C, L
    def linsolve(s, H, r):
        dt = s.dt; d = 1 / np.sqrt(H.diagonal()); n = H.shape[0]
        if s.rigid: L = H.toarray() * d[:, None] * d[None]; x = np.linalg.solve(L, d * r); x += np.linalg.solve(L, d * r - L @ x); return d * x
        D = sp.diags(d).astype(dt); S = (D @ H @ D).tocsr(); C = (sp.hstack([s.Ga, sp.csr_matrix((6, 6))]).astype(dt) @ D).tocsr(); c = 1 / np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); C = sp.diags(c).astype(dt) @ C
        B = sp.bmat([[S, C.T], [C, None]], format='csc').astype(dt); lu = spl.splu(B, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=.01, options=dict(SymmetricMode=True)); b = np.r_[d * r, np.zeros(6, dt)]; x = lu.solve(b)
        for _ in range(2): x = x + lu.solve(b - B @ x)
        s.fill = lu.nnz; return d * x[:n]
    def step(s, st, f, tol=None, nmax=120, inertia=True, log=False):
        """one implicit step: minimise kinetic + elastic + stored - work. state y: (scaled deformation, frame positions since the start). guarded Newton"""
        dt = s.dt; tol = tol or (1e-9 if dt == np.float64 else 1e-5); g00 = st['g00']; y0, v = st['y'], st['v']; f = f.astype(dt); d = np.zeros_like(y0); s1, p0 = dt(s.s), dt(s.p0); base = s.h_ + dt(g00) + s.A_ @ y0; H0 = s.H0_ if s.Fh is None else s.H0_ + s.Fh; my = s.M_ @ v if inertia else 0 * y0; e0 = s.Ks_ @ y0; it = 0; stall = 0; last = np.inf; gap = base; rows = []
        while it < nmax:
            z = gap / s1; P = lawg.pressure(z); r = f + my - H0 @ d - e0 + s.AT_ @ (p0 * s.w_ * P); k = p0 / s1 * s.w_ * P * (1 + P)
            H = H0 + s.AT_ @ sp.diags(k) @ s.A_; q = s.linsolve(H.tocsr(), r); dg = s.A_ @ q; neg = dg < 0; al = 1.
            if neg.any(): al = min(1., .9 * float((-gap[neg] / dg[neg]).min()))
            sl0 = float(r @ q)
            while True:                                                                                    # guard on the slope along the line
                gn = gap + dt(al) * dg; dn = d + dt(al) * q; rn = f + my - H0 @ dn - e0 + s.AT_ @ (p0 * s.w_ * lawg.pressure(gn / s1)); sl = float(rn @ q)
                if sl > -.5 * abs(sl0) or al < 1e-6: break
                al *= .5
            d = dn; gap = base + s.A_ @ d; it += 1; mv = float(np.abs(dg).max() / s.s); rel = float(np.abs(dg / gap).max()); rows.append((mv, al))
            if log: print(it, 'move/s %.2e al %.2e rel %.2e gmin/s %.4f' % (mv, al, rel, gap.min() / s.s))
            if al > .99 and rel < tol: break
            if al > .99 and rel < 1e-2 and rel > .5 * last: stall += 1                                      # rounding floor reached
            if stall >= 2: break
            last = min(last, rel) if al > .99 else np.inf
        y = y0 + d; return dict(y=y, v=d.copy(), g00=g00), it, rows
    # ---------- numbers ----------
    def out(s, st):
        y = st['y'].astype(float); v = st['v'].astype(float); g = s.h + st['g00'] + s.A @ y; P = s.p0 * lawg.pressure(g / s.s); F = s.w @ P; xc = s.w @ (P * s.x) / F; qr = y[s.nz:]; rel = qr[3:] if s.fr == 'pair' else qr[:3] - qr[3:]; c = np.argsort(abs(s.x))[:8]
        o = dict(load=float(F), approach=float(-(rel[1] + st['g00'])), rel=rel.tolist(), pair=(qr[:3] if s.fr == 'pair' else qr[3:]).tolist(), width=float(2 * np.sqrt(s.w @ (P * (s.x - xc) ** 2) / F)), peak=float(P.max()), pc=float(P[c].mean()), gmin=float(g.min() / s.s), xc=float(xc), stored=float(s.p0 * s.s * (s.w @ lawg.stored(g / s.s))), kin=float(.5 * v[s.nz:] @ s.Mq @ v[s.nz:]), el=0., tau=float('nan'))
        if s.rigid: return o
        zz = y[:s.nz]; o['el'] = float(.5 * zz @ (s.K @ zz)); o['kin'] += float(.5 * s.eps * v[:s.nz] @ (s.Mz @ v[:s.nz])); S, xy = s.stress(zz[:2 * s.up.n], s.up); t = np.sqrt((.5 * (S[:, 0] - S[:, 1])) ** 2 + S[:, 2] ** 2); w = o['width']; k = (abs(xy[:, 0]) < .5 * w) & (xy[:, 1] < 3 * w)
        if k.any(): o['tau'] = float(t[k].max()); o['tau_y'] = float(xy[k][t[k].argmax(), 1])                 # largest shear stress under the patch
        return o
    def stress(s, z, b):
        """stress = E D B (sqrt(eps) z) at triangle centres"""
        return np.einsum('ab,tbj,tj->ta', b.D, b.B, z[b.dof]) / np.sqrt(s.eps), b.X[b.T].mean(1)
    def spread(s, st, twin, C=None):
        """what a rigid run ignores, printed by the rigid run itself: one solve of the elastic twin (same meshes) under the rigid run's own pressure; the gap change at the centre of
        pressure less its pressure-weighted mean, over s"""
        g = s.h + st['g00'] + s.A @ st['y'].astype(float); f = s.w * s.p0 * lawg.pressure(g / s.s); q = twin.linsolve(sp.block_diag([twin.K, sp.eye(6)]).tocsr(), np.r_[np.sqrt(twin.eps) * (twin.N.T @ f), np.zeros(6)]); d = np.sqrt(twin.eps) * (twin.N @ q[:twin.nz]) + (0 if C is None else C @ f); m = f @ d / f.sum(); return float((d[np.argsort(abs(s.x))[:8]].mean() - m) / s.s), float(m / s.s)
    def count(s, st, layer=True, film=False, tol=1e-10, nmax=4000, layer_on=True):
        """conjugate-gradient steps on the deformation, everything else (frames, film) eliminated exactly; preconditioner: solid + frames, with or without the layer, with or without the film"""
        nz = s.nz; g = s.h + st['g00'] + s.A @ st['y']; P = lawg.pressure(g / s.s); D = sp.diags(s.p0 / s.s * s.w * P * (1 + P)); Lk = (s.A.T @ D @ s.A) * (1. if layer_on else 0.); F = s.Fh if s.Fh is not None else 0 * s.H0; Hall = (s.H0 + Lk + F).tocsr(); Hp = (s.H0 + (Lk if layer else 0 * Lk) + (F if film else 0 * F)).tocsr()
        iz, iq = np.arange(nz), np.arange(nz, nz + 6); Hqq = Hall[iq][:, iq].toarray(); Hzq = Hall[iz][:, iq].toarray(); Hzz = Hall[iz][:, iz]; Q = np.linalg.qr(s.Ga[:, :nz].toarray().T)[0]; proj = lambda z: z - Q @ (Q.T @ z); X = np.linalg.solve(Hqq, Hzq.T); S = lambda p: Hzz @ p - Hzq @ (X @ p)
        d = 1 / np.sqrt(Hp.diagonal()); Dd = sp.diags(d); C = sp.hstack([s.Ga, sp.csr_matrix((6, 6))]) @ Dd; B = sp.bmat([[Dd @ Hp @ Dd, C.T], [C, None]], format='csc'); lu = spl.splu(B, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=.01, options=dict(SymmetricMode=True)); pre = lambda r: proj(d[:nz] * lu.solve(np.r_[d[:nz] * r, np.zeros(12)])[:nz])
        r = proj(np.random.default_rng(1).normal(size=nz) * np.sqrt(Hzz.diagonal())); n0 = np.linalg.norm(r); z = pre(r); p = z; rz = r @ z; k = 0
        while k < nmax:
            k += 1; q = proj(S(p)); a = rz / (p @ q); r = r - a * q
            if np.linalg.norm(r) < tol * n0: return k
            z = pre(r); r2 = r @ z; p = z + r2 / rz * p; rz = r2
        return -k
