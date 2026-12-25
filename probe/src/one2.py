"""One step scheme for a solid of any softness (0 = rigid) in a 2-D fluid on a fixed lattice that ends at the solid's face.
Order of a step: solve on the present region (volume rows as constraint) - move - transport on that region (skew, relative velocity) - carry by the face's displacement to the new region."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, reg, solid as So, lawc
from pypardiso import PyPardisoSolver
class LU:
    def __init__(s, A, ref=2): s.A = A.tocsr(); s.A.sort_indices(); s.p = PyPardisoSolver(mtype=11); s.p.set_iparm(8, 4) if False else None; s.p.factorize(s.A); s.ref = ref
    def solve(s, b, B=None):
        """B: the matrix to refine against"""
        B = s.A if B is None else B; b = np.asfortranarray(b); x = s.p.solve(s.A, b).reshape(b.shape)
        for _ in range(s.ref): x = x + s.p.solve(s.A, np.asfortranarray(b - B @ x)).reshape(b.shape)
        s.err = float(np.abs(b - B @ x).max() / max(np.abs(b).max(), 1e-300)); return x
    def free(s): s.p.free_memory(everything=True)
class Fluid:
    def __init__(s, mesh, rho, mu, keep=None):
        m = s.m = mesh; s.rho, s.mu = rho, mu; nx, ny = m.nx, m.ny; Ny = 2 * ny + 1; n = s.n = (2 * nx + 1) * Ny; nf = m.nf; s.N = n + nf + 3; s.nx_ = nf; c = m.cell; a, b = np.meshgrid(np.arange(3), np.arange(3), indexing='ij'); a, b = a.ravel(), b.ravel()
        k = m.K[:, 0] if hasattr(m, 'K') else None; s.kk = m.kk if k is None else np.stack([np.where(k < 0, nf, k), np.where(k < 0, nf, (k + 1) % nf)], 1); s.D = np.concatenate([(2 * c[:, :1] + a) * Ny + 2 * c[:, 1:] + b, n + np.where(s.kk == nf, nf + 2, s.kk), np.tile([n + nf, n + nf + 1], (len(c), 1))], 1); s.I, s.J = np.repeat(s.D, 13, 1).ravel(), np.tile(s.D, 13).ravel()
        z = np.zeros((1, 1, 2)); M, R, I = reg.local(m.P, m.S, c, m.A, m.h, reg.LQ, reg.WQ, False, z, np.zeros((1, 2, 2)))
        
        if keep is not None: M, R, I = M * keep[:, None, None, None], R * keep[:, None, None, None], I * keep[:, None]          # only some cells (for a preconditioner)
        U = [s.mat(M[:, q]) for q in range(4)]; g = np.arange(n); wall = (g // Ny == 0) | (g // Ny == 2 * nx) | (g % Ny == 0) | (g % Ny == Ny - 1); d = U[0].diagonal()[:n]; s.act = np.flatnonzero((d > 0) & ~wall); na = s.na = len(s.act)
        s.Tr = sp.csr_matrix((np.ones(na + nf + 2), (np.r_[s.act, n + np.arange(nf + 2)], np.arange(na + nf + 2))), (s.N, na + nf + 2))          # active functions and face nodes -> all functions
        s.Mw = (s.Tr.T @ U[0] @ s.Tr).tocsr(); K = [s.Tr.T @ q @ s.Tr for q in U[1:]]; nc = nx * ny; r = (c[:, 0] * ny + c[:, 1]) * 3; ri = np.repeat(r[:, None] + np.arange(3), 13, 1).ravel(); ci = np.tile(s.D, 3).ravel()
        B = [sp.csr_matrix((R[..., q].ravel(), (ri, ci)), (3 * nc, s.N)) @ s.Tr for q in (0, 1)]; vol = np.bincount((r[:, None] + np.arange(3)).ravel(), I[:, 13:].ravel(), 3 * nc); s.int = s.Tr.T @ np.bincount(s.D.ravel(), I[:, :13].ravel(), s.N); s.area = vol[0::3].sum()
        A = lambda dt: (rho * sp.block_diag([s.Mw, s.Mw]) + dt * mu * s.V).tocsr(); s.V = sp.bmat([[2 * K[0] + K[1], K[2]], [K[2].T, K[0] + 2 * K[1]]]).tocsr(); s.Aof = A
        w = na + nf + 2; s.w = w; nf = nf + 2; s.C_ = s.fit(); s.ia = np.r_[np.arange(na), w + np.arange(na)]; s.il = np.stack([na + np.arange(nf), w + na + np.arange(nf)], 1).ravel(); B = sp.hstack(B).tocsr(); s.Ba = B[:, s.ia]; BL = B[:, s.il].toarray() @ s.C_; s.flux = BL[0::3].sum(0); s.BLf = BL - np.outer(vol / s.area, s.flux); s.vol = vol
    tie = 1                                               # 0: shares of the face nodes only; 1: plus the face's own mean turn, so that a rigid turn is met exactly at any ring width; 2: plus its mean affine motion
    def fit(s):
        "face nodes' velocity (node, component) -> face nodes and the two fillers (columns of the mean velocity gradient)"
        Z = s.m.Z - s.m.Z.mean(0); nf = len(Z); C = np.zeros((2 * nf + 4, 2 * nf)); C[:2 * nf] = np.eye(2 * nf)
        if s.tie == 1: q = np.stack([-Z[:, 1], Z[:, 0]], 1).ravel() / (Z ** 2).sum(); C[2 * nf + 1] = q; C[2 * nf + 2] = -q
        if s.tie == 2: q = np.linalg.solve(Z.T @ Z, Z.T); C[2 * nf, 0::2] = C[2 * nf + 1, 1::2] = q[0]; C[2 * nf + 2, 0::2] = C[2 * nf + 3, 1::2] = q[1]
        return C
    def mat(s, M): return sp.csr_matrix((M.ravel(), (s.I, s.J)), (s.N, s.N))
    def setup(s, dt):
        A = s.Aof(dt); Aa = A[s.ia]; s.Aaa = Aa[:, s.ia]; s.AaL = Aa[:, s.il].toarray() @ s.C_; s.ALL = s.C_.T @ A[s.il][:, s.il].toarray() @ s.C_; d = s.Aaa.diagonal(); s.sc = 1 / np.sqrt(d); S = sp.diags(s.sc); B1 = s.Ba @ S; g = np.sqrt(np.asarray(B1.multiply(B1).sum(1)).ravel()); k = np.flatnonzero(g > 0); k = k[k != 3 * int(np.argmax(s.vol[0::3]))]; s.k = k; s.sr = 1 / g[k]
        B1 = sp.diags(s.sr) @ B1[k]; m = len(k); Q = sp.bmat([[S @ s.Aaa @ S, B1.T], [B1, None]]).tocsr(); s.Q = Q; s.lu = LU(Q + sp.diags(np.r_[np.zeros(len(s.sc)), -1e-13 * np.ones(m)]))
        s.C = np.r_[s.sc[:, None] * s.AaL, s.sr[:, None] * s.BLf[k]]; s.Z = s.lu.solve(s.C, Q); s.err = s.lu.err; F = s.ALL - s.C.T @ s.Z; s.sym = float(np.abs(F - F.T).max() / np.abs(F).max()); s.F = .5 * (F + F.T); return s
    def load(s, ba, bL): bL = s.C_.T @ bL; q = np.r_[s.sc * ba, np.zeros(len(s.k))]; s.zb = s.lu.solve(q[:, None], s.Q)[:, 0]; return bL - s.C.T @ s.zb
    def back(s, v):
        """all coefficients (functions x 2), from the face nodes' velocity"""
        z = s.zb - s.Z @ v; n = len(s.sc); u = np.zeros(2 * s.w); u[s.ia] = s.sc * z[:n]; u[s.il] = s.C_ @ v; s.p = z[n:]; return u.reshape(2, s.w).T
    def loc(s, u): return (s.Tr @ u)[s.D]                  # per piece: 13 x 2
    def en(s, u): return .5 * s.rho * float((u * (s.Mw @ u)).sum())
    def transport(s, u, dt, v):
        """skew, with the fluid's velocity less the map's (v: at the collar's corners)"""
        m = s.m; vv = np.einsum('ted,tdi->tei', m.BC, v[m.VI]); M, _, _ = reg.local(m.P, m.S, m.cell, m.A, m.h, reg.LQ, reg.WQ, True, s.loc(u), vv); C = (s.Tr.T @ s.mat(M[:, 0]) @ s.Tr).tocsr(); C = .5 * (C - C.T); sc = 1 / np.sqrt(s.Mw.diagonal()); S = sp.diags(sc); L = LU(S @ (s.Mw + .5 * dt * C) @ S)
        # unknown: the change, so that its rounding is small
        r = -dt * (C @ u); d = sc[:, None] * L.solve(sc[:, None] * r); L.free(); s.terr = L.err; s.dsk = -s.rho * dt * (s.Tr.T @ np.bincount(s.D.ravel(), M[:, 0, :11].sum(1).ravel(), s.N)) @ (u + .5 * d); return u + d      # dsk: momentum made by the skew form itself; the rest of the change is the box wall's reaction
class Run:
    def __init__(s, X, T, bnd, c0, box, h, dt, rho=1., mu=.05, rho_s=1., G=10., lam=15., soft=1., start=None, factor=True, over=True, both_new=False, origin=(0., 0.), part=.75, rigid=1, law='maj', spin=True, fac=None, vb=1, ring=0.):
        s.part, s.spin, s.rigid = part, spin, rigid
        s.S = (So.Solid(X, T, bnd, rho_s, G, lam, soft, both_new, law) if fac is None and law != 'C' else (lawc.SolidC if law == 'C' else lawc.SolidM)(X, T, bnd, rho_s, G, lam, soft, both_new, law).setmat(fac or (lambda x: 1.), vb)); s.ring = ring; s.h, s.dt, s.rho, s.mu, s.factor, s.over = h, dt, rho, mu, factor, over; s.nx, s.ny = int(round(box[0] / h)), int(round(box[1] / h)); assert abs(s.nx * h - box[0]) + abs(s.ny * h - box[1]) < 1e-12
        s.c, s.th, s.y, s.t = np.array(c0, float) + s.S.c0, 0., np.zeros(2 * s.S.N), 0.; s.o = np.array(origin); s.log = []; s.m = s.mesh(); s.v = start(s.x() + s.o).ravel()
        m = s.m; P = np.einsum('qa,tad->tqd', reg.LQ, m.P); L, E = reg.points(m.P, m.S, m.cell, m.A, h, reg.LQ, reg.WQ, start(P.reshape(-1, 2) + s.o).reshape(P.shape)); s.b, s.Es = rho * L, .5 * rho * E; s.E0 = s.Es + .5 * float(s.v @ (s.S.M @ s.v))
    def Q(s, th=None): th = s.th if th is None else th; c, q = np.cos(th), np.sin(th); return np.array([[c, -q], [q, c]])
    def x(s): return s.c + (s.S.X + s.S.s * s.y.reshape(-1, 2)) @ s.Q().T
    def mesh(s): return reg.Mesh(s.x()[s.S.bnd], s.h, s.nx, s.ny, s.part, ring=s.ring * s.h)
    def step(s, tol=1e-13, itmax=80):
        S, dt, m = s.S, s.dt, s.m; f = s.f = Fluid(m, s.rho, s.mu).setup(dt); b = f.Tr.T @ np.stack([np.bincount(f.D.ravel(), s.b[..., k].ravel(), f.N) for k in (0, 1)], 1); bb = b.T.ravel(); gF = f.load(bb[f.ia], bb[f.il]); N = S.N
        r = s.x() - s.c; Q = s.Q(); R = S.rigid(r); q2 = sp.kron(sp.identity(N), Q).tocsr(); fd = S.fd; P = sp.csr_matrix((np.ones(len(fd)), (np.arange(len(fd)), fd)), (len(fd), 2 * N)); Mt = S.M + P.T @ sp.csr_matrix(f.F) @ P; g = S.M @ s.v + P.T @ gF; fx = P.T @ f.flux; Bb = S.s * q2
        MR = Mt @ R; Kbb = (Bb.T @ Mt @ Bb).tocsr(); KbR = Bb.T @ MR; KRR = R.T @ MR; gb, gR = Bb.T @ g, R.T @ g; xb, xR = q2.T @ fx, np.zeros(3); Ga = S.gauge / np.sqrt((S.gauge ** 2).sum(0)); z33 = np.zeros((3, 3))
        dv = Bb.T @ (S.M @ s.v); ref = max(np.abs(S.M @ s.v).max(), np.abs(gR).max() * 0); bt = np.zeros(2 * N); U = np.zeros(3); lm = np.zeros(4); E0 = S.energy(s.y); hist = []; sx = 1 / np.abs(fx).max()      # the face flux of a rigid motion is 0 by geometry, so the volume row acts on the scaled deformation only and stays regular at softness 0
        for it in range(itmax):
            yn = s.y + dt * bt; fe, K = S.force(s.y, yn); fe = fe - S.s * s.centri(U[2], bt, yn) if s.spin else fe; rb = gb - Kbb @ bt - KbR @ U - dt * fe - Ga @ lm[:3] - sx * xb * lm[3]; rR = gR - KbR.T @ bt - KRR @ U - sx * xR * lm[3]; rg = np.r_[-Ga.T @ bt, -sx * (xb @ bt + xR @ U)]
            A = sp.bmat([[Kbb + dt * dt * K, KbR, Ga, sx * xb[:, None]], [KbR.T, KRR, np.zeros((3, 3)), sx * xR[:, None]], [Ga.T, None, None, None], [sx * xb[None], sx * xR[None], None, None]]).tocsc(); d = np.sqrt(np.maximum(np.abs(A.diagonal()), 0)); d = np.where(d > 0, 1 / np.where(d > 0, d, 1), 1); D = sp.diags(d)
            rhs = np.r_[rb, rR, rg]; lu = spl.splu((D @ A @ D).tocsc()); q = lu.solve(d * rhs); q = d * (q + lu.solve(d * rhs - D @ (A @ (d * q)))); al = 1.
            while S.s and al > 1e-3 and not np.isfinite(S.energy(s.y + dt * (bt + al * q[:2 * N]))): al /= 2
            bt, U, lm = bt + al * q[:2 * N], U + al * q[2 * N:2 * N + 3], lm + al * q[2 * N + 3:]; dn = np.abs(Bb @ q[:2 * N] + R @ q[2 * N:2 * N + 3]).max(); sz = np.abs(Bb @ bt + R @ U).max(); hist.append(float(dn / max(sz, 1e-300)))
            if hist[-1] < tol or (it > 3 and hist[-1] < 1e-11 and hist[-1] > .3 * hist[-2]): break
        s.sys = (Kbb, KbR, KRR, K, Ga, sx * xb, sx * xR, rhs); f.lu.free(); v = Bb @ bt + R @ U; u = f.back(v[fd]); yn = s.y + dt * bt; ks0, ks1 = .5 * float(s.v @ (S.M @ s.v)), .5 * float(v @ (S.M @ v)); w = v - s.v; q = float(w @ (S.M @ w)) / 2; Ee = S.energy(yn); fe = S.force(s.y, yn, False)[0]; gap = dt * float(bt @ fe) - (Ee - E0); Wc = dt * S.s * float(bt @ s.centri(U[2], bt, yn)) if s.spin else 0.
        kf = f.en(u); fit = s.Es - float((bb @ u.T.ravel())) + kf; visc = dt * s.mu * float(u.T.ravel() @ (f.V @ u.T.ravel())); mom = s.rho * f.int @ u
        led = (ks1 + kf + Ee) - (ks0 + s.Es + E0) + q + fit + visc + gap - Wc; area = S.area(s.y)
        # the solid's velocity to the next step: turning terms (skew) in the space of its motions, then the node values in the turned frame
        y0 = s.y; wh = s.turn(U[2], bt, dt, yn); s.c = s.c + dt * U[:2]; s.th += dt * U[2]; s.y = yn; X1 = s.x(); s.v = ((wh.reshape(-1, 2) @ s.Q().T) + U[:2]).ravel(); trs = .5 * float(s.v @ (S.M @ s.v)) - ks1; s.t += dt; s.vn, s.u, s.fold = v, u, m
        n = s.m = s.mesh(); c0, Qi, Z0 = s.c - dt * U[:2], s.Q(dt * U[2]), m.Z; rv = lambda x: U[:2] + U[2] * np.stack([-(x - c0)[:, 1], (x - c0)[:, 0]], 1)
        vc = m.carried(Z0 + v[fd].reshape(-1, 2), lambda x: x + rv(x), s.rigid) - m.Y; ut = f.transport(u, dt, vc); et = f.en(ut); Qo, J, jm = reg.moved(m.P, m.K, m.BC, m.VI, m.Y, m.carried(X1[S.bnd], lambda x: s.c + (x - c0) @ Qi.T, s.rigid))
        if not jm > 0: raise RuntimeError('fold %.2e' % jm)
        fac = 1 / np.sqrt(J) if s.factor else np.ones(len(J)); ul = f.loc(ut); L, E, Sm, ar, npoly = reg.overlay(m.P, m.S, m.cell, ul, Qo, J, fac, n.P, n.S, n.cell, n.ptr, n.nx, n.ny, n.h, reg.LQ, reg.WQ)
        Ec = .5 * s.rho * E; s.b = L * s.rho; s.Es = Ec if not s.factor else et
        if not s.over: x = np.einsum('qa,tad->tqd', reg.LQ, n.P); L, E = reg.points(n.P, n.S, n.cell, n.A, n.h, reg.LQ, reg.WQ, reg.at(x.reshape(-1, 2), m.P, m.S, m.cell, ul, Qo, fac, m.ptr, m.nx, m.ny, m.h, 1).reshape(x.shape)); s.b = L * s.rho      # control: the load at the new pieces' own points only
        r_ = dict(lm=float(np.abs(s.b[:, :11].sum((0, 1)) - s.rho * Sm).max()), t=s.t, Eks=ks1, Ekf=kf, Ee=Ee, E=ks1 + kf + Ee + trs, qs=q, fit=fit, visc=visc, gap=gap, led=led, tr=et - kf, trs=trs, gapc=-Wc - trs, Ls=float(S.rigid(r)[:, 2] @ (S.M @ v)), carry=Ec - et, cover=ar - n.A.sum(), mom0=(mom + S.gauge[:, :2].T @ v).tolist(), dtr=(s.rho * f.int @ ut - mom).tolist(), dsk=f.dsk.tolist(), dca=(s.rho * Sm - s.rho * f.int @ ut).tolist(), area=S.area(s.y), farea=float(n.A.sum()), it=it + 1, res=hist[-1], Jmin=float(J.min()), Jmax=float(J.max()), c=s.c.tolist(), th=s.th, U=U.tolist(), ymax=float(np.abs(s.y).max()), bmax=float(np.abs(bt).max()), npoly=int(npoly), lerr=f.err, sym=f.sym, terr=f.terr, nt=len(n.P)); s.log.append(r_); return r_
    def rho_a(s, y): r = s.S.X + s.S.s * y.reshape(-1, 2); return r.ravel(), np.stack([-r[:, 1], r[:, 0]], 1).ravel()
    def centri(s, om, b, yn):
        """outward force of the spin, at momentum L and the NEW inertia, on the mid place: its work is at least the change of -L^2 / (2 I), exactly"""
        S = s.S; r0, a0 = s.rho_a(s.y); r1, _ = s.rho_a(yn); I0, I1 = r0 @ (S.M @ r0), r1 @ (S.M @ r1); L = om * I0 + S.s * float(a0 @ (S.M @ b)); return (L / I1) ** 2 * (S.M @ (.5 * (r0 + r1)))
    def turn(s, om, b, dt, yn):
        """the solid's own velocity (turning frame) carried to the new shape: spin by angular momentum, the rest turned back by the Coriolis angle; loss of the second is second order"""
        S = s.S; r0, a0 = s.rho_a(s.y); _, a1 = s.rho_a(yn); w = om * a0 + S.s * b
        if not s.spin: return w
        I0, I1 = a0 @ (S.M @ a0), a1 @ (S.M @ a1); L = float(a0 @ (S.M @ w)); be = w - L / I0 * a0; t = -dt * (om + L / I0); c, q = np.cos(t), np.sin(t); be = (be.reshape(-1, 2) @ np.array([[c, q], [-q, c]])).ravel(); be = be - float(a1 @ (S.M @ be)) / I1 * a1; return L / I1 * a1 + be

