"""Conforming 2-D rig: one velocity field (Q2) on a stretched rectangular grid, pressure (Q1) in fluid cells only,
elastic bars as grid-aligned blocks of cells. Unsteady Stokes fluid, linear elastic solid in rate form, one implicit step.
Plain form: nodal velocities. Split form: solid nodes = rigid columns x twist + node scale x deformation unknown.
Own code of this seat; shares nothing with the lattice rigs."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as sl

# ---------- reference matrices ----------
gp, gw = np.polynomial.legendre.leggauss(4); gp = .5 * gp + .5; gw = .5 * gw
q2 = np.stack([2 * (gp - .5) * (gp - 1), 4 * gp * (1 - gp), 2 * gp * (gp - .5)]); d2 = np.stack([4 * gp - 3, 4 - 8 * gp, 4 * gp - 1])
q1 = np.stack([1 - gp, gp]); d1 = np.stack([-1 + 0 * gp, 1 + 0 * gp])
m2 = (q2 * gw) @ q2.T; k2 = (d2 * gw) @ d2.T; c2 = (q2 * gw) @ d2.T          # c2[i,j] = int phi_i phi_j'
e12 = (q1 * gw) @ q2.T; g12 = (q1 * gw) @ d2.T
MM, KXX, KYY, KXY = np.kron(m2, m2), np.kron(m2, k2), np.kron(k2, m2), np.kron(c2, c2.T)
BX, BY = np.kron(e12, g12), np.kron(g12, e12)

def graded(h0, L, rmax=1.35):
    """cell sizes from h0 growing geometrically to fill L"""
    if L <= 1.5 * h0: return np.array([L])
    n = 1
    while h0 * (rmax ** n - 1) / (rmax - 1) < L: n += 1
    lo, hi = 1., rmax
    for _ in range(80):
        r = .5 * (lo + hi); s = h0 * n if r == 1 else h0 * (r ** n - 1) / (r - 1)
        lo, hi = (r, hi) if s < L else (lo, r)
    h = h0 * r ** np.arange(n); return h * L / h.sum()

class Rig:
    def __init__(s, gap=None, nbx=32, nby=4, nf=2, two=None, Lb=2., Hb=.2, box=4.):
        """one bar Lb x Hb, its lower face at height gap over the bottom wall (None: centred). two=gc: a second bar above, fluid layer gc between"""
        dx, dy = Lb / nbx, Hb / nby; x0 = .5 * (box - Lb)
        hx = np.r_[graded(dx, x0)[::-1], np.full(nbx, dx), graded(dx, x0)]
        if gap is None: y0 = .5 * (box - Hb); hy = [graded(dy, y0)[::-1]]
        else: y0 = gap; hy = [np.full(nf, gap / nf)]
        hy.append(np.full(nby, dy)); ytop = y0 + Hb
        if two is not None: hy += [np.full(nf, two / nf), np.full(nby, dy)]; ytop += two + Hb
        hy.append(graded(dy, box - ytop)); hy = np.concatenate(hy)
        s.hx, s.hy = hx, hy; s.nx, s.ny = len(hx), len(hy); s.xl, s.yl = np.r_[0, np.cumsum(hx)], np.r_[0, np.cumsum(hy)]
        nx, ny = s.nx, s.ny; s.NX, s.NY = 2 * nx + 1, 2 * ny + 1; s.N = s.NX * s.NY
        xn = np.zeros(s.NX); xn[0::2] = s.xl; xn[1::2] = .5 * (s.xl[1:] + s.xl[:-1]); yn = np.zeros(s.NY); yn[0::2] = s.yl; yn[1::2] = .5 * (s.yl[1:] + s.yl[:-1])
        s.X = np.stack(np.meshgrid(xn, yn, indexing='xy'), -1).reshape(-1, 2)                       # node id = I + NX * J
        ci, cj = np.meshgrid(np.arange(nx), np.arange(ny), indexing='xy'); s.ci, s.cj = ci.ravel(), cj.ravel(); s.nc = nx * ny
        s.cx = .5 * (s.xl[s.ci] + s.xl[s.ci + 1]); s.cy = .5 * (s.yl[s.cj] + s.yl[s.cj + 1]); s.chx, s.chy = hx[s.ci], hy[s.cj]
        loc = np.arange(9); s.cn = (2 * s.ci[:, None] + loc % 3) + s.NX * (2 * s.cj[:, None] + loc // 3)       # cell nodes (nc, 9)
        lp = np.arange(4); s.cp = (s.ci[:, None] + lp % 2) + (nx + 1) * (s.cj[:, None] + lp // 2); s.NP = (nx + 1) * (ny + 1)
        inx = (s.cx > x0) & (s.cx < x0 + Lb); s.body = np.full(s.nc, -1); s.body[inx & (s.cy > y0) & (s.cy < y0 + Hb)] = 0
        if two is not None: s.body[inx & (s.cy > y0 + Hb + two) & (s.cy < y0 + 2 * Hb + two)] = 1
        s.nb = 1 if two is None else 2; s.x0, s.y0, s.Lb, s.Hb, s.gapc, s.box, s.dxb = x0, y0, Lb, Hb, two, box, dx
    def asm(s, mask, m=0., mu=0., lam=0., fac=None):
        """velocity matrix over the cells in mask; m, mu, lam: number or array a cell; fac: (cells, 9) node factors"""
        c = np.flatnonzero(mask); o = np.ones(len(c)); m, mu, lam = [(np.asarray(a, float)[c] if np.ndim(a) else a * o) for a in (m, mu, lam)]
        hx, hy = s.chx[c], s.chy[c]; a, b = (hy / hx)[:, None, None], (hx / hy)[:, None, None]; e = lambda z: z[:, None, None]
        xx = e(m * hx * hy) * MM + e(2 * mu + lam) * a * KXX + e(mu) * b * KYY; yy = e(m * hx * hy) * MM + e(mu) * a * KXX + e(2 * mu + lam) * b * KYY
        xy = e(lam) * KXY + e(mu) * KXY.T
        if fac is not None: f = fac[c]; ff = f[:, :, None] * f[:, None, :]; xx, yy, xy = xx * ff, yy * ff, xy * ff
        n = s.cn[c]; I = np.repeat(n, 9, 1).ravel(); J = np.tile(n, (1, 9)).ravel()
        r = np.r_[2 * I, 2 * I + 1, 2 * I, 2 * J + 1]; q = np.r_[2 * J, 2 * J + 1, 2 * J + 1, 2 * I]; v = np.r_[xx.ravel(), yy.ravel(), xy.ravel(), xy.ravel()]
        return sp.csr_matrix((v, (r, q)), (2 * s.N, 2 * s.N))
    def div(s, mask):
        c = np.flatnonzero(mask); bx = s.chy[c][:, None, None] * BX; by = s.chx[c][:, None, None] * BY; n, p = s.cn[c], s.cp[c]
        I = np.repeat(p, 9, 1).ravel(); J = np.tile(n, (1, 4)).ravel(); return sp.csr_matrix((np.r_[bx.ravel(), by.ravel()], (np.r_[I, I], np.r_[2 * J, 2 * J + 1])), (s.NP, 2 * s.N))

class Step:
    couette = True
    p1film = False
    """one loaded implicit step. eps: softness of each solid cell (array over all cells, used where body >= 0); stiffness = 1 / eps"""
    def __init__(s, g, eps, dt=.1, rho_f=1., mu_f=1., rho_s=2., nu=.3, kc=0., load=None, frames=None):
        """frames: None = one frame a body. Else a list of node masks: one set of rigid columns for each mask (first: every solid node; then one for each part that can move against it)"""
        s.g, s.dt, s.mu_f = g, dt, mu_f; N = g.N; sol = g.body >= 0; fl = ~sol; s.eps = np.where(sol, eps, 1.)
        s.mu1 = 1 / (2 * (1 + nu)); s.la1 = nu / ((1 + nu) * (1 - 2 * nu))
        s.Af = g.asm(fl, rho_f / dt, mu_f); s.Ms = g.asm(sol, rho_s); s.Am = s.Ms / dt; s.Mf_l = np.asarray(g.asm(fl, rho_f / dt).sum(1)).ravel()
        s.B0 = g.div(fl); X = g.X; s.X = X
        under = fl & (g.cx > g.x0) & (g.cx < g.x0 + g.Lb) & (g.cy < g.y0); s.Af_film = g.asm(under, rho_f / dt, mu_f) if under.any() else 0 * s.Af
        fix = (X[:, 0] < 1e-12) | (X[:, 0] > g.box - 1e-12) | (X[:, 1] < 1e-12); s.sn = []
        for k in range(g.nb): z = np.zeros(N, bool); z[g.cn[g.body == k].ravel()] = True; s.sn.append(np.flatnonzero(z))
        allsol = np.zeros(N, bool); allsol[np.concatenate(s.sn)] = True; s.fn = np.flatnonzero(~fix & ~allsol)
        pm = np.zeros(g.NP, bool); pm[g.cp[fl].ravel()] = True; s.pn = np.flatnonzero(pm)
        s.sd = np.concatenate([np.stack([2 * n, 2 * n + 1], 1).ravel() for n in s.sn]); s.fd = np.stack([2 * s.fn, 2 * s.fn + 1], 1).ravel()
        s.nbd, s.nq, s.nfd, s.npr = len(s.sd), 3 * (g.nb if frames is None else len(frames)), len(s.fd), len(s.pn)
        # node softness = least softness of the solid cells around the node (the stiffer side); element-node factors sqrt(node / cell)
        nd = np.full(N, np.inf); c = np.flatnonzero(sol); np.minimum.at(nd, g.cn[c].ravel(), np.repeat(s.eps[c], 9)); s.nd = nd
        with np.errstate(all='ignore'): fac = np.sqrt(nd[g.cn] / s.eps[:, None])
        fac[~np.isfinite(fac)] = 1.; s.fac = fac                                      # 0 / 0 at a rigid cell: its limit, 1
        s.Ks = g.asm(sol, 0., s.mu1, s.la1, fac) * dt                               # scaled stiffness D K(1/eps) D, no eps in it
        s.d = np.sqrt(np.repeat(nd, 2)[s.sd])
        # rigid columns and null vectors of the scaled stiffness, body by body
        R = np.zeros((2 * N, s.nq)); Nn = np.zeros((s.nbd, s.nq)); o = 0; s.cen = []
        for k, n in enumerate(s.sn):
            m = np.asarray(s.Ms.sum(1)).ravel()[2 * n]; cen = m @ X[n] / m.sum(); s.cen.append(cen); r = X[n] - cen
            R[2 * n, 3 * k] = 1; R[2 * n + 1, 3 * k + 1] = 1; R[2 * n, 3 * k + 2] = -r[:, 1]; R[2 * n + 1, 3 * k + 2] = r[:, 0]
            em = nd[n].min(); w = np.where(nd[n] > em, np.sqrt(em / np.where(nd[n] > 0, nd[n], 1)), 1.)       # limit of sqrt(least / own)
            Nn[o:o + 2 * len(n), 3 * k:3 * k + 3] = R[np.stack([2 * n, 2 * n + 1], 1).ravel(), 3 * k:3 * k + 3] * np.repeat(w, 2)[:, None]; o += 2 * len(n)
        if frames is not None:
            R = np.zeros((2 * N, s.nq)); Nn = np.zeros((s.nbd, s.nq)); pos = np.full(2 * N, -1); pos[s.sd] = np.arange(s.nbd); ms = np.asarray(s.Ms.sum(1)).ravel()
            for k, mk in enumerate(frames):
                n = np.flatnonzero(mk & allsol); m = ms[2 * n]; cen = m @ X[n] / m.sum(); r = X[n] - cen; R[2 * n, 3 * k] = 1; R[2 * n + 1, 3 * k + 1] = 1; R[2 * n, 3 * k + 2] = -r[:, 1]; R[2 * n + 1, 3 * k + 2] = r[:, 0]
                em = nd[n].min(); w = np.where(nd[n] > em, np.sqrt(em / np.where(nd[n] > 0, nd[n], 1)), 1.); dd = np.stack([2 * n, 2 * n + 1], 1).ravel(); Nn[pos[dd], 3 * k:3 * k + 3] = R[dd, 3 * k:3 * k + 3] * np.repeat(w, 2)[:, None]
        s.R = R; s.Nn = Nn / np.linalg.norm(Nn, axis=0); s.Nq = sl.qr(s.Nn, mode='economic')[0]
        s.Abr = None
        if frames is not None and len(frames) > 1:                # stiffness of the cells that bridge a part and the rest: the only cells a part's own rigid columns strain
            mix = np.zeros(g.nc, bool)
            for mk in frames[1:]: c = mk[g.cn]; mix |= c.any(1) & ~c.all(1) & sol
            s.Abr = g.asm(mix, 0., s.mu1 / s.eps, s.la1 / s.eps) * dt
        # contact layer between the two bars: springs between facing nodes (normal direction), rate form
        s.Ac = sp.csr_matrix((2 * N, 2 * N))
        if kc and g.nb == 2:
            yt = g.y0 + g.Hb; a = np.flatnonzero((abs(X[:, 1] - yt) < 1e-12) & allsol); b = np.flatnonzero((abs(X[:, 1] - yt - g.gapc) < 1e-12) & allsol)
            a, b = a[np.argsort(X[a, 0])], b[np.argsort(X[b, 0])]; assert len(a) == len(b); w = np.full(len(a), g.dxb / 3); w[0::2] *= .5; w[1::2] *= 2; w[0] *= .5; w[-1] *= .5; w = w * kc * dt
            i, j = 2 * a + 1, 2 * b + 1; s.Ac = sp.csr_matrix((np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])), (2 * N, 2 * N))
        # load: smooth force density on the solid (or given)
        x, y = X.T; q = np.zeros(2 * N); q[0::2] = 1 + 2 * np.sin(2.1 * x + .3) + y; q[1::2] = -1 + 1.5 * np.cos(1.7 * x) + .8 * y * x
        s.f = s.Ms @ (q if load is None else load(X))
        s.T = s.Tmat(s.d)
    def Tmat(s, d):
        """nodal velocities (free ones) = T (b, q, fluid)"""
        nb, nq, nf = s.nbd, s.nq, s.nfd; r = np.r_[s.sd, s.fd]; c = np.r_[np.arange(nb), nb + nq + np.arange(nf)]; v = np.r_[d, np.ones(nf)]
        T = sp.csr_matrix((v, (r, c)), (2 * s.g.N, nb + nq + nf)); Rs = sp.csr_matrix(s.R); Rs = sp.csr_matrix((Rs.data, Rs.indices + nb, Rs.indptr), (2 * s.g.N, nb + nq + nf)); return (T + Rs).tocsr()
    def H(s, A_rest, withK=True):
        """split velocity block from a matrix without the solid stiffness"""
        H = (s.T.T @ A_rest @ s.T).tolil(); nb = s.nbd
        if withK: H[:nb, :nb] = H[:nb, :nb] + s.Ks[s.sd][:, s.sd]
        if withK and s.Abr is not None:
            m = np.zeros(s.T.shape[1]); m[:nb] = 1; m[nb + 3:nb + s.nq] = 1; Tx = s.T @ sp.diags(m); Hx = (Tx.T @ s.Abr @ Tx).tolil(); Hx[:nb, :nb] = 0; H = (H + Hx).tolil()
        return H.tocsr()
    def full(s):
        """split system: unknowns (b, q, fluid, pressure); gauge rows separate"""
        Hv = s.H(s.Af + s.Am + s.Ac); Bt = (s.B0[s.pn] @ s.T).tocsr(); nv = Hv.shape[0]
        K = sp.bmat([[Hv, Bt.T], [Bt, None]], format='csr'); r = np.r_[s.T.T @ s.f, np.zeros(s.npr)]; return K, r
    def solve_split(s, dtype=np.float64, refine=2):
        K, r = s.full(); n = K.shape[0]; G = sp.csr_matrix((s.Nq.T.ravel(), (np.repeat(np.arange(s.nq), s.nbd), np.tile(np.arange(s.nbd), s.nq))), (s.nq, n))
        Kb = sp.bmat([[K, G.T], [G, None]], format='csc'); rb = np.r_[r, np.zeros(s.nq)]
        dg = np.sqrt(np.abs(Kb.diagonal())); dg[dg == 0] = 1.; dg[n - s.npr:] = 1.; Sc = sp.diags(1 / dg); Kb = (Sc @ Kb @ Sc).tocsc().astype(dtype); rb = (rb / dg).astype(dtype)
        lu = spl.splu(Kb); x = lu.solve(rb)
        for _ in range(refine): x = x + lu.solve(rb - Kb @ x)
        x = x / dg.astype(dtype); return s.unpack(x[:n])
    def unpack(s, x):
        nb, nq = s.nbd, s.nq; b, q = x[:nb], x[nb:nb + nq]; return dict(b=b, q=q, sig=s.stress_b(b), x=x)
    def stress_b(s, b):
        """stress x sqrt(softness of the cell) at the cell centres, from the scaled unknown (no eps)"""
        g = s.g; bb = np.zeros(2 * g.N, b.dtype); bb[s.sd] = b; return s.strain(bb, s.fac) * b.dtype.type(s.dt)
    def strain(s, v, fac=None):
        g = s.g; c = np.flatnonzero(g.body >= 0); n = g.cn[c]; f = np.ones((len(c), 9)) if fac is None else fac[c]; T = v.dtype.type
        dxm = np.kron([0, 1, 0], [-1, 0, 1]).astype(T); dym = np.kron([-1, 0, 1], [0, 1, 0]).astype(T)                # centre derivatives of Q2 on the unit cell
        vx, vy = v[2 * n] * f.astype(T), v[2 * n + 1] * f.astype(T); hx, hy = g.chx[c].astype(T), g.chy[c].astype(T)
        exx = vx @ dxm / hx; eyy = vy @ dym / hy; exy = (vx @ dym / hy + vy @ dxm / hx)
        mu, la = T(s.mu1), T(s.la1); return np.stack([(2 * mu + la) * exx + la * eyy, la * exx + (2 * mu + la) * eyy, mu * exy], 1)
    def plain(s, dtype=np.float64, refine=2):
        g = s.g; sol = g.body >= 0; A = s.Af + s.Am + s.Ac + g.asm(sol, 0., s.mu1 / s.eps, s.la1 / s.eps) * s.dt; fr = np.r_[s.sd, s.fd]
        K = sp.bmat([[A[fr][:, fr], s.B0[s.pn][:, fr].T], [s.B0[s.pn][:, fr], None]], format='csc'); r = np.r_[s.f[fr], np.zeros(s.npr)]
        dg = np.sqrt(np.abs(K.diagonal())); dg[dg == 0] = 1.; dg[len(fr):] = 1.; Sc = sp.diags(1 / dg); K = (Sc @ K @ Sc).tocsc().astype(dtype); r = (r / dg).astype(dtype)
        lu = spl.splu(K); x = lu.solve(r)
        for _ in range(refine): x = x + lu.solve(r - K @ x)
        x = x / dg.astype(dtype); v = np.zeros(2 * g.N, dtype); v[fr] = x[:len(fr)]
        c = np.flatnonzero(sol); e = s.eps[c].astype(dtype); sig = s.strain(v) * dtype(s.dt) / np.sqrt(e)[:, None]            # same quantity: stress x sqrt(eps)
        return dict(v=v, sig=sig)
    def vel(s, o):
        x = o['x']; return s.T @ x[:s.nbd + s.nq + s.nfd]
    # ---------- outer iteration on the deformation ----------
    def outer(s, prec='solid', a=0., tol=1e-10, nmax=3000):
        """CG on b with twist, fluid and pressure eliminated exactly. prec: what the preconditioner solves together with the deformation.
        'solid': solid alone (with the contact springs; 'solid0' without). 'patch': fluid and pressure within distance a of the bars, rest held. 'mass': every pressure, fluid block = its lumped mass.
        'pfilm': as patch 0 with the film's cells only. 'rey' with a = 1: + the other fluid cells' terms at the face nodes. 'rey': solid + one film pressure a face node (thin-film law on the lower face, gap to the wall, zero at the film's ends) + the film's shear. 'diag': every pressure, fluid block = its diagonal. 'all': everything (must give 1 step)."""
        K, r = s.full(); nb = s.nbd; n = K.shape[0]; ib, ic = np.arange(nb), np.arange(nb, n)
        Kcc = K[ic][:, ic].tocsc(); Kbc = K[ib][:, ic].tocsr(); Kbb = K[ib][:, ib].tocsr(); lu = spl.splu(Kcc)
        S = lambda p: Kbb @ p - Kbc @ lu.solve(Kbc.T @ p); rhs = r[ib] - Kbc @ lu.solve(r[ic])
        Q = s.Nq; proj = lambda z: z - Q @ (Q.T @ z)
        nq, nf = s.nq, s.nfd; g = s.g
        if prec in ('solid', 'solid0', 'rey'): Hp = s.H(s.Am + (s.Ac if prec == 'solid' else 0 * s.Ac)); keep = np.arange(nb + nq); Bp = None
        else:
            Af = s.Af
            if prec == 'mass': Af = sp.diags(s.Mf_l) + s.asm_face()
            if prec == 'diag': Af = sp.diags(Af.diagonal())
            if prec == 'pfilm': Af = s.Af_film
            Hp = s.H(Af + s.Am + s.Ac)
            if prec in ('patch', 'pfilm'):
                bx = (g.x0 - a, g.x0 + g.Lb + a, g.y0 - max(a, g.y0), s.X[np.concatenate(s.sn), 1].max() + a); X = s.X[s.fn]
                kf = (X[:, 0] > bx[0] - 1e-12) & (X[:, 0] < bx[1] + 1e-12) & (X[:, 1] > bx[2] - 1e-12) & (X[:, 1] < bx[3] + 1e-12)
                fl = g.body < 0; inb = (g.xl[g.ci] > bx[0] - 1e-12) & (g.xl[g.ci + 1] < bx[1] + 1e-12) & (g.yl[g.cj + 1] < bx[3] + 1e-12) & fl
                out = np.zeros(g.NP, bool); out[g.cp[fl & ~inb].ravel()] = True; kp = ~out[s.pn]
            else: kf = np.ones(len(s.fn), bool); kp = np.ones(s.npr, bool)
            keep = np.r_[np.arange(nb + nq), nb + nq + np.flatnonzero(np.repeat(kf, 2))]; Bp = (s.B0[s.pn[kp]] @ s.T).tocsr()[:, keep]
        Cp = None
        if prec == 'rey':
            Nf, Cf, Sh = s.film_face(mu_f=s.mu_f); Hp = s.H(s.Am + s.Ac + Sh + (s.Af - s.Af_film if a else 0 * Sh))[keep][:, keep]; Bp = (Nf @ s.T).tocsr()[:, keep]; Cp = -Cf; Hp0 = Hp
        Hp = Hp if prec == 'rey' else Hp[keep][:, keep]; m = Hp.shape[0]; G = sp.csr_matrix((Q.T.ravel(), (np.repeat(np.arange(nq), nb), np.tile(np.arange(nb), nq))), (nq, m))
        P = sp.bmat([[Hp, G.T] if Bp is None else [Hp, Bp.T, G.T], [G, None] if Bp is None else [Bp, Cp, None]] + ([] if Bp is None else [[G, None, None]]), format='csc')
        lp = spl.splu(P); z0 = np.zeros(P.shape[0])
        def Pinv(z): w = z0.copy(); w[:nb] = z; return proj(lp.solve(w)[:nb])
        rhs = proj(rhs); x = np.zeros(nb); rr = rhs.copy(); n0 = np.linalg.norm(rr); z = Pinv(rr); p = z.copy(); rz = rr @ z; k = 0
        while k < nmax:
            k += 1; qv = proj(S(p)); al = rz / (p @ qv); x += al * p; rr -= al * qv
            if np.linalg.norm(rr) <= tol * n0: break
            z = Pinv(rr); r2 = rr @ z; p = z + (r2 / rz) * p; rz = r2
        else: k = -nmax
        return k, x
    def film_face(s, mu_f=1.):
        """thin-film law on the lower face of bar 0: pressure P2 on the face cells; N: volume rate, C: gap^3 / (12 mu) stiffness, Sh: mu / gap shear"""
        g = s.g; X = s.X; n = s.sn[0]; n = n[abs(X[n, 1] - g.y0) < 1e-12]; n = n[np.argsort(X[n, 0])]; ne = (len(n) - 1) // 2; h = g.dxb; gp_ = g.y0; N2 = 2 * g.N
        I, J, VN, VC, VS = [], [], [], [], []
        for e in range(ne):
            l = np.arange(2 * e, 2 * e + 3); I += list(np.repeat(l, 3)); J += list(np.tile(l, 3)); VN += list((h * m2).ravel()); VC += list((gp_ ** 3 / (12 * mu_f) / h * k2).ravel()); VS += list((mu_f / gp_ * h * m2).ravel())
        I, J = np.array(I), np.array(J); m = len(n); Nf = sp.csr_matrix((VN, (I, 2 * n[J] + 1)), (m, N2)) + (sp.csr_matrix((np.tile((.5 * gp_ * c2).ravel(), ne), (I, 2 * n[J])), (m, N2)) if s.couette else 0); Cf = sp.csr_matrix((VC, (I, J)), (m, m)); Sh = sp.csr_matrix((VS, (2 * n[I], 2 * n[J])), (N2, N2))
        if s.p1film:                                                   # pressure in the trace of the rig's own pressure space: linear, at the cell corners
            I, J, VN, VC, IP, JP = [], [], [], [], [], []
            for e in range(ne):
                l = np.arange(2 * e, 2 * e + 3); p = np.array([e, e + 1]); I += list(np.repeat(p, 3)); J += list(np.tile(l, 2)); VN += list((h * e12).ravel()); VC += list((.5 * gp_ * g12).ravel())
                IP += list(np.repeat(p, 2)); JP += list(np.tile(p, 2)); 
            I, J = np.array(I), np.array(J); Nf = sp.csr_matrix((VN, (I, 2 * n[J] + 1)), (ne + 1, N2)) + (sp.csr_matrix((VC, (I, 2 * n[J])), (ne + 1, N2)) if s.couette else 0)
            Cf = sp.csr_matrix((np.tile((gp_ ** 3 / (12 * mu_f) / h * np.array([1., -1, -1, 1])), ne), (IP, JP)), (ne + 1, ne + 1)); m = ne + 1
        k = np.arange(1, m - 1); return Nf[k], Cf[k][:, k], Sh
    def asm_face(s):
        """nothing extra: the lumped fluid mass already covers the face nodes"""
        return sp.csr_matrix((2 * s.g.N, 2 * s.g.N))
    def defblock(s):
        """deformation block as the preconditioner sees it (scaled stiffness + scaled solid mass), dense, null vectors removed"""
        Hp = s.H(s.Am)[:s.nbd][:, :s.nbd].toarray(); Z = sl.null_space(s.Nq.T); return Z.T @ Hp @ Z, Z

def eps_field(g, kind, e0, ratio=1., decades=0.):
    """softness a cell: 'uni'; 'hinge'; 'two' right half stiffer by ratio (softness e0 * ratio); 'grad' softness falling by `decades` along the bar"""
    e = np.full(g.nc, e0); t = (g.cx - g.x0) / g.Lb
    if kind == 'two': e = np.where(t > .5, e0 * ratio, e0)
    if kind == 'hinge': e = np.where(abs(t - .5) < 1 / 6, e0, e0 * ratio)                      # soft middle third between two stiff thirds
    if kind == 'grad': e = e0 * 10. ** (-decades * np.clip(t, 0, 1))
    return e
rel = lambda a, b: float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max() / max(np.abs(np.asarray(b, float)).max(), 1e-300))
