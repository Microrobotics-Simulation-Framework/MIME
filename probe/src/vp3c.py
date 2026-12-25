"""Copy of vp3b.py with a second addition: main_ml, conjugate gradients with an additive multilevel sum
(diagonals of the same form assembled on lattices of twice the spacing, nested exactly; the coarsest level solved
by a dense pseudo-inverse, a device of this test only).
Copy of vp3.py with one addition (sigma=2: the film stream function as a function on the inner sphere,
polynomials of the direction up to degree sigL, extended along the rays; the constant is left out).
Stokes flow between two spheres on an unfitted uniform spline lattice.
Velocity = curl of a vector potential:  A = B(s) a(U) + B grad(sigma) + W^2 Phi.
Phi: three tensor cubic B-splines; sigma: optional scalar cubic B-spline; a(U): rigid potential of the inner sphere.
W: product weight, zero with unit slope on both spheres; B: cubic blend, 1 on the inner sphere, 0 on the outer.
Control mode 'wv': velocity = B U + W v (weight times velocity, no divergence constraint).
Units: inner radius 1, viscosity 1.  Output: resistance numbers against the exact concentric values."""
import numpy as np, scipy.sparse as sp, json, argparse, time, sys

EPS = np.zeros((3, 3, 3))
EPS[0, 1, 2] = EPS[1, 2, 0] = EPS[2, 0, 1] = 1.0
EPS[0, 2, 1] = EPS[2, 1, 0] = EPS[1, 0, 2] = -1.0


def exact_K(lam):
    """wall factor of a sphere translating at the centre of a spherical container (drag / 6 pi mu a U)"""
    return 4 * (1 - lam**5) / (4 - 9 * lam + 10 * lam**3 - 9 * lam**5 + 4 * lam**6)


def exact_K_own(a, b):
    """same number from the radial stream function f = A/r + B r + C r^2 + D r^4, own solve"""
    def row(r):
        return [1 / r, r, r * r, r**4], [-1 / r**2, 1.0, 2 * r, 4 * r**3]
    M = np.array(row(a) + row(b))
    M = np.array([row(a)[0], row(a)[1], row(b)[0], row(b)[1]])
    co = np.linalg.solve(M, np.array([-a * a / 2, -a, 0.0, 0.0]))
    return -4 * co[1] / (3 * a)


def bspl(t):
    """cubic B-spline values, first and second derivatives (in t) on a cell, t in [0,1]; shape (q,4) each"""
    t2, t3 = t * t, t * t * t
    v = np.stack([(1 - t)**3, 3 * t3 - 6 * t2 + 4, -3 * t3 + 3 * t2 + 3 * t + 1, t3], 1) / 6
    d = np.stack([-3 * (1 - t)**2, 9 * t2 - 12 * t, -9 * t2 + 6 * t + 3, 3 * t2], 1) / 6
    dd = np.stack([6 * (1 - t), 18 * t - 12, -18 * t + 6, 6 * t], 1) / 6
    return v, d, dd


class Geo:
    def __init__(self, a, b, c2):
        self.a, self.b = a, b
        self.c1 = np.zeros(3)
        self.c2 = np.asarray(c2, float)

    def fields(self, x):
        """W^2 (G), blend B, W: values, gradients, hessians at points x (q,3)"""
        a, b = self.a, self.b
        r1 = x - self.c1
        r2 = x - self.c2
        w1 = ((r1**2).sum(1) - a * a) / (2 * a)
        w2 = (b * b - (r2**2).sum(1)) / (2 * b)
        g1 = r1 / a
        g2 = -r2 / b
        I = np.eye(3)
        S = w1 + w2
        W = w1 * w2 / S
        W1, W2 = w2**2 / S**2, w1**2 / S**2
        W11, W22, W12 = -2 * w2**2 / S**3, -2 * w1**2 / S**3, 2 * w1 * w2 / S**3
        s = w2 / S
        s1, s2 = -w2 / S**2, w1 / S**2
        s11, s22, s12 = 2 * w2 / S**3, -2 * w1 / S**3, (w2 - w1) / S**3

        def chain(F1, F2, F11, F22, F12):
            g = F1[:, None] * g1 + F2[:, None] * g2
            H = (F11[:, None, None] * g1[:, :, None] * g1[:, None, :] + F22[:, None, None] * g2[:, :, None] * g2[:, None, :]
                 + F12[:, None, None] * (g1[:, :, None] * g2[:, None, :] + g2[:, :, None] * g1[:, None, :])
                 + (F1 / a - F2 / b)[:, None, None] * I)
            return g, H
        Wg, WH = chain(W1, W2, W11, W22, W12)
        G = W * W
        Gg = 2 * W[:, None] * Wg
        GH = 2 * Wg[:, :, None] * Wg[:, None, :] + 2 * W[:, None, None] * WH
        Bp, Bpp = 6 * s * (1 - s), 6 - 12 * s
        Bv = 3 * s * s - 2 * s**3
        Bg, BH = chain(Bp * s1, Bp * s2, Bpp * s1 * s1 + Bp * s11, Bpp * s2 * s2 + Bp * s22, Bpp * s1 * s2 + Bp * s12)
        return dict(G=G, Gg=Gg, GH=GH, B=Bv, Bg=Bg, BH=BH, W=W, Wg=Wg)


# ---------------------------------------------------------------- quadrature
GL = {}


def gl(n):
    if n not in GL:
        x, w = np.polynomial.legendre.leggauss(n)
        GL[n] = ((x + 1) / 2, w / 2)
    return GL[n]


def box_dist(lo, hi, c):
    d = np.maximum(np.maximum(lo - c, c - hi), 0)
    f = np.maximum(np.abs(lo - c), np.abs(hi - c))
    return np.sqrt((d**2).sum()), np.sqrt((f**2).sum())


def pieces(lo, hi, brk, n):
    """Gauss points and weights on [lo,hi] split at the breakpoints"""
    tiny = 1e-13 * (hi - lo)
    bs = sorted([v for v in brk if lo + tiny < v < hi - tiny])
    ed = [lo] + bs + [hi]
    x, w = gl(n)
    P, Wt = [], []
    for u, v in zip(ed[:-1], ed[1:]):
        if v - u > tiny:
            P.append(u + (v - u) * x)
            Wt.append((v - u) * w)
    return np.concatenate(P), np.concatenate(Wt)


def quad_cut(lo, hi, geo, n):
    """points and weights for box ∩ {|x-c1|>a} ∩ {|x-c2|<b}: nested Gauss rules split at every exact breakpoint"""
    sph = [(geo.c1, geo.a), (geo.c2, geo.b)]
    mid = (lo + hi) / 2
    d1 = abs(np.linalg.norm(mid - geo.c1) - geo.a)
    d2 = abs(np.linalg.norm(mid - geo.c2) - geo.b)
    nrm = np.abs(mid - geo.c1) if d1 <= d2 else np.abs(mid - geo.c2)
    order = np.argsort(nrm)          # xi = smallest normal component, z = largest
    ix, ie, iz = order
    circ = []                         # circles in the (xi, eta) plane: centre, radius^2
    for c, R in sph:
        for zj in (lo[iz], hi[iz], c[iz]):
            r2 = R * R - (zj - c[iz])**2
            if r2 > 0:
                circ.append((c[ix], c[ie], r2))
    bx = []
    for cx, ce, r2 in circ:
        r = np.sqrt(r2)
        bx += [cx - r, cx + r]
        for ee in (lo[ie], hi[ie]):
            d = r2 - (ee - ce)**2
            if d > 0:
                bx += [cx - np.sqrt(d), cx + np.sqrt(d)]
    for i in range(len(circ)):       # circle-circle crossings (two spheres in one cell)
        for j in range(i + 1, len(circ)):
            x0, y0, ra = circ[i]
            x1, y1, rb = circ[j]
            D2 = (x1 - x0)**2 + (y1 - y0)**2
            if D2 < 1e-28:
                continue
            al = (ra - rb + D2) / (2 * D2)
            h2 = ra / D2 - al * al
            if h2 > 0:
                hh = np.sqrt(h2)
                bx += [x0 + al * (x1 - x0) - hh * (y1 - y0), x0 + al * (x1 - x0) + hh * (y1 - y0)]
    X, WX = pieces(lo[ix], hi[ix], bx, n)
    zx, zw = gl(n)
    P, Wt = [], []
    c1, c2, a, b = geo.c1, geo.c2, geo.a, geo.b
    for xv, xw in zip(X, WX):
        be = []
        for cx, ce, r2 in circ:
            d = r2 - (xv - cx)**2
            if d > 0:
                be += [ce - np.sqrt(d), ce + np.sqrt(d)]
        E, WE = pieces(lo[ie], hi[ie], be, n)
        # z intervals for all eta at once
        di = a * a - (xv - c1[ix])**2 - (E - c1[ie])**2
        do = b * b - (xv - c2[ix])**2 - (E - c2[ie])**2
        ok = do > 0
        so = np.sqrt(np.where(ok, do, 0))
        zl = np.maximum(lo[iz], c2[iz] - so)
        zh = np.minimum(hi[iz], c2[iz] + so)
        si = np.sqrt(np.maximum(di, 0))
        cut = di > 0
        # interval 1: [zl, min(zh, c1z - si)], interval 2: [max(zl, c1z + si), zh]; without inner cut: [zl, zh]
        for (u, v) in ((zl, np.where(cut, np.minimum(zh, c1[iz] - si), zh)),
                       (np.where(cut, np.maximum(zl, c1[iz] + si), zh), zh)):
            L = np.where(ok, v - u, 0)
            m = L > 1e-14
            if not m.any():
                continue
            pz = u[m][:, None] + L[m][:, None] * zx[None, :]
            pw = (xw * WE[m] * L[m])[:, None] * zw[None, :]
            pt = np.empty(pz.shape + (3,))
            pt[..., ix] = xv
            pt[..., ie] = E[m][:, None]
            pt[..., iz] = pz
            P.append(pt.reshape(-1, 3))
            Wt.append(pw.ravel())
    if not P:
        return np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(P), np.concatenate(Wt)


# ---------------------------------------------------------------- the discrete space
class Model:
    def __init__(self, a, b, c2, n, mode='pot', sigma=0, comps=(0, 1, 2), shift=(0.137, 0.291, 0.413), nq=5, nqc=6, sigL=6, lo=None, nc=None, h=None):
        self.geo = Geo(a, b, c2)
        self.h = h = (a / n if h is None else h)
        self.mode, self.sigma, self.comps = mode, sigma, tuple(comps)
        c2 = self.geo.c2
        self.lo = c2 - b - h * (1 + np.asarray(shift))
        self.nc = int(np.ceil((2 * b + 2.5 * h) / h))
        if lo is not None:
            self.lo, self.nc = np.asarray(lo, float), nc
        self.M = self.nc + 3
        self.nf = len(self.comps) + (1 if (sigma == 1 and mode == 'pot') else 0)
        self.expo = []
        if sigma == 2 and mode == 'pot':
            self.expo = [(i, j, k) for k in (0, 1) for i in range(sigL + 1) for j in range(sigL + 1 - i - k) if i + j + k > 0]
        self.ng = len(self.expo)
        self.nq, self.nqc = nq, nqc

    def cell_quad(self, ijk):
        lo = self.lo + self.h * np.asarray(ijk)
        hi = lo + self.h
        g = self.geo
        mn1, mx1 = box_dist(lo, hi, g.c1)
        mn2, mx2 = box_dist(lo, hi, g.c2)
        if mx1 <= g.a or mn2 >= g.b:
            return None
        if mn1 >= g.a and mx2 <= g.b:
            x, w = gl(self.nq)
            X = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1).reshape(-1, 3)
            Wq = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
            return lo + self.h * X, self.h**3 * Wq, False
        P, Wq = quad_cut(lo, hi, g, self.nqc)
        if len(Wq) == 0:
            return None
        return P, Wq, True

    def basis(self, ijk, x):
        """N and derivatives of the 64 scalar splines alive on cell ijk at points x: N (q,64), dN (q,3,64), ddN (q,3,3,64)"""
        h = self.h
        t = (x - (self.lo + h * np.asarray(ijk))) / h
        v = [bspl(t[:, d]) for d in range(3)]
        q = len(x)

        def tp(ox, oy, oz):
            return (v[0][ox][:, :, None, None] * v[1][oy][:, None, :, None] * v[2][oz][:, None, None, :]).reshape(q, 64) / h**(ox + oy + oz)
        N = tp(0, 0, 0)
        dN = np.stack([tp(1, 0, 0), tp(0, 1, 0), tp(0, 0, 1)], 1)
        ddN = np.empty((q, 3, 3, 64))
        o = np.eye(3, dtype=int)
        for l in range(3):
            for j in range(l, 3):
                ddN[:, l, j] = ddN[:, j, l] = tp(*(o[l] + o[j]))
        return N, dN, ddN

    def index(self, ijk):
        M = self.M
        i, j, k = ijk
        I = (np.arange(4)[:, None, None] + i) * M * M + (np.arange(4)[None, :, None] + j) * M + (np.arange(4)[None, None, :] + k)
        return I.ravel()

    def grad_u(self, ijk, x):
        """velocity (q,3,nd) and velocity gradient d_l u_i (q,3,3,nd) of every local unknown; nd = 64 * fields"""
        f = self.geo.fields(x)
        N, dN, ddN = self.basis(ijk, x)
        q = len(x)
        U, GU = [], []
        if self.mode == 'pot':
            D = f['Gg'][:, :, None] * N[:, None, :] + f['G'][:, None, None] * dN                      # d_j (W^2 N)
            H = (f['GH'][:, :, :, None] * N[:, None, None, :] + f['Gg'][:, :, None, None] * dN[:, None, :, :]
                 + f['Gg'][:, None, :, None] * dN[:, :, None, :] + f['G'][:, None, None, None] * ddN)   # d_l d_j (W^2 N)
            for k in self.comps:
                U.append(np.einsum('ij,qjm->qim', EPS[:, :, k], D))
                GU.append(np.einsum('ij,qljm->qlim', EPS[:, :, k], H))
            if self.sigma == 2:
                r = x - self.geo.c1
                rho = np.sqrt((r**2).sum(1))
                nn = r / rho[:, None]
                I3 = np.eye(3)
                dn = (I3[None] - nn[:, :, None] * nn[:, None, :]) / rho[:, None, None]                 # d_l n_i
                ddn = (-np.einsum('li,qm->qmli', I3, nn) - np.einsum('im,ql->qmli', I3, nn) - np.einsum('lm,qi->qmli', I3, nn)
                       + 3 * np.einsum('qi,ql,qm->qmli', nn, nn, nn)) / (rho**2)[:, None, None, None]    # d_m d_l n_i
                gs = np.empty((q, 3, self.ng))
                hs = np.empty((q, 3, 3, self.ng))
                for m, ex in enumerate(self.expo):
                    def mono(e):
                        if min(e) < 0:
                            return np.zeros(q)
                        return nn[:, 0]**e[0] * nn[:, 1]**e[1] * nn[:, 2]**e[2]
                    d1 = np.zeros((q, 3))
                    d2 = np.zeros((q, 3, 3))
                    for i in range(3):
                        ei = list(ex)
                        ei[i] -= 1
                        d1[:, i] = ex[i] * mono(ei)
                        for j in range(3):
                            ej = list(ei)
                            ej[j] -= 1
                            d2[:, i, j] = ex[i] * ei[j] * mono(ej)
                    gs[:, :, m] = np.einsum('qi,qli->ql', d1, dn)
                    hs[:, :, :, m] = np.einsum('qij,qmi,qlj->qml', d2, dn, dn) + np.einsum('qi,qmli->qml', d1, ddn)
                U.append(np.einsum('ijk,qj,qkm->qim', EPS, f['Bg'], gs))
                GU.append(np.einsum('ijk,qlj,qkm->qlim', EPS, f['BH'], gs) + np.einsum('ijk,qj,qlkm->qlim', EPS, f['Bg'], hs))
            if self.sigma == 1:
                U.append(np.einsum('ijk,qj,qkm->qim', EPS, f['Bg'], dN))
                GU.append(np.einsum('ijk,qlj,qkm->qlim', EPS, f['BH'], dN) + np.einsum('ijk,qj,qlkm->qlim', EPS, f['Bg'], ddN))
        else:                                                                                           # weight times velocity
            WN = f['W'][:, None] * N
            dWN = f['Wg'][:, :, None] * N[:, None, :] + f['W'][:, None, None] * dN
            for k in self.comps:
                u = np.zeros((q, 3, 64))
                u[:, k] = WN
                g = np.zeros((q, 3, 3, 64))
                g[:, :, k] = dWN
                U.append(u)
                GU.append(g)
        return np.concatenate(U, 2), np.concatenate(GU, 3), f

    def lift(self, x, f, kind, d):
        """velocity and gradient of the lift for a unit motion of the inner sphere: kind 't' or 'r', axis d"""
        r = x - self.geo.c1
        q = len(x)
        e = np.zeros(3)
        e[d] = 1.0
        if kind == 't':
            vel = np.tile(e, (q, 1))
            gvel = np.zeros((q, 3, 3))
            a = 0.5 * np.cross(e, r)
            ga = np.tile(0.5 * np.einsum('kml,m->lk', EPS, e), (q, 1, 1))                # d_l a_k
        else:
            vel = np.cross(e, r)
            gvel = np.tile(np.einsum('iml,m->li', EPS, e), (q, 1, 1))                    # d_l v_i
            a = -0.5 * (r**2).sum(1)[:, None] * e
            ga = -r[:, :, None] * e[None, None, :]
        if self.mode == 'pot':
            u = np.cross(f['Bg'], a) + f['B'][:, None] * vel
            gu = (np.einsum('ijk,qlj,qk->qli', EPS, f['BH'], a) + np.einsum('ijk,qj,qlk->qli', EPS, f['Bg'], ga)
                  + f['Bg'][:, :, None] * vel[:, None, :] + f['B'][:, None, None] * gvel)
        else:
            u = f['B'][:, None] * vel
            gu = f['Bg'][:, :, None] * vel[:, None, :] + f['B'][:, None, None] * gvel
        return u, gu

    def assemble(self, motions, chunk=150, log=None):
        M3 = self.M**3
        ndof = self.nf * M3 + self.ng
        K = sp.csr_matrix((ndof, ndof))
        g = np.zeros((len(motions), ndof))
        c = np.zeros((len(motions), len(motions)))
        vol = 0.0
        ncell = ncut = npts = 0
        divmax = gmax = 0.0
        div2 = grad2 = 0.0
        rows, cols, vals = [], [], []
        acc = []
        t0 = time.time()
        for i in range(self.nc):
            for j in range(self.nc):
                for k in range(self.nc):
                    cq = self.cell_quad((i, j, k))
                    if cq is None:
                        continue
                    x, w, iscut = cq
                    ncell += 1
                    ncut += iscut
                    npts += len(w)
                    vol += w.sum()
                    U, GU, f = self.grad_u((i, j, k), x)
                    nd = GU.shape[3]
                    E = 0.5 * (GU + GU.transpose(0, 2, 1, 3)).reshape(len(w), 9, nd)
                    Ew = E * w[:, None, None]
                    Ke = np.einsum('qsm,qsn->mn', Ew, E, optimize=True) if False else (Ew.reshape(-1, nd).T @ E.reshape(-1, nd))
                    I = self.index((i, j, k))
                    dof = np.concatenate([I + fi * M3 for fi in range(self.nf)] + [self.nf * M3 + np.arange(self.ng)])
                    rows.append(np.repeat(dof, nd))
                    cols.append(np.tile(dof, nd))
                    vals.append(Ke.ravel())
                    EL = []
                    for (kind, d) in motions:
                        u, gu = self.lift(x, f, kind, d)
                        EL.append(0.5 * (gu + gu.transpose(0, 2, 1)).reshape(len(w), 9))
                        tr = np.abs(np.einsum('qii->q', gu))
                        divmax = max(divmax, tr.max())
                    for mi in range(len(motions)):
                        np.add.at(g[mi], dof, np.einsum('qsm,qs->m', Ew, EL[mi]))
                        for mj in range(len(motions)):
                            c[mi, mj] += (w[:, None] * EL[mi] * EL[mj]).sum()
                    tr = np.einsum('qiim->qm', GU)
                    divmax = max(divmax, np.abs(tr).max())
                    gmax = max(gmax, np.abs(GU).max())
                    if len(rows) >= chunk:
                        acc.append(sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)).tocsr())
                        rows, cols, vals = [], [], []
                        if len(acc) >= 8:
                            K = K + sum(acc[1:], acc[0])
                            acc = []
            if log:
                print("  slab %d/%d cells %d cut %d  %.0fs" % (i + 1, self.nc, ncell, ncut, time.time() - t0), flush=True)
        if rows:
            acc.append(sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)).tocsr())
        if acc:
            K = K + sum(acc[1:], acc[0])
        dg = K.diagonal()
        act = np.nonzero(dg > 0)[0]
        K = K[act][:, act].tocsr()
        info = dict(ncell=ncell, ncut=ncut, npts=npts, vol=vol, ndof_all=int(ndof), nact=int(len(act)), nnz=int(K.nnz),
                    div_basis_max=float(divmax), grad_basis_max=float(gmax))
        return K, g[:, act], c, act, info

    def eval_u(self, pts, xfull, motion):
        """velocity at points (one by one) for the solution vector xfull (all unknowns) and a unit motion"""
        out = np.zeros((len(pts), 3))
        M3 = self.M**3
        for n, p in enumerate(pts):
            ijk = np.floor((p - self.lo) / self.h).astype(int)
            U, GU, f = self.grad_u(ijk, p[None, :])
            I = self.index(ijk)
            dof = np.concatenate([I + fi * M3 for fi in range(self.nf)] + [self.nf * M3 + np.arange(self.ng)])
            u, gu = self.lift(p[None, :], f, *motion)
            out[n] = u[0] + U[0] @ xfull[dof]
        return out


def pcg(K, b, tol=1e-13, maxit=20000):
    """Jacobi-preconditioned conjugate gradients on K x = b (K may be semi-definite, b consistent).
    Returns x, the history of the functional J = x'Kx/2 - b'x, and the extreme Ritz values of the scaled matrix."""
    d = 1.0 / K.diagonal()
    x = np.zeros_like(b)
    r = b.copy()
    z = d * r
    p = z.copy()
    rz = r @ z
    rz0 = rz
    J = [0.0]
    al, be = [], []
    for it in range(maxit):
        Kp = K @ p
        a = rz / (p @ Kp)
        x += a * p
        r -= a * Kp
        J.append(J[-1] - 0.5 * a * rz)
        z = d * r
        rzn = r @ z
        al.append(a)
        if rzn <= tol * tol * rz0:
            break
        if it > 400 and J[-401] - J[-1] <= 1e-13 * abs(J[-1]):      # energy gained in the last 400 steps
            break
        be.append(rzn / rz)
        p = z + be[-1] * p
        rz = rzn
    m = len(al)
    from scipy.linalg import eigvalsh_tridiagonal
    dg = np.array([1 / al[i] + (be[i - 1] / al[i - 1] if i > 0 else 0) for i in range(m)])
    od = np.array([np.sqrt(be[i]) / al[i] for i in range(m - 1)])
    ritz = eigvalsh_tridiagonal(dg, od) if m > 1 else dg
    return x, np.array(J), (float(ritz[0]), float(ritz[-1]))


def steps_to(J, rel):
    Jf = J[-1]
    ok = np.nonzero(np.abs(J - Jf) <= rel * abs(Jf))[0]
    return int(ok[0])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2, help='cells in one inner radius')
    ap.add_argument('--gap', type=float, default=1.0)
    ap.add_argument('--ecc', type=float, nargs=3, default=[0, 0, 0], help='centre of the outer sphere, in gaps')
    ap.add_argument('--mode', default='pot')
    ap.add_argument('--sigma', type=int, default=0)
    ap.add_argument('--comps', default='012')
    ap.add_argument('--motions', default='t2,r2')
    ap.add_argument('--dense', type=int, default=0)
    ap.add_argument('--sigL', type=int, default=6)
    ap.add_argument('--maxit', type=int, default=20000)
    ap.add_argument('--nq', type=int, default=5)
    ap.add_argument('--nqc', type=int, default=6)
    ap.add_argument('--shift', type=float, nargs=3, default=[0.137, 0.291, 0.413])
    ap.add_argument('--out', default='')
    A = ap.parse_args(argv)
    a, b = 1.0, 1.0 + A.gap
    c2 = A.gap * np.asarray(A.ecc)
    motions = [(m[0], int(m[1])) for m in A.motions.split(',')]
    mod = Model(a, b, c2, A.n, mode=A.mode, sigma=A.sigma, sigL=A.sigL, comps=[int(ch) for ch in A.comps], shift=A.shift, nq=A.nq, nqc=A.nqc)
    t0 = time.time()
    K, g, c, act, info = mod.assemble(motions, log=True)
    res = dict(args=vars(A), info=info)
    volx = 4 * np.pi / 3 * (b**3 - a**3)
    res['vol_err'] = info['vol'] / volx - 1
    lam = a / b
    Kx = exact_K(lam)
    res['exact_K'] = Kx
    res['exact_K_own'] = exact_K_own(a, b)
    res['exact_T'] = 1 / (1 - lam**3)
    print("assembled: %s  vol err %.2e  %.0fs" % (info, res['vol_err'], time.time() - t0), flush=True)
    scale = {'t': 6 * np.pi, 'r': 8 * np.pi}
    X = []
    res['runs'] = []
    for mi, mo in enumerate(motions):
        x, J, ritz = pcg(K, -g[mi], maxit=A.maxit)
        X.append(x)
        R = 2 * (c[mi, mi] + 2 * J[-1]) / scale[mo[0]]
        R0 = 2 * c[mi, mi] / scale[mo[0]]
        ex = Kx if mo[0] == 't' else res['exact_T']
        rr = dict(motion=mo, coef=R, lift_only=R0, exact_concentric=ex, rel_err=R / ex - 1, iters=len(J) - 1,
                  steps_1e6=steps_to(J, 1e-6), steps_1e8=steps_to(J, 1e-8), steps_1e10=steps_to(J, 1e-10),
                  ritz_min=ritz[0], ritz_max=ritz[1], res_true=float(np.linalg.norm(K @ x + g[mi]) / np.linalg.norm(g[mi])))
        res['runs'].append(rr)
        print(rr, flush=True)
    if len(motions) > 1:
        Rm = np.zeros((len(motions), len(motions)))
        for mi in range(len(motions)):
            for mj in range(len(motions)):
                Rm[mi, mj] = 2 * (c[mi, mj] + g[mi] @ X[mj])
        res['Rmatrix'] = Rm.tolist()
    # independent divergence check: central differences of the evaluated velocity at random fluid points
    rng = np.random.default_rng(7)
    pts = []
    while len(pts) < 40:
        p = mod.geo.c2 + (rng.random(3) * 2 - 1) * b
        if np.linalg.norm(p) > a + 0.02 * A.gap and np.linalg.norm(p - mod.geo.c2) < b - 0.02 * A.gap:
            pts.append(p)
    pts = np.array(pts)
    xf = np.zeros(mod.nf * mod.M**3 + mod.ng)
    xf[act] = X[0]
    hh = 1e-4 * mod.h
    dv = np.zeros(len(pts))
    gn = np.zeros(len(pts))
    for d in range(3):
        e = np.zeros(3)
        e[d] = hh
        up = mod.eval_u(pts + e, xf, motions[0])
        um = mod.eval_u(pts - e, xf, motions[0])
        dv += (up[:, d] - um[:, d]) / (2 * hh)
        gn += (((up - um) / (2 * hh))**2).sum(1)
    res['fd_div_max'] = float(np.abs(dv).max())
    res['fd_grad_rms'] = float(np.sqrt(gn.mean()))
    # no-slip check on both spheres
    dirs = rng.normal(size=(30, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    ui = mod.eval_u(dirs * a * (1 + 1e-12), xf, motions[0])
    uo = mod.eval_u(mod.geo.c2 + dirs * b * (1 - 1e-12), xf, motions[0])
    e = np.zeros(3)
    e[motions[0][1]] = 1
    ub = np.tile(e, (30, 1)) if motions[0][0] == 't' else np.cross(e, dirs * a)
    res['slip_inner'] = float(np.abs(ui - ub).max())
    res['slip_outer'] = float(np.abs(uo).max())
    print("fd div max %.2e (grad rms %.2e)  slip %.1e %.1e" % (res['fd_div_max'], res['fd_grad_rms'], res['slip_inner'], res['slip_outer']), flush=True)
    if A.dense:
        d = 1 / np.sqrt(K.diagonal())
        Ks = (K.toarray() * d[:, None]) * d[None, :]
        ev = np.linalg.eigvalsh(Ks)
        mx = ev[-1]
        res['eig'] = dict(n=len(ev), max=float(mx), min=float(ev[0]),
                          below={('%g' % t): int((ev < t * mx).sum()) for t in (1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)},
                          quantiles=[float(v) for v in np.quantile(ev, [0, 0.01, 0.1, 0.25, 0.333, 0.5, 0.75, 1])])
        # energy share of the solution in the low part of the spectrum
        print("eig", res['eig'], flush=True)
    res['seconds'] = time.time() - t0
    if A.out:
        json.dump(res, open(A.out, 'w'), indent=1, default=float)
    return res


def prolong(Mf, Mc):
    """coarse cubic B-splines (spacing 2h) as sums of fine ones: one direction"""
    P = sp.lil_matrix((Mf, Mc))
    for J in range(Mc):
        for k, c in enumerate((1, 4, 6, 4, 1)):
            i = 2 * J - 3 + k
            if 0 <= i < Mf:
                P[i, J] = c / 8.0
    return P.tocsr()


def pcg_pre(K, b, prec, maxit=3000):
    x = np.zeros_like(b)
    r = b.copy()
    z = prec(r)
    p = z.copy()
    rz = r @ z
    J = [0.0]
    for it in range(maxit):
        Kp = K @ p
        a = rz / (p @ Kp)
        x += a * p
        r -= a * Kp
        J.append(J[-1] - 0.5 * a * rz)
        if it > 60 and J[-61] - J[-1] <= 1e-13 * abs(J[-1]):
            break
        z = prec(r)
        rzn = r @ z
        p = z + (rzn / rz) * p
        rz = rzn
    return x, np.array(J)


def main_ml(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--gap', type=float, default=1.0)
    ap.add_argument('--ecc', type=float, nargs=3, default=[0, 0, 0])
    ap.add_argument('--sigma', type=int, default=0)
    ap.add_argument('--sigL', type=int, default=6)
    ap.add_argument('--motions', default='t2')
    ap.add_argument('--levels', type=int, default=2)
    ap.add_argument('--coarse', default='exact')
    ap.add_argument('--out', default='')
    A = ap.parse_args(argv)
    a, b = 1.0, 1.0 + A.gap
    c2 = A.gap * np.asarray(A.ecc)
    motions = [(m[0], int(m[1])) for m in A.motions.split(',')]
    L = A.levels
    h = a / A.n
    nc = int(np.ceil((2 * b + 2.5 * h) / h))
    nc += (-nc) % 2**(L - 1)
    lo = c2 - b - h * (1 + np.array([0.137, 0.291, 0.413]))
    mods, Ks, acts, Ps = [], [], [], []
    t0 = time.time()
    for l in range(L):
        m = Model(a, b, c2, A.n, sigma=A.sigma, sigL=A.sigL, lo=lo, nc=nc // 2**l, h=h * 2**l)
        K, g, c, act, info = m.assemble(motions if l == 0 else [])
        if l == 0:
            g0, c0, info0 = g, c, info
        mods.append(m)
        Ks.append(K)
        acts.append(act)
        print("level %d: n %g nact %d  %.0fs" % (l, A.n / 2**l, len(act), time.time() - t0), flush=True)
    for l in range(1, L):                       # transfer from level l to level l-1
        P1 = prolong(mods[l - 1].M, mods[l].M)
        P3 = sp.kron(sp.kron(P1, P1), P1)
        blocks = [P3] * mods[l].nf + ([sp.identity(mods[l].ng)] if mods[l].ng else [])
        P = sp.block_diag(blocks).tocsr()
        Ps.append(P[acts[l - 1]][:, acts[l]].tocsr())
    Dinv = [1.0 / K.diagonal() for K in Ks]
    Kc = Ks[-1].toarray()
    dc = 1 / np.sqrt(np.diag(Kc))
    ev, V = np.linalg.eigh(Kc * dc[:, None] * dc[None, :])
    keep = ev > 1e-9 * ev[-1]
    Vk = V[:, keep] * dc[:, None]
    einv = 1 / ev[keep]
    nlow = int((~keep).sum())

    def prec(r):
        rs = [r]
        for P in Ps:
            rs.append(P.T @ rs[-1])
        zs = [Dinv[l] * rs[l] for l in range(L)]
        if A.coarse == 'exact':
            zs[-1] = Vk @ (einv * (Vk.T @ rs[-1]))
        z = zs[-1]
        for l in range(L - 2, -1, -1):
            z = zs[l] + Ps[l] @ z
        return z
    lam = a / b
    res = dict(args=vars(A), nact=[int(len(x)) for x in acts], coarse_dropped=nlow, runs=[])
    for mi, mo in enumerate(motions):
        x, J = pcg_pre(Ks[0], -g0[mi], prec)
        sc = 6 * np.pi if mo[0] == 't' else 8 * np.pi
        ex = exact_K(lam) if mo[0] == 't' else 1 / (1 - lam**3)
        rr = dict(motion=mo, coef=2 * (c0[mi, mi] + 2 * J[-1]) / sc, exact_concentric=ex, iters=len(J) - 1,
                  steps_1e6=steps_to(J, 1e-6), steps_1e8=steps_to(J, 1e-8), steps_1e10=steps_to(J, 1e-10),
                  res_true=float(np.linalg.norm(Ks[0] @ x + g0[mi]) / np.linalg.norm(g0[mi])))
        rr['rel_err'] = rr['coef'] / ex - 1
        res['runs'].append(rr)
        print(rr, flush=True)
    res['seconds'] = time.time() - t0
    if A.out:
        json.dump(res, open(A.out, 'w'), indent=1, default=float)
    return res


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'ml':
        main_ml(sys.argv[2:])
    else:
        main()
