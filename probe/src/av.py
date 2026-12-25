"""2-D test code: one backward-Euler step of a viscous flow in the unit box with immersed regions that may change volume.
Velocity forms:
  N   : u = curl(psi)                                       (psi: clamped cubic splines, psi = dpsi/dn = 0 on the walls)
  T   : N + W grad(phi) in each region                      (phi: cubic splines that touch the region)
  V   : N + W v in each region                              (v: a spline vector)
  Pen : u = spline vector (zero on walls) + W v in each region, with a large volume stiffness in the fluid
Optional one number q times a fixed source field (source in region 0, sink in region 1) with a closed-form wall lift.
All integrals: Gauss rule a cell on the box, and a polar rule in each region whose angular and radial panels end on
the lattice lines.  Direct sparse solve after diagonal scaling."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.interpolate import BSpline, PPoly

class Sp1:
    def __init__(s, n):
        s.n = n; t = np.r_[[0.0] * 3, np.linspace(0, 1, n + 1), [1.0] * 3]; s.nb = n + 3; s.c = np.zeros((n, 4, 4))
        for i in range(s.nb):
            cc = np.zeros(s.nb); cc[i] = 1.0; pp = PPoly.from_spline(BSpline(t, cc, 3))
            for cell in range(max(0, i - 3), min(n - 1, i) + 1): s.c[cell, i - cell, :] = pp.c[:, cell + 3]
    def ev(s, x, d):
        cell = np.clip(np.floor(x * s.n).astype(int), 0, s.n - 1); xi = (x - cell / s.n)[:, None]; c = s.c[cell]
        if d == 0: v = ((c[:, :, 0] * xi + c[:, :, 1]) * xi + c[:, :, 2]) * xi + c[:, :, 3]
        elif d == 1: v = (3 * c[:, :, 0] * xi + 2 * c[:, :, 1]) * xi + c[:, :, 2]
        else: v = 6 * c[:, :, 0] * xi + 2 * c[:, :, 1]
        return cell, v

_SP = {}
def sp1(n):
    if n not in _SP: _SP[n] = Sp1(n)
    return _SP[n]

def tens(n, x, y, dx, dy):
    """rows = points, columns = all (n+3)^2 tensor splines; derivative orders dx, dy."""
    S = sp1(n); cx, vx = S.ev(x, dx); cy, vy = S.ev(y, dy); a = np.arange(4)
    I = (cx[:, None, None] + a[None, :, None]) * S.nb + (cy[:, None, None] + a[None, None, :])
    V = vx[:, :, None] * vy[:, None, :]; r = np.repeat(np.arange(len(x)), 16)
    return sp.csr_matrix((V.ravel(), (r, I.ravel())), shape=(len(x), S.nb * S.nb))

def gauss_box(n, ng=6):
    g, w = np.polynomial.legendre.leggauss(ng); h = 1.0 / n
    x1 = (np.arange(n)[:, None] + 0.5 + 0.5 * g[None, :]).ravel() * h; w1 = np.tile(w * h / 2, n)
    X, Y = np.meshgrid(x1, x1, indexing='ij'); W = w1[:, None] * w1[None, :]
    return X.ravel(), Y.ravel(), W.ravel()

def region(c, a, b=None, al=0.0, rho=1.0, mu=1.0, kap=0.0, p0=0.0, grav=(0.0, 0.0)):
    b = a if b is None else b
    return dict(c=c, a=a, b=b, al=al, rho=rho, mu=mu, kap=kap, p0=p0, grav=grav, w0=min(a, b) / 2)

def polar(reg, n, sbreaks=(), ngs=8, ngt=4, dth=0.12, smul=1, srange=(0.0, 1.0)):
    """points and weights in an ellipse; panels end where circles of the map touch or cross lattice lines."""
    cx, cy = reg['c']; a, b, al = reg['a'], reg['b'], reg['al']; h = 1.0 / n
    Ax, Bx, Ay, By = a * np.cos(al), -b * np.sin(al), a * np.sin(al), b * np.cos(al)
    ampx, ampy = np.hypot(Ax, Bx), np.hypot(Ay, By); phx, phy = np.arctan2(Bx, Ax), np.arctan2(By, Ay)
    k = np.arange(n + 1) * h
    s0, s1 = srange
    sb = np.r_[s0, s1, np.abs(k - cx) / ampx, np.abs(k - cy) / ampy, np.array(sbreaks, float),
               np.linspace(s0, s1, smul * max(6, int(np.ceil(2 * (s1 - s0) * max(a, b) * n))) + 1)]
    sb = np.unique(sb[(sb >= s0) & (sb <= s1)]); sb = sb[np.r_[True, np.diff(sb) > 1e-10]]
    gs, ws = np.polynomial.legendre.leggauss(ngs); gt, wt = np.polynomial.legendre.leggauss(ngt)
    X = []; Y = []; Wq = []; SS = []; TT = []
    tb0 = np.linspace(0, 2 * np.pi, int(np.ceil(2 * np.pi / dth)) + 1)
    for i in range(len(sb) - 1):
        xi = 0.5 + 0.5 * gs; dl = sb[i + 1] - sb[i]                    # graded to both ends: half-power terms at a touching line
        s_n = sb[i] + dl * xi * xi * (3 - 2 * xi); s_w = dl * 6 * xi * (1 - xi) * 0.5 * ws
        for s, w_s in zip(s_n, s_w):
            tb = [tb0]
            for C, amp, ph in (((k - cx) / s, ampx, phx), ((k - cy) / s, ampy, phy)):
                C = C[np.abs(C) < amp]; ac = np.arccos(C / amp); tb += [np.mod(ph + ac, 2 * np.pi), np.mod(ph - ac, 2 * np.pi)]
            tb = np.unique(np.concatenate(tb)); tb = tb[np.r_[True, np.diff(tb) > 1e-12]]
            mid = 0.5 * (tb[:-1] + tb[1:]); hw = 0.5 * (tb[1:] - tb[:-1])
            t = (mid[:, None] + hw[:, None] * gt[None, :]).ravel(); w_t = (hw[:, None] * wt[None, :]).ravel()
            X.append(cx + s * (Ax * np.cos(t) + Bx * np.sin(t))); Y.append(cy + s * (Ay * np.cos(t) + By * np.sin(t)))
            Wq.append(a * b * s * w_s * w_t); SS.append(np.full(len(t), s)); TT.append(t)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(Wq)

def weight(reg, x, y):
    """W = w0 (1 - X^2/a^2 - Y^2/b^2) (slope 1 on a disc's edge), with gradient and second derivatives."""
    cx, cy = reg['c']; a, b, al, w0 = reg['a'], reg['b'], reg['al'], reg['w0']; c, s = np.cos(al), np.sin(al)
    dx, dy = x - cx, y - cy; Xl = c * dx + s * dy; Yl = -s * dx + c * dy
    W = w0 * (1 - Xl ** 2 / a ** 2 - Yl ** 2 / b ** 2); gX = -2 * w0 * Xl / a ** 2; gY = -2 * w0 * Yl / b ** 2
    Wx = c * gX - s * gY; Wy = s * gX + c * gY; hX, hY = -2 * w0 / a ** 2, -2 * w0 / b ** 2
    return W, Wx, Wy, c * c * hX + s * s * hY, c * s * (hX - hY), s * s * hX + c * c * hY

# ---------- the fixed source field ----------
def _bumpH(r2, a):
    """radial source field g = H d of a unit source spread as (1 - r^2/a^2)^3; returns H, dH/d(r^2)."""
    t = r2 / a ** 2; inn = t < 1; H = np.empty_like(r2); dH = np.empty_like(r2)
    H[inn] = (4 - 6 * t[inn] + 4 * t[inn] ** 2 - t[inn] ** 3) / (2 * np.pi * a ** 2)
    dH[inn] = (-6 + 8 * t[inn] - 3 * t[inn] ** 2) / (2 * np.pi * a ** 4)
    H[~inn] = 1 / (2 * np.pi * r2[~inn]); dH[~inn] = -1 / (2 * np.pi * r2[~inn] ** 2)
    return H, dH

def _radial(x, y, p, Hfun):
    dx, dy = x - p[0], y - p[1]; r2 = dx * dx + dy * dy; H, dH = Hfun(r2)
    return np.array([H * dx, H * dy, H + 2 * dH * dx * dx, 2 * dH * dx * dy, 2 * dH * dx * dy, H + 2 * dH * dy * dy])

def _point(x, y, p):
    return _radial(x, y, p, lambda r2: (1 / (2 * np.pi * r2), -1 / (2 * np.pi * r2 ** 2)))

def _S(z):
    z = np.clip(z, 0, 1)
    return (z ** 4 * (35 - 84 * z + 70 * z ** 2 - 20 * z ** 3), 140 * z ** 3 * (1 - z) ** 3, 420 * z ** 2 * (1 - z) ** 2 * (1 - 2 * z))

def _m(t, dl):
    lo = t < 0.5; z = np.where(lo, t, 1 - t) / dl; sg = np.where(lo, 1.0, -1.0); S0, S1, S2 = _S(z)
    return S0, sg * S1 / dl, S2 / dl ** 2

def qfield(x, y, pts, aa, dl):
    """source at pts[0] (spread radius aa[0]) minus source at pts[1], minus curl(chi Psi): zero on the walls.
    returns the 6 rows u1, u2, du1/dx, du1/dy, du2/dx, du2/dy."""
    g = _radial(x, y, pts[0], lambda r2: _bumpH(r2, aa[0])) - _radial(x, y, pts[1], lambda r2: _bumpH(r2, aa[1]))
    mx, mx1, mx2 = _m(x, dl); my, my1, my2 = _m(y, dl)
    near = (mx * my) < 1
    if near.any():
        xn, yn = x[near], y[near]; gp = _point(xn, yn, pts[0]) - _point(xn, yn, pts[1])
        e = np.array(pts[1]) - np.array(pts[0]); e = e / np.hypot(*e)
        th = [np.arctan2(-e[1] * (xn - p[0]) + e[0] * (yn - p[1]), e[0] * (xn - p[0]) + e[1] * (yn - p[1])) for p in pts]
        Psi = np.mod(th[0] - th[1] + np.pi, 2 * np.pi) - np.pi; Psi = Psi / (2 * np.pi)
        a, a1, a2 = mx[near], mx1[near], mx2[near]; b, b1, b2 = my[near], my1[near], my2[near]
        chi = 1 - a * b; chx = -a1 * b; chy = -a * b1; chxx = -a2 * b; chxy = -a1 * b1; chyy = -a * b2
        Px, Py = -gp[1], gp[0]; c1, c2 = chy, -chx
        L = np.array([chi * gp[0] + Psi * c1, chi * gp[1] + Psi * c2,
                      chx * gp[0] + chi * gp[2] + Px * c1 + Psi * chxy, chy * gp[0] + chi * gp[3] + Py * c1 + Psi * chyy,
                      chx * gp[1] + chi * gp[4] + Px * c2 - Psi * chxx, chy * gp[1] + chi * gp[5] + Py * c2 - Psi * chxy])
        g[:, near] -= L
    return g

def unifdiff(x, y, c, R, a):
    """(uniform spread over the disc) minus (the bump spread), a field that is zero outside the disc."""
    return _radial(x, y, c, lambda r2: (np.full_like(r2, 1 / (2 * np.pi * R * R)), np.zeros_like(r2))) \
        - _radial(x, y, c, lambda r2: _bumpH(r2, a))

# ---------- the model ----------
class Model:
    def __init__(s, n, form, regs, rho=1.0, mu=1.0, kapf=1e7, q=None, ngb=6, pq=None):
        """q = dict(pts=[p0, p1], aa=[a0, a1], unif=bool, dl=0.12) or None; pq = keyword overrides of the polar rule."""
        s.n, s.form, s.regs, s.rho, s.mu, s.q = n, form, regs, rho, mu, q
        s.kapf = kapf if form == 'Pen' else 0.0; nb = n + 3; pq = pq or {}; s.pq = pq
        ii, jj = np.meshgrid(np.arange(nb), np.arange(nb), indexing='ij'); drop = 1 if form == 'Pen' else 2
        ins = ((ii >= drop) & (ii < nb - drop) & (jj >= drop) & (jj < nb - drop)).ravel()
        s.blocks = []                                                  # (name, list of full spline indices)
        base = np.flatnonzero(ins)
        if form == 'Pen': s.blocks += [('U1', base), ('U2', base)]
        else: s.blocks += [('psi', base)]
        s.bx = gauss_box(n, ngb); s.pp = []
        for k, r in enumerate(regs):
            sbk = [q['aa'][k] / r['a']] if (q and q.get('unif')) else []
            x, y, w = polar(r, n, sbreaks=sbk, **pq); s.pp.append((x, y, w))
            if form == 'N': continue
            used = np.flatnonzero(np.asarray(abs(tens(n, x, y, 0, 0)).sum(axis=0)).ravel() > 0)
            if form[0] == 'T':
                s.blocks += [('phi%d' % k, used)]
                if form in ('TRa', 'TRb', 'TRm', 'TRw'):               # one-sided ridge: curl(W^2 chi) inside the region
                    if form == 'TRw':                                  # TRm with a band two cells wider on each side
                        t = np.linspace(0, 2 * np.pi, 64 * n, endpoint=False); c_, s_ = np.cos(r['al']), np.sin(r['al']); bl = []
                        for sc in 1 + np.linspace(-2, 2, 9) / (n * min(r['a'], r['b'])):
                            xb = r['c'][0] + sc * (r['a'] * np.cos(t) * c_ - r['b'] * np.sin(t) * s_); yb = r['c'][1] + sc * (r['a'] * np.cos(t) * s_ + r['b'] * np.sin(t) * c_)
                            bl.append(np.flatnonzero(np.asarray(abs(tens(n, xb, yb, 0, 0)).sum(axis=0)).ravel() > 0))
                        s.blocks += [('chi%d' % k, np.unique(np.concatenate(bl)))]
                    elif form in ('TRb', 'TRm'):                                  # only the splines that touch the surface
                        t = np.linspace(0, 2 * np.pi, 64 * n, endpoint=False); c_, s_ = np.cos(r['al']), np.sin(r['al'])
                        xb = r['c'][0] + r['a'] * np.cos(t) * c_ - r['b'] * np.sin(t) * s_; yb = r['c'][1] + r['a'] * np.cos(t) * s_ + r['b'] * np.sin(t) * c_
                        band = np.flatnonzero(np.asarray(abs(tens(n, xb, yb, 0, 0)).sum(axis=0)).ravel() > 0); s.blocks += [('chi%d' % k, np.intersect1d(used, band))]
                    else: s.blocks += [('chi%d' % k, used)]
            else: s.blocks += [('v1_%d' % k, used), ('v2_%d' % k, used)]
        s.sh = []
        if form in ('TRm', 'TRw'):                                     # a lattice spline near W_+^2 for each region (any such spline will do)
            xg, yg, wg = s.bx; T0 = tens(n, xg, yg, 0, 0); Mg = (T0.T @ sp.diags(wg) @ T0).tocsc(); lu = spl.splu(Mg)
            for r in regs:
                Wg = weight(r, xg, yg)[0]; s.sh.append(lu.solve(T0.T @ (wg * np.where(Wg > 0, Wg, 0.0) ** 2)))
        s.off = {}; o = 0
        for name, idx in s.blocks: s.off[name] = (o, idx); o += len(idx)
        s.nq = o if (q and form != 'Pen') else None; s.N = o + (1 if s.nq is not None else 0)
        s._assemble()

    def _put(s, name, M):
        o, idx = s.off[name]; M = M.tocsc()[:, idx].tocoo()
        return sp.csr_matrix((M.data, (M.row, M.col + o)), shape=(M.shape[0], s.N))

    def smooth(s, x, y, ridge=False):
        n = s.n; Z = sp.csr_matrix((len(x), s.N))
        if s.form == 'Pen':
            t00, t10, t01 = tens(n, x, y, 0, 0), tens(n, x, y, 1, 0), tens(n, x, y, 0, 1)
            B = [s._put('U1', t00), s._put('U2', t00), s._put('U1', t10), s._put('U1', t01), s._put('U2', t10), s._put('U2', t01)]
        else:
            ty, tx = s._put('psi', tens(n, x, y, 0, 1)), s._put('psi', tens(n, x, y, 1, 0))
            txy, tyy, txx = s._put('psi', tens(n, x, y, 1, 1)), s._put('psi', tens(n, x, y, 0, 2)), s._put('psi', tens(n, x, y, 2, 0))
            B = [ty, -tx, txy, tyy, -txx, -txy]
            for k in range(len(s.sh) if ridge else 0):                 # the ridge's smooth half: stream function -s_h chi, everywhere
                D_ = {(i, j): tens(n, x, y, i, j) for (i, j) in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))}
                S_ = {key: sp.diags(M @ s.sh[k]) for key, M in D_.items()}; f = D_
                Px = -(S_[1, 0] @ f[0, 0] + S_[0, 0] @ f[1, 0]); Py = -(S_[0, 1] @ f[0, 0] + S_[0, 0] @ f[0, 1])
                Pxx = -(S_[2, 0] @ f[0, 0] + 2 * S_[1, 0] @ f[1, 0] + S_[0, 0] @ f[2, 0])
                Pyy = -(S_[0, 2] @ f[0, 0] + 2 * S_[0, 1] @ f[0, 1] + S_[0, 0] @ f[0, 2])
                Pxy = -(S_[1, 1] @ f[0, 0] + S_[1, 0] @ f[0, 1] + S_[0, 1] @ f[1, 0] + S_[0, 0] @ f[1, 1])
                C = [s._put('chi%d' % k, M) for M in (Py, -Px, Pxy, Pyy, -Pxx, -Pxy)]; B = [B[i] + C[i] for i in range(6)]
            if s.nq is not None:
                g = qfield(x, y, s.q['pts'], s.q['aa'], s.q.get('dl', 0.12)); r = np.arange(len(x)); c = np.full(len(x), s.nq)
                B = [B[i] + sp.csr_matrix((g[i], (r, c)), shape=(len(x), s.N)) for i in range(6)]
        return B

    def extra(s, k, x, y):
        n, r = s.n, s.regs[k]; Z = sp.csr_matrix((len(x), s.N)); B = [Z] * 6
        if s.form == 'N': return B
        W, Wx, Wy, Wxx, Wxy, Wyy = [sp.diags(a) if np.ndim(a) else a for a in weight(r, x, y)]
        d = lambda i, j: tens(n, x, y, i, j)
        if s.form[0] == 'T':
            nm = 'phi%d' % k; fx, fy, fxx, fxy, fyy = d(1, 0), d(0, 1), d(2, 0), d(1, 1), d(0, 2)
            B = [s._put(nm, M) for M in (W @ fx, W @ fy, Wx @ fx + W @ fxx, Wy @ fx + W @ fxy, Wx @ fy + W @ fxy, Wy @ fy + W @ fyy)]
            if s.form in ('TRa', 'TRb', 'TRm', 'TRw'):
                f = d(0, 0); nm = 'chi%d' % k; W2 = W @ W
                Px = 2 * (W @ Wx) @ f + W2 @ fx; Py = 2 * (W @ Wy) @ f + W2 @ fy
                Pxx = 2 * (Wx @ Wx + W * Wxx) @ f + 4 * (W @ Wx) @ fx + W2 @ fxx
                Pxy = 2 * (Wx @ Wy + W * Wxy) @ f + 2 * (W @ Wx) @ fy + 2 * (W @ Wy) @ fx + W2 @ fxy
                Pyy = 2 * (Wy @ Wy + W * Wyy) @ f + 4 * (W @ Wy) @ fy + W2 @ fyy
                C = [s._put(nm, M) for M in (Py, -Px, Pxy, Pyy, -Pxx, -Pxy)]; B = [B[i] + C[i] for i in range(6)]
        else:
            f, fx, fy = d(0, 0), d(1, 0), d(0, 1); a, b = 'v1_%d' % k, 'v2_%d' % k
            B = [s._put(a, W @ f), s._put(b, W @ f), s._put(a, Wx @ f + W @ fx), s._put(a, Wy @ f + W @ fy),
                 s._put(b, Wx @ f + W @ fx), s._put(b, Wy @ f + W @ fy)]
        if s.nq is not None and s.q.get('unif'):
            sg = 1.0 if k == 0 else -1.0; g = sg * unifdiff(x, y, s.q['pts'][k], r['a'], s.q['aa'][k])
            rr = np.arange(len(x)); c = np.full(len(x), s.nq)
            B = [B[i] + sp.csr_matrix((g[i], (rr, c)), shape=(len(x), s.N)) for i in range(6)]
        return B

    @staticmethod
    def _E(B, w, rho, mu, kap):
        sw = lambda c: sp.diags(np.sqrt(w * c))
        M = sp.vstack([sw(rho) @ B[0], sw(rho) @ B[1]]); M = (M.T @ M)
        V = sp.vstack([sw(2 * mu) @ B[2], sw(2 * mu) @ B[5], sw(mu) @ (B[3] + B[4])]); V = V.T @ V
        K = sw(kap) @ (B[2] + B[5]); K = K.T @ K
        return M, V, K

    def _assemble(s):
        x, y, w = s.bx; Bs = s.smooth(x, y); s.M, s.V, s.K = s._E(Bs, w, s.rho, s.mu, s.kapf)
        s.Bfull = []; s.outer = []; s.lp0 = np.zeros(s.N); s.lgrav = np.zeros(s.N); s.th = []
        for k, r in enumerate(s.regs):
            x, y, w = s.pp[k]; Bk = s.smooth(x, y); Bx = s.extra(k, x, y)
            if s.sh:                                                   # ridge: its smooth half inside, and a ring rule outside
                Br = s.smooth(x, y, ridge=True); Bx = [Bx[i] + Br[i] - Bk[i] for i in range(6)]
                smax = 1 + (8.5 if s.form == 'TRw' else 6.0) / (s.n * min(r['a'], r['b'])); xo, yo, wo = polar(r, s.n, srange=(1.0, smax), **s.pq)
                Bo0 = s.smooth(xo, yo); Bo1 = s.smooth(xo, yo, ridge=True)
                Ma, Va, Ka = s._E(Bo1, wo, s.rho, s.mu, s.kapf); Mb, Vb, Kb = s._E(Bo0, wo, s.rho, s.mu, s.kapf)
                s.M = s.M + Ma - Mb; s.V = s.V + Va - Vb; s.K = s.K + Ka - Kb; s.outer.append((xo, yo, wo, [Bo1[i] - Bo0[i] for i in range(6)]))
            Bf = [Bk[i] + Bx[i] for i in range(6)]
            M1, V1, K1 = s._E(Bf, w, r['rho'], r['mu'], r['kap']); M0, V0, K0 = s._E(Bk, w, s.rho, s.mu, s.kapf)
            s.M = s.M + M1 - M0; s.V = s.V + V1 - V0; s.K = s.K + K1 - K0
            th = (Bf[2] + Bf[5]).T @ w; s.th.append(th); s.lp0 += r['p0'] * th
            s.lgrav += r['grav'][0] * (Bf[0].T @ w) + r['grav'][1] * (Bf[1].T @ w)
            s.Bfull.append((Bk, Bx))
        s.Bbox = Bs

    def load(s, f):
        """body force f(x, y) -> (f1, f2) over the whole box."""
        x, y, w = s.bx; f1, f2 = f(x, y); l = s.Bbox[0].T @ (w * f1) + s.Bbox[1].T @ (w * f2)
        for k in range(len(s.regs)):
            x, y, w = s.pp[k]; f1, f2 = f(x, y); Bx = s.Bfull[k][1]; l = l + Bx[0].T @ (w * f1) + Bx[1].T @ (w * f2)
        for (x, y, w, Bx) in s.outer:
            f1, f2 = f(x, y); l = l + Bx[0].T @ (w * f1) + Bx[1].T @ (w * f2)
        return np.asarray(l).ravel()

    def keepmask(s, A):
        d = A.diagonal(); keep = d > 1e-300
        if s.form[0] == 'T':                                          # one known constant a region: fix one number
            for k in range(len(s.regs)):
                o, idx = s.off['phi%d' % k]; j = o + int(np.argmax(d[o:o + len(idx)])); keep[j] = False
        return keep

    def solve(s, l, dt=1.0, A=None, eig=False):
        A = (s.M / dt + s.V + dt * s.K).tocsr() if A is None else A; keep = s.keepmask(A); ix = np.flatnonzero(keep)
        Ar = A[ix][:, ix].tocsc(); d = 1 / np.sqrt(Ar.diagonal()); As = (sp.diags(d) @ Ar @ sp.diags(d)).tocsc()
        ur = d * spl.splu(As).solve(d * l[ix]); u = np.zeros(s.N); u[ix] = ur
        res = np.linalg.norm(Ar @ ur - l[ix]) / max(np.linalg.norm(l[ix]), 1e-300)
        s.eig = None
        if eig and As.shape[0] <= 3000: ev = np.linalg.eigvalsh(As.toarray()); s.eig = (float(ev[0]), float(ev[-1]))
        return u, res

    def sample(s, u, pts):
        x, y = np.array(pts).T; B = s.smooth(x, y); return np.array([B[0] @ u, B[1] @ u])
