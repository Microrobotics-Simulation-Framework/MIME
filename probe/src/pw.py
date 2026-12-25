"""2-D steady Stokes in a channel 0 < y < H(x) on an unfitted lattice: film lift arms (mixed and stream function).
Variant with rows of any degree a piece, bubble functions a piece, quadratic splines, divergence norm."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, json, sys
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq


class J:
    """second-order jet in (x, y)"""
    def __init__(s, v, x=0., y=0., xx=0., xy=0., yy=0.):
        s.v, s.x, s.y, s.xx, s.xy, s.yy = v, x, y, xx, xy, yy
    def __add__(a, b):
        if not isinstance(b, J): return J(a.v + b, a.x, a.y, a.xx, a.xy, a.yy)
        return J(a.v + b.v, a.x + b.x, a.y + b.y, a.xx + b.xx, a.xy + b.xy, a.yy + b.yy)
    __radd__ = __add__
    def __neg__(a): return J(-a.v, -a.x, -a.y, -a.xx, -a.xy, -a.yy)
    def __sub__(a, b): return a + (-b)
    def __rsub__(a, b): return (-a) + b
    def __mul__(a, b):
        if not isinstance(b, J): return J(a.v * b, a.x * b, a.y * b, a.xx * b, a.xy * b, a.yy * b)
        return J(a.v * b.v, a.x * b.v + a.v * b.x, a.y * b.v + a.v * b.y,
                 a.xx * b.v + 2 * a.x * b.x + a.v * b.xx,
                 a.xy * b.v + a.x * b.y + a.y * b.x + a.v * b.xy,
                 a.yy * b.v + 2 * a.y * b.y + a.v * b.yy)
    __rmul__ = __mul__
    def fn(a, f, f1, f2):
        return J(f, f1 * a.x, f1 * a.y, f2 * a.x ** 2 + f1 * a.xx, f2 * a.x * a.y + f1 * a.xy, f2 * a.y ** 2 + f1 * a.yy)
    def inv(a):
        r = 1. / a.v
        return a.fn(r, -r * r, 2 * r ** 3)
    def __truediv__(a, b):
        return a * b.inv() if isinstance(b, J) else a * (1. / b)


class Geo:
    def __init__(s, g, R=6., Lx=4., eps=0., lam=0., ph=0.3):
        s.g, s.R, s.Lx, s.eps, s.lam, s.ph = g, R, Lx, eps, lam, ph
        s.k = 2 * np.pi / lam if lam > 0 else 0.
    def H(s, x, d=0):
        a = s.eps * s.g
        if d == 0: return s.g + x * x / (2 * s.R) + (a * np.sin(s.k * x + s.ph) if a else 0.)
        if d == 1: return x / s.R + (a * s.k * np.cos(s.k * x + s.ph) if a else 0.)
        return 1. / s.R + 0 * x - (a * s.k ** 2 * np.sin(s.k * x + s.ph) if a else 0.)


def panels(geo, h, ox, oy, ratio=1.25):
    Lx = geo.Lx
    xs = np.linspace(-Lx, Lx, int(max(4001, (60 * 2 * Lx / geo.lam + 1) if geo.lam else 0)))
    Hs = geo.H(xs)
    br = [-Lx, Lx] + list(ox + h * np.arange(np.ceil((-Lx - ox) / h), np.floor((Lx - ox) / h) + 1))
    for j in range(int(np.floor((Hs.min() - oy) / h)), int(np.ceil((Hs.max() - oy) / h)) + 1):
        yj = oy + j * h
        f = Hs - yj
        for m in np.nonzero(f[:-1] * f[1:] < 0)[0]:
            br.append(brentq(lambda x: geo.H(x) - yj, xs[m], xs[m + 1], xtol=1e-15))
    br = np.unique(np.clip(np.array(br), -Lx, Lx))
    br = br[np.concatenate([[True], np.diff(br) > 1e-13])]
    out = []
    lmax = geo.lam / 6 if geo.lam else 1e9
    stack = [(a, b) for a, b in zip(br[:-1], br[1:])][::-1]
    t = np.linspace(0, 1, 9)
    while stack:
        a, b = stack.pop()
        Hh = geo.H(a + (b - a) * t)
        if (b - a) > lmax or Hh.max() > ratio * Hh.min():
            m = 0.5 * (a + b); stack.append((m, b)); stack.append((a, m))
        else:
            out.append((a, b))
    return np.array(out)


def cumw(n):
    t, w = leggauss(n)
    C = np.zeros((n, n))
    for m in range(n):
        e = np.zeros(n); e[m] = 1
        p = np.polynomial.polynomial.polyfit(t, e, n - 1)
        P = np.polynomial.polynomial.polyint(p)
        C[:, m] = np.polynomial.polynomial.polyval(t, P) - np.polynomial.polynomial.polyval(-1., P)
    return t, w, C


def legs(s, n):
    """Legendre values and derivatives up to degree n: arrays (..., n+1)"""
    V = [np.ones_like(s), s]; D = [np.zeros_like(s), np.ones_like(s)]
    for a in range(1, n):
        V.append(((2 * a + 1) * s * V[a] - a * V[a - 1]) / (a + 1))
        D.append(((2 * a + 1) * (V[a] + s * D[a]) - a * D[a - 1]) / (a + 1))
    return V[:n + 1], D[:n + 1]


def step(eta, kind):
    """S(eta) as a jet function: cubic (true film profile) or quintic (planted wrong)"""
    e = eta.v
    if kind == 'cub': return eta.fn(3 * e ** 2 - 2 * e ** 3, 6 * e - 6 * e ** 2, 6 - 12 * e)
    return eta.fn(10 * e ** 3 - 15 * e ** 4 + 6 * e ** 5, 30 * e ** 2 - 60 * e ** 3 + 30 * e ** 4, 60 * e - 180 * e ** 2 + 120 * e ** 3)


def run(g, h, arm, U=(0., -1.), ox=0.137, oy=-0.411, eps=0., lam=0., ngx=8, ngy=8, rowgap=None, rowshift=0., eig=False,
        reg=1e-12, R=6., ratio=1.25):
    """arm: P, L, LS, B, LA and X-variants (XL, XS, XB, XA: quintic profile). Returns dict."""
    Ux, Uy = U
    geo = Geo(g, R=R, eps=eps, lam=lam)
    arm0 = arm
    parts = arm.split(':'); arm = parts[0]
    inf = len(parts) > 1 and parts[1] == 'inf'             # volume at every point: least energy over the fields with zero L2 divergence
    if inf: parts[1] = '0'
    kdeg = int(parts[1]) if len(parts) > 1 else 1          # rows: total degree a piece
    mdeg = int(parts[2]) if len(parts) > 2 else -1         # bubbles a piece: total degree (-1: none)
    prof = 'qui' if arm[0] == 'X' else 'cub'
    normal = arm == 'LN'
    nsp = 3 if arm.endswith('2') else 4                    # B2, XB2: quadratic C1 splines
    kind = {'P': 'P', 'L': 'L', 'LS': 'LS', 'LN': 'LS', 'B': 'B', 'LA': 'LA', 'XL': 'L', 'XS': 'LS', 'XB': 'B', 'XA': 'LA',
            'B2': 'B', 'XB2': 'B'}[arm]
    pairs = [(a_, b_) for a_ in range(kdeg + 1) for b_ in range(kdeg + 1 - a_)]
    bpairs = [(a_, b_) for a_ in range(mdeg + 1) for b_ in range(mdeg + 1 - a_) if a_ + b_ > 0]   # the constant is the lattice's own centre function
    nr = len(pairs); nbub = len(bpairs); nloc = 9 + nbub
    pan = panels(geo, h, ox, oy, ratio)
    tx, wx, Cx = cumw(ngx)
    ty, wy = leggauss(ngy)
    a, b = pan[:, 0], pan[:, 1]
    X = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * tx[None, :]          # (np, ngx)
    WX = 0.5 * (b - a)[:, None] * wx[None, :]
    HX = geo.H(X)
    # film pressures along x (shape only), from the gap the rows are told (rowgap, rowshift: a planted wrong measure)
    geo_r = Geo(rowgap if rowgap else g, R=R, eps=eps, lam=lam)
    Hr = geo_r.H(X - rowshift)
    q0 = Ux * Hr - Uy * (X - rowshift)
    dpL = -12 * q0 / Hr ** 3 + 6 * Ux / Hr ** 2
    dpS = -12 / Hr ** 3
    def cum(d):
        tot = np.concatenate([[0.], np.cumsum((d * WX).sum(1))])[:-1]
        return tot[:, None] + 0.5 * (b - a)[:, None] * (d @ Cx.T)
    pL, pS = cum(dpL), cum(dpS)
    nL = np.abs(pL).max() if np.abs(pL).max() > 0 else 1.; nS = np.abs(pS).max()
    # second derivatives along x, for rows taken on sections normal to the mid-line (arm LN)
    Hr1 = geo_r.H(X - rowshift, 1)
    q1 = Ux * Hr1 - Uy
    ddpL = -12 * q1 / Hr ** 3 + 36 * q0 * Hr1 / Hr ** 4 - 12 * Ux * Hr1 / Hr ** 3
    ddpS = 36 * Hr1 / Hr ** 4
    # 1-D Reynolds energy, least over the flux number
    q = Ux * HX - Uy * X
    A2 = (12 / HX ** 3 * WX).sum(); A1 = ((24 * q - 12 * Ux * HX) / HX ** 3 * WX).sum()
    A0 = ((12 * q * q - 12 * q * Ux * HX + 4 * Ux ** 2 * HX ** 2) / HX ** 3 * WX).sum()
    Drey = A0 - A1 * A1 / (4 * A2)
    # chunks: (panel, lattice row j)
    ci = np.floor((0.5 * (a + b) - ox) / h).astype(int)
    Hmid = geo.H(0.5 * (a + b)); Hmax = HX.max()
    jlo = int(np.floor((0 - oy) / h)); jhi = int(np.floor((Hmax - oy) / h))
    ch_p, ch_j = [], []
    for j in range(jlo, jhi + 1):
        wet = np.nonzero(oy + j * h < Hmid)[0]
        ch_p.append(wet); ch_j.append(np.full(len(wet), j))
    ch_p = np.concatenate(ch_p); ch_j = np.concatenate(ch_j); ch_i = ci[ch_p]
    # pieces: runs of consecutive panels wet in row j within one cell
    o = np.lexsort((ch_p, ch_i, ch_j)); ch_p, ch_j, ch_i = ch_p[o], ch_j[o], ch_i[o]
    new = np.ones(len(ch_p), bool)
    new[1:] = ~((ch_j[1:] == ch_j[:-1]) & (ch_i[1:] == ch_i[:-1]) & (ch_p[1:] == ch_p[:-1] + 1))
    piece = np.cumsum(new) - 1
    npiece = piece[-1] + 1
    C = len(ch_p)
    # own box of each piece
    bx0 = np.full(npiece, 1e9); bx1 = np.full(npiece, -1e9); by0 = np.full(npiece, 1e9); by1 = np.full(npiece, -1e9)
    np.minimum.at(bx0, piece, a[ch_p]); np.maximum.at(bx1, piece, b[ch_p])
    np.minimum.at(by0, piece, np.maximum(0., oy + ch_j * h)); np.maximum.at(by1, piece, np.minimum(HX[ch_p].max(1), oy + (ch_j + 1) * h))
    res = dict(arm=arm0, g=g, h=h, U=list(U), eps=eps, lam=lam, Drey=Drey, npan=len(pan), npiece=int(npiece), ox=ox, oy=oy)
    # accumulators
    if kind in ('P', 'L', 'LS'):
        nb = 9
        gid = lambda ia, jb: (ia, jb)
    else:
        nb = nsp * nsp
    keys = {}
    def gidx(i, j):
        k = (i, j)
        if k not in keys: keys[k] = len(keys)
        return keys[k]
    Ar, Ac, Av = [], [], []
    Br, Bc, Bv = [], [], []
    nglob = 2 if kind == 'LS' else 0
    nrow = nr * npiece + nglob
    Gr, Gc, Gv = [], [], []
    gLr, gLv = [], []
    dLL = 0.
    F = {}            # rhs per (dof) accumulate via arrays later
    fr, fv = [], []
    fSr, fSv = [], []
    rr, rv = [], []   # row rhs
    eLL = eLS = eSS = 0.
    bs = 4000
    for s0 in range(0, C, bs):
        sl = slice(s0, min(C, s0 + bs)); n = sl.stop - sl.start
        p = ch_p[sl]; jj = ch_j[sl]; ii = ch_i[sl]
        x = np.repeat(X[p][:, :, None], ngy, 2)                       # (n, ngx, ngy)
        Hh = geo.H(x); H1 = geo.H(x, 1); H2 = geo.H(x, 2)
        lo = np.maximum(0., oy + jj * h)[:, None, None]
        hi = np.minimum(Hh, (oy + (jj + 1) * h)[:, None, None])
        y = lo + (hi - lo) * 0.5 * (ty[None, None, :] + 1)
        wq = WX[p][:, :, None] * (hi - lo) * 0.5 * wy[None, None, :]
        x = x.reshape(n, -1); y = y.reshape(n, -1); wq = wq.reshape(n, -1)
        Hh = Hh.reshape(n, -1); H1 = H1.reshape(n, -1); H2 = H2.reshape(n, -1)
        z = 0 * x
        Hj = J(Hh, H1, z, H2, z, z); yj = J(y, z, 1 + z, z, z, z); xj = J(x, 1 + z, z, z, z, z)
        eta = yj / Hj
        W = yj * (1 - eta)
        # lift and flux function as stream functions
        if kind == 'P':
            uL = [J(eta.v * Ux, eta.x * Ux, eta.y * Ux), J(eta.v * Uy, eta.x * Uy, eta.y * Uy)]
            gL = np.stack([uL[0].x, uL[0].y, uL[1].x, uL[1].y], -1)        # du/dx, du/dy, dv/dx, dv/dy
            gS = None
        else:
            S = step(eta, prof)
            psL = S * (Ux * Hj - Uy * xj) + Ux * Hj * (eta * eta * eta - eta * eta)
            gL = np.stack([psL.xy, psL.yy, -psL.xx, -psL.xy], -1)
            gS = np.stack([S.xy, S.yy, -S.xx, -S.xy], -1)
            eLS += (wq * (gL * gS).sum(-1)).sum(); eSS += (wq * (gS * gS).sum(-1)).sum()
        eLL += (wq * (gL * gL).sum(-1)).sum()
        if kind == 'LA': continue
        xi = (x - (ox + ii * h)[:, None]) / h; ze = (y - (oy + jj * h)[:, None]) / h
        if kind in ('P', 'L', 'LS'):
            def q2(t): return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], -1) / h
            Nx, dNx = q2(xi); Ny, dNy = q2(ze)
            N = (Nx[:, :, :, None] * Ny[:, :, None, :]).reshape(n, -1, 9)
            Ndx = (dNx[:, :, :, None] * Ny[:, :, None, :]).reshape(n, -1, 9)
            Ndy = (Nx[:, :, :, None] * dNy[:, :, None, :]).reshape(n, -1, 9)
            pc = piece[sl]
            sx = 2 / (bx1[pc] - bx0[pc])[:, None]; sy = 2 / (by1[pc] - by0[pc])[:, None]
            sb = (x - 0.5 * (bx0[pc] + bx1[pc])[:, None]) * sx; tb = (y - 0.5 * (by0[pc] + by1[pc])[:, None]) * sy
            LV, LD = legs(sb, max(kdeg, mdeg, 1)); MV, MD = legs(tb, max(kdeg, mdeg, 1))
            if nbub:
                be = 16 * xi * (1 - xi) * ze * (1 - ze); bex = 16 * (1 - 2 * xi) * ze * (1 - ze) / h; bey = 16 * xi * (1 - xi) * (1 - 2 * ze) / h
                Mb = np.stack([LV[a_] * MV[b_] for a_, b_ in bpairs], -1)
                Mbx = np.stack([LD[a_] * sx * MV[b_] for a_, b_ in bpairs], -1); Mby = np.stack([LV[a_] * MD[b_] * sy for a_, b_ in bpairs], -1)
                N = np.concatenate([N, be[:, :, None] * Mb], -1)
                Ndx = np.concatenate([Ndx, bex[:, :, None] * Mb + be[:, :, None] * Mbx], -1)
                Ndy = np.concatenate([Ndy, bey[:, :, None] * Mb + be[:, :, None] * Mby], -1)
            px = W.v[:, :, None] * Ndx + W.x[:, :, None] * N               # d/dx (w N)
            py = W.v[:, :, None] * Ndy + W.y[:, :, None] * N
            K = np.einsum('nq,nqa,nqb->nab', wq, px, px) + np.einsum('nq,nqa,nqb->nab', wq, py, py)
            g_idx = np.array([[gidx(2 * i_ + aa, 2 * j_ + bb) for aa in range(3) for bb in range(3)] + [gidx('b%d' % p_, mm) for mm in range(nbub)]
                              for i_, j_, p_ in zip(ii, jj, pc)])
            pds = (px, py)
            for d in range(2):
                for e_ in range(2):
                    Gr.append(np.repeat(2 * g_idx + d, nloc, 1).ravel()); Gc.append(np.tile(2 * g_idx + e_, (1, nloc)).ravel())
                    Gv.append(np.einsum('nq,nqa,nqb->nab', wq, pds[d], pds[e_]).ravel())
            for d in range(2):
                Ar.append(np.repeat(2 * g_idx + d, nloc, 1).ravel()); Ac.append(np.tile(2 * g_idx + d, (1, nloc)).ravel()); Av.append(K.ravel())
                fl = np.einsum('nq,nqa->na', wq * gL[:, :, 2 * d], px) + np.einsum('nq,nqa->na', wq * gL[:, :, 2 * d + 1], py)
                fr.append((2 * g_idx + d).ravel()); fv.append(fl.ravel())
                if gS is not None:
                    fs = np.einsum('nq,nqa->na', wq * gS[:, :, 2 * d], px) + np.einsum('nq,nqa->na', wq * gS[:, :, 2 * d + 1], py)
                    fSr.append((2 * g_idx + d).ravel()); fSv.append(fs.ravel())
            # rows
            xc = (ox + (ii + 0.5) * h)[:, None]; yc = (oy + (jj + 0.5) * h)[:, None]
            qs = [LV[a_] * MV[b_] for a_, b_ in pairs]
            ridx = [nr * piece[sl] + m for m in range(nr)]
            if nglob:
                rp = lambda f: np.repeat(f[p][:, :, None], ngy, 2).reshape(n, -1)
                dl = (y - 0.5 * rp(Hr)) * 0.5 * rp(Hr1) if normal else 0.
                P_ = (rp(pL) + rp(dpL) * dl + 0.5 * rp(ddpL) * dl ** 2) / nL; S_ = (rp(pS) + rp(dpS) * dl + 0.5 * rp(ddpS) * dl ** 2) / nS
                qs += [P_, S_]; ridx += [np.full(n, nr * npiece), np.full(n, nr * npiece + 1)]
            divL = gL[:, :, 0] + gL[:, :, 3]
            dLL += (wq * divL * divL).sum()
            for d in range(2):
                gLr.append((2 * g_idx + d).ravel()); gLv.append(np.einsum('nq,nqa->na', wq * divL, pds[d]).ravel())
            for qv, ri in zip(qs, ridx):
                for d, pd in enumerate((px, py)):
                    bl = np.einsum('nq,nqa->na', wq * qv, pd)
                    Br.append(np.repeat(ri, nloc)); Bc.append((2 * g_idx + d).ravel()); Bv.append(bl.ravel())
                rr.append(ri); rv.append(-(wq * qv * divL).sum(1))
        else:
            def b3(t):
                if nsp == 3:
                    return (np.stack([(1 - t) ** 2, -2 * t * t + 2 * t + 1, t * t], -1) / 2, np.stack([-2 * (1 - t), -4 * t + 2, 2 * t], -1) / 2 / h,
                            np.stack([2 + 0 * t, -4 + 0 * t, 2 + 0 * t], -1) / 2 / h ** 2)
                v = np.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3], -1) / 6
                d1 = np.stack([-3 * (1 - t) ** 2, 9 * t ** 2 - 12 * t, -9 * t ** 2 + 6 * t + 3, 3 * t ** 2], -1) / 6 / h
                d2 = np.stack([6 * (1 - t), 18 * t - 12, -18 * t + 6, 6 * t], -1) / 6 / h ** 2
                return v, d1, d2
            bx, bx1, bx2 = b3(xi); by, by1, by2 = b3(ze)
            T = lambda u, v: (u[:, :, :, None] * v[:, :, None, :]).reshape(n, -1, nb)
            Bj = J(T(bx, by), T(bx1, by), T(bx, by1), T(bx2, by), T(bx1, by1), T(bx, by2))
            P2 = W * W
            e = lambda f: f[:, :, None]
            Pj = J(e(P2.v), e(P2.x), e(P2.y), e(P2.xx), e(P2.xy), e(P2.yy))
            ph = Pj * Bj
            K = (np.einsum('nq,nqa,nqb->nab', wq, ph.xx, ph.xx) + 2 * np.einsum('nq,nqa,nqb->nab', wq, ph.xy, ph.xy)
                 + np.einsum('nq,nqa,nqb->nab', wq, ph.yy, ph.yy))
            g_idx = np.array([[gidx(i_ + aa, j_ + bb) for aa in range(nsp) for bb in range(nsp)] for i_, j_ in zip(ii, jj)])
            Ar.append(np.repeat(g_idx, nb, 1).ravel()); Ac.append(np.tile(g_idx, (1, nb)).ravel()); Av.append(K.ravel())
            for ps_, r_, v_ in ((psL, fr, fv), (S, fSr, fSv)):
                fl = (np.einsum('nq,nqa->na', wq * ps_.xx, ph.xx) + 2 * np.einsum('nq,nqa->na', wq * ps_.xy, ph.xy)
                      + np.einsum('nq,nqa->na', wq * ps_.yy, ph.yy))
                r_.append(g_idx.ravel()); v_.append(fl.ravel())
    res.update(eLL=eLL)
    if kind == 'LA':
        c = -eLS / eSS
        res.update(D=eLL + c * eLS, c=c, ndof=1, nrow=0); return res
    mixed = kind in ('P', 'L', 'LS')
    nl = (2 if mixed else 1) * len(keys)
    hasc = kind != 'P'
    nd = nl + (1 if hasc else 0)
    A = sp.coo_matrix((np.concatenate(Av), (np.concatenate(Ar), np.concatenate(Ac))), shape=(nd, nd)).tolil()
    f = np.bincount(np.concatenate(fr), np.concatenate(fv), nd)
    if hasc:
        fS = np.bincount(np.concatenate(fSr), np.concatenate(fSv), nd)
        A[nl, :nl] = fS[:nl]; A[:nl, nl] = fS[:nl][:, None]; A[nl, nl] = eSS; f[nl] = eLS
    A = A.tocsr()
    dg = A.diagonal()
    keep = dg > 0
    Dm = sp.diags(np.where(keep, 1 / np.sqrt(np.where(keep, dg, 1)), 0))
    As = (Dm @ A @ Dm).tocsr(); fs_ = Dm @ f
    idx = np.nonzero(keep)[0]
    As = As[idx][:, idx]; fs_ = fs_[idx]
    res.update(ndof=int(len(idx)), ndrop=int((~keep).sum()))
    if not mixed:
        zs = spl.spsolve(As.tocsc(), -fs_)
        res.update(D=eLL + fs_ @ zs, nrow=0, resid=float(np.abs(As @ zs + fs_).max()))
        if hasc: res['c'] = float((Dm.diagonal()[idx] * zs)[-1])
        if eig:
            ev = np.linalg.eigvalsh(As.toarray()); res.update(emin=float(ev[0]), emax=float(ev[-1]), nsmall=int((ev < 1e-8).sum()))
        return res
    if inf:
        Gm = sp.coo_matrix((np.concatenate(Gv), (np.concatenate(Gr), np.concatenate(Gc))), shape=(nd, nd)).tocsr()
        gLf = np.bincount(np.concatenate(gLr), np.concatenate(gLv), nd)
        Gs = (Dm @ Gm @ Dm).tocsr()[idx][:, idx].toarray(); gs_ = (Dm @ gLf)[idx]; Ad = As.toarray()
        lam, V = np.linalg.eigh(0.5 * (Gs + Gs.T))
        out = {}
        for tol in (1e-12, 1e-9, 1e-6):
            nz = lam > tol * lam[-1]
            Z = V[:, ~nz]
            z0 = -V[:, nz] @ ((V[:, nz].T @ gs_) / lam[nz])            # least divergence
            d2 = float(max(z0 @ (Gs @ z0) + 2 * gs_ @ z0 + dLL, 0.))
            if Z.shape[1]:
                zk = np.linalg.solve(Z.T @ Ad @ Z, -Z.T @ (fs_ + Ad @ z0)); zz = z0 + Z @ zk
            else:
                zz = z0
            out[tol] = (int(Z.shape[1]), d2, float(eLL + 2 * fs_ @ zz + zz @ (Ad @ zz)))
        res.update(nnull=out[1e-9][0], div2=out[1e-9][1], D=out[1e-9][2], nrow=0, dLL=float(dLL),
                   nnull12=out[1e-12][0], D12=out[1e-12][2], div2_12=out[1e-12][1], nnull6=out[1e-6][0], D6=out[1e-6][2], div2_6=out[1e-6][1],
                   lamlow=[float(v) for v in lam[:12] / lam[-1]])
        return res
    Bm = sp.coo_matrix((np.concatenate(Bv), (np.concatenate(Br), np.concatenate(Bc))), shape=(nrow, nd)).tocsr()
    rhs = np.bincount(np.concatenate(rr), np.concatenate(rv), nrow)
    Bs = (Bm @ Dm).tocsr()[:, idx]
    rn = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel())
    kr = rn > 0
    Rm = sp.diags(1 / rn[kr]); Bs = Rm @ Bs[np.nonzero(kr)[0]]; rhs = Rm @ rhs[kr]
    m = Bs.shape[0]
    rg = np.full(m, reg)
    if nglob: rg[-nglob:] = 0.          # film rows carry the large multipliers: never regularised
    KK = sp.bmat([[As, Bs.T], [Bs, -sp.diags(rg)]]).tocsc()
    sol = spl.spsolve(KK, np.concatenate([-fs_, rhs]))
    zs = sol[:len(idx)]
    res.update(D=float(eLL + 2 * fs_ @ zs + zs @ (As @ zs)), nrow=int(m), rowres=float(np.abs(Bs @ zs - rhs).max()))
    Gm = sp.coo_matrix((np.concatenate(Gv), (np.concatenate(Gr), np.concatenate(Gc))), shape=(nd, nd)).tocsr()
    gLf = np.bincount(np.concatenate(gLr), np.concatenate(gLv), nd)
    def divn(zsc):
        zf = np.zeros(nd); zf[idx] = Dm.diagonal()[idx] * zsc
        return float(max(zf @ (Gm @ zf) + 2 * gLf @ zf + dLL, 0.))
    res['div2'] = divn(zs)
    if hasc: res['c'] = float((Dm.diagonal()[idx] * zs)[-1])
    if eig:
        Bd = Bs.toarray(); u, s, vt = np.linalg.svd(Bd, full_matrices=True)
        rk = int((s > 1e-9 * s[0]).sum()); Z = vt[rk:].T
        z0 = np.linalg.lstsq(Bd, rhs, rcond=1e-9)[0]
        res.update(rank=rk, nker=int(Z.shape[1]))
        if Z.shape[1]:
            ev = np.linalg.eigvalsh(Z.T @ (As @ Z)); res.update(emin=float(ev[0]), emax=float(ev[-1]), nsmall=int((ev < 1e-8).sum()))
            zk = np.linalg.solve(Z.T @ (As @ Z), -Z.T @ (fs_ + As @ z0)); zz = z0 + Z @ zk
        else:
            zz = z0
        res['Dkern'] = float(eLL + 2 * fs_ @ zz + zz @ (As @ zz))
        res.update(Dsad=res['D'], D=res['Dkern'], div2=divn(zz), smin=float(s[rk - 1] / s[0]), sall=float(s[-1] / s[0]),
                   rowmis=float(np.abs(Bd @ zz - rhs).max()))
    return res


if __name__ == '__main__':
    # fa.py OUT key=value ... ; lists by commas; every combination is run
    out = sys.argv[1]; kw = dict(a.split('=') for a in sys.argv[2:])
    L = lambda k, d: kw.get(k, d).split(',')
    with open(out, 'a') as fo:
        for mot in L('mot', 'sq'):
            U = (0., -1.) if mot == 'sq' else (1., 0.)
            for g in L('g', '0.1'):
                for h in L('h', '1'):
                    for arm in L('arm', 'P'):
                        for sh in L('shift', '0'):
                            ex = {}
                            for k in ('eps', 'lam', 'rowgapf', 'rowshift', 'reg', 'R', 'ratio'):
                                if k in kw: ex[k] = float(kw[k])
                            if 'rowgapf' in ex: ex['rowgap'] = float(g) * ex.pop('rowgapf')
                            if 'ng' in kw: ex['ngx'] = ex['ngy'] = int(kw['ng'])
                            s = float(sh)
                            ox = float(kw['ox']) if 'ox' in kw else 0.137 + 0.31 * s
                            oy = float(kw['oy']) if 'oy' in kw else -0.411 + 0.27 * s
                            if 'doy' in kw: oy = float(g) - 1 + float(kw['doy']) * s      # lattice line at the throat's height plus doy * shift
                            r = run(float(g), 1 / float(h), arm, U=U, ox=ox, oy=oy, eig=kw.get('eig') == '1', **ex)
                            r['mot'] = mot; r['shift'] = s; r.update({k: v for k, v in ex.items()})
                            fo.write(json.dumps(r) + '\n'); fo.flush()
                            print(arm, mot, 'g', g, 'h 1/' + h, 'D %.8g' % r['D'], 'D/Drey-1 %.3e' % (r['D'] / r['Drey'] - 1), 'ndof', r['ndof'], 'nrow', r.get('nrow'), flush=True)
