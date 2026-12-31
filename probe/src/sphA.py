"""Sphere beside a flat wall, slow flow, curl form: velocity = curl of three quadratic spline potentials.
Two overlapping smooth patches on the sphere (a yin-yang pair), faded into each other and into a graded room lattice.
Force from the least energy, and from work against a second test motion. numpy / scipy only."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, json, time, argparse
from scipy.interpolate import BSpline


# ---------------- second-order jets (value, gradient, hessian) at N points
class Jet:
    __slots__ = ('v', 'g', 'h')

    def __init__(s, v, g=None, h=None):
        s.v = v
        n = len(v)
        s.g = np.zeros((n, 3)) if g is None else g
        s.h = np.zeros((n, 3, 3)) if h is None else h

    def __add__(a, b):
        if isinstance(b, Jet):
            return Jet(a.v + b.v, a.g + b.g, a.h + b.h)
        return Jet(a.v + b, a.g, a.h)
    __radd__ = __add__

    def __neg__(a):
        return Jet(-a.v, -a.g, -a.h)

    def __sub__(a, b):
        return a + (-b)

    def __rsub__(a, b):
        return (-a) + b

    def __mul__(a, b):
        if isinstance(b, Jet):
            gg = a.g[:, :, None] * b.g[:, None, :]
            return Jet(a.v * b.v, a.v[:, None] * b.g + b.v[:, None] * a.g,
                       a.v[:, None, None] * b.h + b.v[:, None, None] * a.h + gg + gg.transpose(0, 2, 1))
        return Jet(a.v * b, a.g * b, a.h * b)
    __rmul__ = __mul__

    def fn(a, f0, f1, f2):
        return Jet(f0, f1[:, None] * a.g, f1[:, None, None] * a.h + f2[:, None, None] * a.g[:, :, None] * a.g[:, None, :])

    def inv(a):
        return a.fn(1 / a.v, -1 / a.v**2, 2 / a.v**3)

    def __truediv__(a, b):
        return a * b.inv() if isinstance(b, Jet) else a * (1.0 / b)

    def sqrt(a):
        s = np.sqrt(a.v)
        return a.fn(s, .5 / s, -.25 / s**3)

    def sub(a, m):
        return Jet(a.v[m], a.g[m], a.h[m])


def coord(x, i):
    g = np.zeros((len(x), 3))
    g[:, i] = 1
    return Jet(x[:, i].copy(), g)


def lin(x, a, x0):  # a.(x - x0)
    return Jet((x - x0) @ a, np.tile(a, (len(x), 1)))


def step(s, linear=False):  # rises from 0 at s<=0 to 1 at s>=1, zero slope and curvature at both ends
    c = np.clip(s.v, 0, 1)
    if linear:  # planted fault
        return s.fn(c, ((s.v > 0) & (s.v < 1)) * 1.0, 0 * c)
    return s.fn(c**3 * (10 - 15 * c + 6 * c * c), 30 * c * c * (1 - c)**2, 60 * c * (1 - c) * (1 - 2 * c))


def jacos(s):
    q = 1 - s.v**2
    return s.fn(np.arccos(s.v), -1 / np.sqrt(q), -s.v / q**1.5)


def jatan2(b, a):
    D = a.v**2 + b.v**2
    num = a.v[:, None] * b.g - b.v[:, None] * a.g
    g = num / D[:, None]
    dD = 2 * a.v[:, None] * a.g + 2 * b.v[:, None] * b.g
    dnum = (a.g[:, None, :] * b.g[:, :, None] + a.v[:, None, None] * b.h
            - b.g[:, None, :] * a.g[:, :, None] - b.v[:, None, None] * a.h)
    h = dnum / D[:, None, None] - num[:, :, None] * dD[:, None, :] / (D**2)[:, None, None]
    return Jet(np.arctan2(b.v, a.v), g, h)


# ---------------- quadratic splines
class Sp1:
    def __init__(s, br, drop_lo=0, drop_hi=0):
        s.br = np.asarray(br, float)
        s.t = np.r_[[s.br[0]] * 2, s.br, [s.br[-1]] * 2]
        s.n = len(s.br) + 1
        s.map = -np.ones(s.n, int)
        keep = np.arange(drop_lo, s.n - drop_hi)
        s.map[keep] = np.arange(len(keep))
        s.nk = len(keep)
        s.bs = BSpline(s.t, np.eye(s.n), 2)

    def ev(s, x):
        x = np.clip(x, s.br[0], s.br[-1])
        i = np.clip(np.searchsorted(s.br, x, 'right') - 1, 0, len(s.br) - 2)
        cols = i[:, None] + np.arange(3)[None, :]
        out = [np.take_along_axis(s.bs(x, nu=k), cols, 1) for k in (0, 1, 2)]
        return s.map[cols], out[0], out[1], out[2]


class Grid3:
    def __init__(s, sps):
        s.sps = sps
        s.nscal = sps[0].nk * sps[1].nk * sps[2].nk

    def ev(s, q):
        E = [sp_.ev(q[:, a]) for a, sp_ in enumerate(s.sps)]
        N = len(q)
        i0, i1, i2 = E[0][0][:, :, None, None], E[1][0][:, None, :, None], E[2][0][:, None, None, :]
        idx = (i0 * s.sps[1].nk + i1) * s.sps[2].nk + i2
        idx = np.where((i0 < 0) | (i1 < 0) | (i2 < 0), -1, idx).reshape(N, 27)

        def pr(k0, k1, k2):
            return (E[0][1 + k0][:, :, None, None] * E[1][1 + k1][:, None, :, None] * E[2][1 + k2][:, None, None, :]).reshape(N, 27)
        val = pr(0, 0, 0)
        d1 = np.stack([pr(1, 0, 0), pr(0, 1, 0), pr(0, 0, 1)], -1)
        d2 = np.empty((N, 27, 3, 3))
        for a in range(3):
            for b in range(a, 3):
                k = [0, 0, 0]
                k[a] += 1
                k[b] += 1
                d2[:, :, a, b] = d2[:, :, b, a] = pr(*k)
        return idx, val, d1, d2


def weighted(W, val, grad, hess):
    """jet W times functions (val [N,F], grad [N,F,3], hess [N,F,3,3]) -> grad, hess of the product"""
    g = W.g[:, None, :] * val[:, :, None] + W.v[:, None, None] * grad
    wg = W.g[:, None, :, None] * grad[:, :, None, :]
    h = W.h[:, None] * val[:, :, None, None] + wg + wg.transpose(0, 1, 3, 2) + W.v[:, None, None, None] * hess
    return g, h


# strain (6 scaled components) of curl(g e_c) from the hessian of g
EPS = np.zeros((3, 3, 3))
EPS[0, 1, 2] = EPS[1, 2, 0] = EPS[2, 0, 1] = 1
EPS[0, 2, 1] = EPS[2, 1, 0] = EPS[1, 0, 2] = -1
PAIRS = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
TS = np.zeros((3, 6, 3, 3))  # [c, m, j, k]
for c_ in range(3):
    for m_, (i_, k_) in enumerate(PAIRS):
        f_ = 1.0 if i_ == k_ else np.sqrt(2.0)
        for j_ in range(3):
            TS[c_, m_, j_, k_] += .5 * f_ * EPS[i_, j_, c_]
            TS[c_, m_, j_, i_] += .5 * f_ * EPS[k_, j_, c_]
TU = np.zeros((3, 3, 3))  # velocity u_i = eps_ijc g_j : [c, i, j]
for c_ in range(3):
    TU[c_] = EPS[:, :, c_]


def rotmat(v):
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    if a == 0:
        return np.eye(3)
    k = v / a
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * Kx @ Kx


PP = [np.eye(3), np.array([[-1., 0, 0], [0, 0, 1], [0, 1, 0]])]  # the yin-yang pair


class Model:
    def __init__(s, P):
        s.P = P
        eps, h = P['eps'], P['h']
        s.c = np.array([P['shift'][0], P['shift'][1], 1 + eps])
        s.Q = rotmat(P['rot'])
        s.T, s.rho0 = P['T'], P['rho0']
        s.Tw, s.z0 = P['Tw'], P['z0']
        # room lattice: uniform near the body, graded outwards
        def graded(lo_u, hi_u, lo, hi):
            n = max(2, int(round((hi_u - lo_u) / h)))
            b = list(np.linspace(lo_u, hi_u, n + 1))
            d = (hi_u - lo_u) / n
            dd = d
            while hi is not None and b[-1] < hi - 1e-9:
                dd *= P['grade']
                b.append(min(b[-1] + dd, hi) if b[-1] + 1.6 * dd < hi else hi)
            dd = d
            while lo is not None and b[0] > lo + 1e-9:
                dd *= P['grade']
                b.insert(0, max(b[0] - dd, lo) if b[0] - 1.6 * dd > lo else lo)
            return np.array(b)
        L, U = P['L'], P['unif']
        bx = graded(-U, U, -L, L)
        bz = graded(0, 2 + eps + U - 1, None, L)
        bz = np.unique(np.r_[bz, P['zextra']])
        cl = 2 if P['clamp'] else 0
        s.room = Grid3([Sp1(bx, cl, cl), Sp1(bx, cl, cl), Sp1(bz, 2, cl)])
        s.bx, s.bz = bx, bz
        # body patches: colatitude, longitude, distance
        dl, s.m = P['delta'], P['ramp']
        s.tha, s.thb = np.pi / 4 - dl, 3 * np.pi / 4 + dl
        s.pha, s.phb = -3 * np.pi / 4 - dl, 3 * np.pi / 4 + dl
        s.rbr = np.array(P['rbr']) if P['rbr'] else np.linspace(0, s.T, P['nrho'] + 1)
        nth = P['nth']
        nph = int(round(nth * (s.phb - s.pha) / (s.thb - s.tha)))
        s.patch = Grid3([Sp1(np.linspace(s.tha, s.thb, nth + 1)), Sp1(np.linspace(s.pha, s.phb, nph + 1)),
                         Sp1(s.rbr, 2, 0)])
        s.film2 = (s.room.sps[0], s.room.sps[1])
        s.nR = 3 * s.room.nscal
        s.nB = 3 * s.patch.nscal
        s.nF = 3 * s.room.sps[0].nk * s.room.sps[1].nk if P['film'] else 0
        s.off = [0, s.nR, s.nR + s.nB, s.nR + 2 * s.nB, s.nR + 2 * s.nB + s.nF]
        s.off.append(s.off[-1] + (3 if P['const'] else 0))
        s.ndof = s.off[-1]

    # ---- rigid motions: 0 towards the wall, 1 along x, 2 turning about y
    MOT = [(np.array([0, 0, -1.]), np.zeros(3)), (np.array([1., 0, 0]), np.zeros(3)), (np.zeros(3), np.array([0, 1., 0]))]

    def blocks(s, x, alt=False):
        """yield the function blocks at points x: (dof [N',F], rows index into x, comp vector a, grad, hess);
        also the motion fields: list of 3 (grad [N,3(c),3], hess [N,3(c),3,3])"""
        P = s.P
        N = len(x)
        lin_f = P['fault'] == 'linw'
        yj = [lin(x, s.Q[:, a], s.c) for a in range(3)]
        r = (yj[0] * yj[0] + yj[1] * yj[1] + yj[2] * yj[2]).sqrt()
        rho = r - 1.0
        z = coord(x, 2)
        T, rho0, Tw, z0 = (s.T, s.rho0, s.Tw, s.z0) if not alt else (P['T2'], P['rho02'], s.Tw * .8, s.z0 * .8)
        fB = 1.0 - step((rho - rho0) / (T - rho0))
        fW = 1.0 - step((z - z0) / (Tw - z0))
        ell = rho + z
        t = rho / ell
        Hs = t * t * (3.0 - 2.0 * t)
        wB = fB * (1.0 - fW * Hs)
        wR = 1.0 - wB
        ff = fB * fW
        t2 = t * t * (1.0 - t) * (1.0 - t)
        # motions
        nj = [lin(x, np.eye(3)[i], s.c) / r for i in range(3)]
        mot = []
        xb = s.c - np.array([0, 0, 1.])
        for U, Om in s.MOT:
            G = np.zeros((N, 3, 3))
            Hh = np.zeros((N, 3, 3, 3))
            for c in range(3):
                # A_rig_c = .5 (U x (x - x0))_c - .5 (r^2 - 1) Om_c
                x0 = xb if alt else s.c
                a = .5 * np.cross(np.eye(3)[c], U)  # (U x d)_c = d . (e_c x U)
                A = lin(x, a, x0) - .5 * Om[c] * (r * r - 1.0)
                j = wB * A
                if P['slope'] and not alt:
                    # (n.grad) A_rig_c = .5 (U x n)_c - r Om_c
                    dn = .5 * (nj[0] * np.cross(np.eye(3)[c], U)[0] + nj[1] * np.cross(np.eye(3)[c], U)[1]
                               + nj[2] * np.cross(np.eye(3)[c], U)[2]) - r * Om[c]
                    j = j - 2.0 * (t2 * ell * ff) * dn
                G[:, c] = j.g
                Hh[:, c] = j.h
            mot.append((G, Hh))
        if alt:
            return mot
        out = []
        # room
        m = np.nonzero((wR.v != 0) | (np.abs(wR.g).sum(1) != 0))[0]
        if len(m):
            idx, val, d1, d2 = s.room.ev(x[m])
            g, hh = weighted(wR.sub(m), val, d1, d2)
            for c in range(3):
                out.append((np.where(idx < 0, -1, s.off[0] + 3 * idx + c), m, np.eye(3)[c], g, hh))
        # body patches
        inB = fB.v > 0
        yv = np.stack([j.v for j in yj], 1)
        psis = []
        for k in range(2):
            yp = yv @ PP[k].T
            th = np.arccos(np.clip(yp[:, 2] / r.v, -1, 1))
            ph = np.arctan2(yp[:, 1], yp[:, 0])
            ok = inB & (th > s.tha) & (th < s.thb) & (ph > s.pha) & (ph < s.phb)
            mk = np.nonzero(ok)[0]
            ypj = [PP[k][a, 0] * yj[0].sub(mk) + PP[k][a, 1] * yj[1].sub(mk) + PP[k][a, 2] * yj[2].sub(mk) for a in range(3)]
            thj = jacos(ypj[2] / r.sub(mk))
            phj = jatan2(ypj[1], ypj[0])
            psi = (step((thj - s.tha) / s.m, lin_f) * step((s.thb - thj) / s.m, lin_f)
                   * step((phj - s.pha) / s.m, lin_f) * step((s.phb - phj) / s.m, lin_f))
            psis.append((mk, psi, thj, phj))
        tot = np.zeros(N)
        for mk, psi, _, _ in psis:
            tot[mk] += psi.v
        assert (not inB.any()) or tot[inB].min() > 1e-3, 'patches do not cover the sphere'
        full = []
        for mk, psi, _, _ in psis:  # psi as a jet on all points (zero outside its patch)
            J = Jet(np.zeros(N))
            J.v[mk], J.g[mk], J.h[mk] = psi.v, psi.g, psi.h
            full.append(J)
        sm = Jet(np.where(inB, tot, 1.0), full[0].g + full[1].g, full[0].h + full[1].h)
        for k, (mk, psi, thj, phj) in enumerate(psis):
            if not len(mk):
                continue
            W = (wB * (full[k] / sm)).sub(mk)
            q = np.stack([thj.v, phj.v, rho.v[mk]], 1)
            idx, val, d1, d2 = s.patch.ev(q)
            Jq = np.stack([thj.g, phj.g, rho.g[mk]], 1)       # [N,a,i]
            Hq = np.stack([thj.h, phj.h, rho.h[mk]], 1)       # [N,a,i,j]
            gx = np.einsum('nfa,nai->nfi', d1, Jq)
            hx = np.einsum('nfab,nai,nbj->nfij', d2, Jq, Jq, optimize=True) + np.einsum('nfa,naij->nfij', d1, Hq)
            g, hh = weighted(W, val, gx, hx)
            for c in range(3):
                out.append((np.where(idx < 0, -1, s.off[1 + k] + 3 * idx + c), mk, s.Q[:, c], g, hh))
        # three constants a body: the motion's potential is known only up to a gradient (the plane's flux constant)
        if P['const']:
            m = np.nonzero((wB.v != 0) | (np.abs(wB.g).sum(1) != 0))[0]
            if len(m):
                W = wB.sub(m)
                for c in range(3):
                    out.append((np.full((len(m), 1), s.off[4] + c), m, s.Q[:, c], W.g[:, None, :], W.h[:, None]))
        # film fields: lateral room splines times a profile with double zeros on both surfaces
        if P['film']:
            m = np.nonzero(ff.v > 0)[0]
            if len(m):
                ix, vx, dx, ddx = s.film2[0].ev(x[m, 0])
                iy, vy, dy, ddy = s.film2[1].ev(x[m, 1])
                n = len(m)
                idx = (ix[:, :, None] * s.film2[1].nk + iy[:, None, :])
                idx = np.where((ix[:, :, None] < 0) | (iy[:, None, :] < 0), -1, idx).reshape(n, 9)
                val = (vx[:, :, None] * vy[:, None, :]).reshape(n, 9)
                d1 = np.zeros((n, 9, 3))
                d1[:, :, 0] = (dx[:, :, None] * vy[:, None, :]).reshape(n, 9)
                d1[:, :, 1] = (vx[:, :, None] * dy[:, None, :]).reshape(n, 9)
                d2 = np.zeros((n, 9, 3, 3))
                d2[:, :, 0, 0] = (ddx[:, :, None] * vy[:, None, :]).reshape(n, 9)
                d2[:, :, 1, 1] = (vx[:, :, None] * ddy[:, None, :]).reshape(n, 9)
                d2[:, :, 0, 1] = d2[:, :, 1, 0] = (dx[:, :, None] * dy[:, None, :]).reshape(n, 9)
                base = (ff * t2).sub(m)
                Wn = base / ell.sub(m)
                Wt = base * (1.0 - 2.0 * t.sub(m))
                for c in range(3):
                    g, hh = weighted(Wn if c == 2 else Wt, val, d1, d2)
                    out.append((np.where(idx < 0, -1, s.off[3] + 3 * idx + c), m, np.eye(3)[c], g, hh))
        return out, mot

    # ---- points
    def shell_points(s):
        P = s.P
        eps, ng = P['eps'], P['ng']
        gp, gw = np.polynomial.legendre.leggauss(ng)
        gp, gw = .5 * (gp + 1), .5 * gw
        Tc, ra = P['Tchi'], P['rhoa']
        cz = s.c[2]
        ths = np.arccos(min(1.0, cz / (1 + Tc)))
        a = np.sqrt(2 * eps)
        br = [0.0]
        f = .5
        while a * f < .8 * ths:
            br.append(a * f)
            f *= 2
        if ths > 0:
            br.append(ths)
        nout = P['nout']
        br += list(np.linspace(ths, np.pi, nout + 1)[1:])
        br = np.array(br)
        nphi, nsr = P['nphi'], P['nsr']
        X, W = [], []
        phb = np.linspace(0, 2 * np.pi, nphi + 1) + .1234
        for i in range(len(br) - 1):
            th = br[i] + (br[i + 1] - br[i]) * gp
            wth = (br[i + 1] - br[i]) * gw
            ct = np.cos(th)
            rmax = np.where(ct > 1e-12, np.minimum(Tc, cz / np.maximum(ct, 1e-12) - 1), Tc)
            sb = np.linspace(0, 1, nsr + 1) if not P['rbr'] else np.unique(np.r_[s.rbr[s.rbr < Tc], Tc]) / Tc
            nsr = len(sb) - 1
            for k in range(nsr):
                sv = sb[k] + (sb[k + 1] - sb[k]) * gp
                sw = (sb[k + 1] - sb[k]) * gw
                for j in range(nphi):
                    ph = phb[j] + (phb[j + 1] - phb[j]) * gp
                    wph = (phb[j + 1] - phb[j]) * gw
                    TH, S, PH = np.meshgrid(th, sv, ph, indexing='ij')
                    RM = np.broadcast_to(rmax[:, None, None], TH.shape)
                    rho = S * RM
                    rr = 1 + rho
                    w = (wth[:, None, None] * sw[None, :, None] * wph[None, None, :]) * RM * rr**2 * np.sin(TH)
                    d = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), -np.cos(TH)], -1)
                    x = s.c + rr[..., None] * d
                    cc = np.clip((rho - ra) / (Tc - ra), 0, 1)
                    chi = 1 - cc**3 * (10 - 15 * cc + 6 * cc * cc)
                    X.append(x.reshape(-1, 3))
                    W.append((w * chi).ravel())
        X, W = np.concatenate(X), np.concatenate(W)
        k = W > 0
        return X[k], W[k]

    def room_points(s):
        P = s.P
        Tc, ra = P['Tchi'], P['rhoa']
        bx, bz = s.bx, s.bz
        X, W = [], []
        cx = .5 * (bx[1:] + bx[:-1])
        cz_ = .5 * (bz[1:] + bz[:-1])
        I, J, K = np.meshgrid(np.arange(len(cx)), np.arange(len(cx)), np.arange(len(cz_)), indexing='ij')
        I, J, K = I.ravel(), J.ravel(), K.ravel()
        lo = np.stack([bx[I], bx[J], bz[K]], 1)
        hi = np.stack([bx[I + 1], bx[J + 1], bz[K + 1]], 1)
        near_pt = np.clip(s.c, lo, hi)
        dmin = np.linalg.norm(near_pt - s.c, axis=1)
        dmax = np.linalg.norm(np.maximum(np.abs(lo - s.c), np.abs(hi - s.c)), axis=1)
        far = dmin > 1 + max(s.T, Tc) + 1e-9
        inside = dmax < 1 + ra
        for sel, n in ((far, 3), (~far & ~inside, P['ng'])):
            gp, gw = np.polynomial.legendre.leggauss(n)
            gp, gw = .5 * (gp + 1), .5 * gw
            l, hh = lo[sel], hi[sel]
            d = hh - l
            G = np.stack(np.meshgrid(gp, gp, gp, indexing='ij'), -1).reshape(-1, 3)
            GW = (gw[:, None, None] * gw[None, :, None] * gw[None, None, :]).ravel()
            x = (l[:, None, :] + d[:, None, :] * G[None]).reshape(-1, 3)
            w = (d.prod(1)[:, None] * GW[None]).ravel()
            rho = np.linalg.norm(x - s.c, axis=1) - 1
            cc = np.clip((rho - ra) / (Tc - ra), 0, 1)
            w = w * cc**3 * (10 - 15 * cc + 6 * cc * cc)
            k = w > 0
            X.append(x[k])
            W.append(w[k])
        return np.concatenate(X), np.concatenate(W)

    # ---- sums
    def assemble(s, chunk=3000, log=None):
        P = s.P
        a_in = P['inertia']  # density / step; 0 = slow flow
        nrow = 9 if a_in else 6
        K = sp.csr_matrix((s.ndof, s.ndof))
        R = np.zeros((s.ndof, 3))
        R2 = np.zeros((s.ndof, 3))
        M0 = np.zeros((3, 3))
        M2 = np.zeros((3, 3))
        M0v = np.zeros((3, 3))  # viscous part only
        xs, ws = s.shell_points()
        xr, wr = s.room_points()
        s.npts = (len(xs), len(xr))
        X, Wt = np.concatenate([xs, xr]), np.concatenate([ws, wr])
        s.vol = Wt.sum()
        acc = []
        for i0 in range(0, len(X), chunk):
            x, w = X[i0:i0 + chunk], Wt[i0:i0 + chunk]
            N = len(x)
            out, mot = s.blocks(x)
            mot2 = s.blocks(x, alt=True)
            sw = np.sqrt(2 * w)
            swm = np.sqrt(a_in * w) if a_in else None

            def rows_of(Gc, Hc):  # full vector field: grad [N,3,3], hess [N,3,3,3]
                st = np.einsum('cmjk,ncjk->nm', TS, Hc) * sw[:, None]
                if a_in:
                    st = np.concatenate([st, np.einsum('cij,ncj->ni', TU, Gc) * swm[:, None]], 1)
                return st.ravel()
            G = np.stack([rows_of(*m_) for m_ in mot], 1)
            G2 = np.stack([rows_of(*m_) for m_ in mot2], 1)
            rr, cc, dd = [], [], []
            for dof, m, a, g, hh in out:
                Ta = np.einsum('c,cmjk->mjk', a, TS)
                st = np.einsum('mjk,nfjk->nfm', Ta, hh) * sw[m][:, None, None]
                if a_in:
                    Tu = np.einsum('c,cij->ij', a, TU)
                    st = np.concatenate([st, np.einsum('ij,nfj->nfi', Tu, g) * swm[m][:, None, None]], 2)
                rws = (m[:, None, None] * nrow + np.arange(nrow)[None, None, :]) + 0 * dof[:, :, None]
                cls = dof[:, :, None] + 0 * rws
                k = (cls >= 0) & (st != 0)
                rr.append(rws[k]); cc.append(cls[k]); dd.append(st[k])
            B = sp.csr_matrix((np.concatenate(dd), (np.concatenate(rr), np.concatenate(cc))), shape=(nrow * N, s.ndof))
            acc.append(B.T @ B)
            if len(acc) >= 8:
                K = K + sum(acc[1:], acc[0]); acc = []
            R += B.T @ G
            R2 += B.T @ G2
            M0 += G.T @ G
            M2 += G2.T @ G
            if a_in:
                Gv = G.reshape(N, nrow, 3)[:, :6].reshape(-1, 3)
                M0v += Gv.T @ Gv
            if log and (i0 // chunk) % 20 == 0:
                log(f'  points {i0}/{len(X)}')
        if acc:
            K = K + sum(acc[1:], acc[0])
        s.K, s.R, s.R2, s.M0, s.M2 = K.tocsr(), R, R2, M0, M2
        return s


def pcg(K, b, tol=1e-10, maxit=40000):
    """plain conjugate gradients on a unit-diagonal matrix; returns x, steps, extreme Ritz values"""
    x = np.zeros_like(b); r = b.copy(); p = r.copy(); rs = r @ r; b2 = np.sqrt(rs)
    al, be = [], []
    for it in range(maxit):
        Kp = K @ p
        a = rs / (p @ Kp)
        x += a * p; r -= a * Kp
        rn = r @ r
        al.append(a)
        if np.sqrt(rn) < tol * b2:
            break
        be.append(rn / rs)
        p = r + (rn / rs) * p; rs = rn
    n = len(al)
    d = np.array([1 / al[0]] + [1 / al[i] + be[i - 1] / al[i - 1] for i in range(1, n)])
    e = np.array([np.sqrt(be[i]) / al[i] for i in range(n - 1)])
    from scipy.linalg import eigvalsh_tridiagonal
    ev = eigvalsh_tridiagonal(d, e) if n > 1 else d
    return x, n, ev[0], ev[-1]


def solve(s, log=print):
    P = s.P
    d = s.K.diagonal()
    fam = np.searchsorted(s.off, np.arange(s.ndof), 'right') - 1
    keep = np.zeros(s.ndof, bool)
    for f in range(5):
        m = fam == f
        if m.any() and d[m].max() > 0:
            keep |= m & (d > P['tau'] * d[m].max())
    ii = np.nonzero(keep)[0]
    sc = 1 / np.sqrt(d[ii])
    S = sp.diags(sc)
    Ks = (S @ s.K[ii][:, ii] @ S).tocsr()
    Rs = sc[:, None] * s.R[ii]
    R2s = sc[:, None] * s.R2[ii]
    n = len(ii)
    res = dict(unknowns=int(n), by_family=[int((fam[ii] == f).sum()) for f in range(5)], total_functions=int(s.ndof),
               points=list(map(int, s.npts)), volume=float(s.vol), nnz=int(Ks.nnz))
    C = np.zeros((n, 3)); steps = []; ritz = []
    for k in range(3):
        if np.abs(Rs[:, k]).max() == 0 or k not in P['mots']:
            steps.append(0); ritz.append((0, 0)); continue
        x, it, lo, hi = pcg(Ks, -Rs[:, k], maxit=P['maxit'])
        C[:, k] = x; steps.append(int(it)); ritz.append((float(lo), float(hi)))
        log(f'  cg motion {k}: {it} steps, ritz {lo:.3e} {hi:.3e}')
    res['cg_steps'] = steps
    res['ritz'] = ritz
    res['cond_cg'] = [float(h_ / l_) if l_ > 0 else None for l_, h_ in ritz]
    Rm = s.M0 + Rs.T @ C
    s.Cfull = np.zeros((s.ndof, 3))
    s.Cfull[ii] = sc[:, None] * C
    res['jump'] = jump(s)
    R2m = s.M2 + R2s.T @ C
    res['resist_energy'] = Rm.tolist()
    res['resist_second'] = R2m.tolist()
    res['M0'] = s.M0.tolist()
    if P['eig'] and n <= P['eigmax']:
        w, V = np.linalg.eigh(Ks.toarray())
        top = w[-1]
        res['eig_top'] = float(top)
        res['eig_small'] = [float(v) for v in w[:min(n, 6000)]]
        for cut in (1e-13, 1e-11, 1e-9):
            res[f'n_below_{cut:g}'] = int((w < cut * top).sum())
        nz = w > 1e-11 * top
        res['cond_flow'] = float(top / w[nz][0])
        res['null_count'] = int((~nz).sum())
        Cd = -(V[:, nz] / w[nz]) @ (V[:, nz].T @ Rs)
        res['resist_energy_eig'] = (s.M0 + Rs.T @ Cd).tolist()
        # how much the right sides excite the dropped part (must be roundoff)
        res['rhs_in_null'] = float(np.abs(V[:, ~nz].T @ Rs).max() / np.abs(Rs).max()) if (~nz).any() else 0.0
        # family make-up of the flow-free combinations
        Vn = V[:, ~nz]
        res['null_by_family'] = [float((Vn[fam[ii] == f]**2).sum()) for f in range(5)]
    return res


def velocity(s, x):
    """the solved flow at points x for the three motions: [N,3(i),3(motion)]"""
    out, mot = s.blocks(x)
    u = np.stack([np.einsum('cij,ncj->ni', TU, m_[0]) for m_ in mot], -1)
    for dof, m, a, g, hh in out:
        Tu = np.einsum('c,cij->ij', a, TU)
        cf = np.where(dof[:, :, None] >= 0, s.Cfull[np.maximum(dof, 0)], 0.0)  # [n,F,3]
        u[m] += np.einsum('ij,nfj,nfk->nik', Tu, g, cf)
    return u


def jump(s, n=400, d=1e-6):
    """largest jump of the solved speed across the ends of patch 0's weight (colatitude and longitude ends),
    and for comparison across a surface where nothing ends; in units of the body's speed"""
    rng = np.random.default_rng(5)
    res = {}

    def pts(th, ph, rho):
        y = (1 + rho)[:, None] * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
        return s.c + y @ s.Q.T
    rho = rng.uniform(.05, .9 * s.T, n)
    for name, th0 in (('weight_end', s.tha), ('ramp_top', s.tha + s.m), ('nowhere', s.tha + .37 * s.m)):
        ph = rng.uniform(s.pha + s.m, s.phb - s.m, n)
        xa, xb = pts(np.full(n, th0 - d), ph, rho), pts(np.full(n, th0 + d), ph, rho)
        k = (xa[:, 2] > .02) & (xb[:, 2] > .02)
        res[name] = float(np.abs(velocity(s, xa[k]) - velocity(s, xb[k])).max())
    # speed on the body and on the wall
    nn = rng.normal(size=(n, 3)); nn /= np.linalg.norm(nn, axis=1)[:, None]
    xs = s.c + (1 + 1e-10) * nn
    xs = xs[xs[:, 2] > 1e-3]
    u = velocity(s, xs)
    ex = np.stack([U[None, :] + np.cross(Om, xs - s.c) for U, Om in s.MOT], -1)
    res['slip_body'] = float(np.abs(u - ex).max())
    xw = np.c_[rng.uniform(-1.5, 1.5, (n, 2)), np.full(n, 1e-10)]
    res['slip_wall'] = float(np.abs(velocity(s, xw)).max())
    return res


DEF = dict(eps=.1, h=.5, nth=4, nrho=2, T=.6, rho0=.15, Tw=.5, z0=.15, L=10., unif=2., grade=1.6, clamp=1,
           delta=.26, ramp=.5, film=1, const=1, slope=1, rot=[0., 0, 0], shift=[0., 0], fault='', ng=4, nphi=8, nsr=2, nout=4,
           Tchi=.5, rhoa=.2, T2=.45, rho02=.1, tau=1e-9, eig=0, eigmax=9000, maxit=40000, inertia=0., rbr=None, zextra=[], mots=[0, 1, 2], keepspec=0)


def run(**kw):
    P = dict(DEF); P.update(kw)
    t0 = time.time()
    m = Model(P).assemble()
    t1 = time.time()
    res = solve(m)
    res['params'] = P
    res['time_assemble'], res['time_solve'] = t1 - t0, time.time() - t1
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='{}')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    res = run(**json.loads(a.set))
    Rm = np.array(res['resist_energy']); R2 = np.array(res['resist_second'])
    print('unknowns', res['unknowns'], res['by_family'], 'points', res['points'], 'cg', res['cg_steps'])
    print('towards/6pi %.5f  along/6pi %.5f  turn/8pi %.5f  couple/6pi %.5f' % (Rm[0, 0] / 6 / np.pi, Rm[1, 1] / 6 / np.pi, Rm[2, 2] / 8 / np.pi, Rm[1, 2] / 6 / np.pi))
    print('second reading   %.5f  %.5f  %.5f  %.5f' % (R2[0, 0] / 6 / np.pi, R2[1, 1] / 6 / np.pi, R2[2, 2] / 8 / np.pi, R2[1, 2] / 6 / np.pi))
    for k in ('cond_flow', 'null_count', 'cond_cg', 'time_assemble', 'time_solve'):
        print(k, res.get(k))
    if a.out:
        json.dump(res, open(a.out, 'w'))
