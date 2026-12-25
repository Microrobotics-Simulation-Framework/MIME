"""Steady Stokes flow round a ball inside a ball cavity, by Fourier mode in the angle, on a square (r, z) lattice that is not fitted.

Velocity = lift + weight x Q2 lattice functions (+ a few film functions), volume rows on each wet piece of a cell.
Mode 0: motion along the axis.  Mode 1: motion across the axis.  Read: dissipation at unit speed (the drag), viscosity 1.
Arms differ in the lift, in the film functions and in the weighting of the rows.
"""
import sys
import json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.interpolate import BSpline


class J:
    """a function of (r, z) with first and (if given) second derivatives at a set of points"""
    __slots__ = ('v', 'r', 'z', 'rr', 'rz', 'zz')

    def __init__(s, v, r, z, rr=None, rz=None, zz=None):
        s.v, s.r, s.z, s.rr, s.rz, s.zz = v, r, z, rr, rz, zz

    def __add__(a, b):
        if isinstance(b, J):
            two = a.rr is not None and b.rr is not None
            return J(a.v + b.v, a.r + b.r, a.z + b.z, *( (a.rr + b.rr, a.rz + b.rz, a.zz + b.zz) if two else (None,) * 3))
        return J(a.v + b, a.r, a.z, a.rr, a.rz, a.zz)
    __radd__ = __add__

    def __neg__(a):
        return a * (-1.)

    def __sub__(a, b):
        return a + (-b if isinstance(b, J) else -b)

    def __rsub__(a, b):
        return (-a) + b

    def __mul__(a, b):
        if isinstance(b, J):
            two = a.rr is not None and b.rr is not None
            v = a.v * b.v
            r = a.r * b.v + a.v * b.r
            z = a.z * b.v + a.v * b.z
            if not two:
                return J(v, r, z)
            return J(v, r, z, a.rr * b.v + 2 * a.r * b.r + a.v * b.rr, a.rz * b.v + a.r * b.z + a.z * b.r + a.v * b.rz,
                     a.zz * b.v + 2 * a.z * b.z + a.v * b.zz)
        if a.rr is None:
            return J(a.v * b, a.r * b, a.z * b)
        return J(a.v * b, a.r * b, a.z * b, a.rr * b, a.rz * b, a.zz * b)
    __rmul__ = __mul__

    def of(a, f, f1, f2=None):
        """f(a) given the values f, f', f'' at a.v"""
        if a.rr is None or f2 is None:
            return J(f, f1 * a.r, f1 * a.z)
        return J(f, f1 * a.r, f1 * a.z, f2 * a.r ** 2 + f1 * a.rr, f2 * a.r * a.z + f1 * a.rz, f2 * a.z ** 2 + f1 * a.zz)

    def inv(a):
        i = 1. / a.v
        return a.of(i, -i * i, 2 * i ** 3)

    def __truediv__(a, b):
        return a * b.inv() if isinstance(b, J) else a * (1. / b)

    def sqrt(a):
        s = np.sqrt(a.v)
        return a.of(s, .5 / s, -.25 / s ** 3)

    def dr(a):
        return J(a.r, a.rr, a.rz)

    def dz(a):
        return J(a.z, a.rz, a.zz)


def coords(r, z):
    o, e = np.zeros_like(r), np.ones_like(r)
    return J(r, e, o, o, o, o), J(z, o, e, o, o, o)


class Geo:
    """ball of radius a centred at (0, zc) inside a ball cavity of radius Rc centred at the origin"""

    def __init__(s, gap, a=3., Rc=7.):
        s.a, s.Rc, s.gap = a, Rc, gap
        s.zc = Rc - a - gap
        s.rmax, s.zmin, s.zmax = Rc, -Rc, Rc

    def walls(s, R, Z):
        """wall functions: zero with slope one on the ball and on the cavity, smooth everywhere"""
        wb = (R * R + (Z - s.zc) * (Z - s.zc) - s.a ** 2) * (.5 / s.a)
        wc = (s.Rc ** 2 - R * R - Z * Z) * (.5 / s.Rc)
        return wb, wc

    def wet(s, r, z0, z1):
        """wet intervals of the column at radius r inside [z0, z1]: list of (lo, hi, kind), kind 0 below the ball, 1 above, 2 clear"""
        c = np.sqrt(max(s.Rc ** 2 - r * r, 0.))
        lo, hi = max(z0, -c), min(z1, c)
        if hi <= lo:
            return []
        if r >= s.a:
            return [(lo, hi, 2)]
        b = np.sqrt(s.a ** 2 - r * r)
        out = []
        if min(hi, s.zc - b) > lo:
            out.append((lo, min(hi, s.zc - b), 0))
        if hi > max(lo, s.zc + b):
            out.append((max(lo, s.zc + b), hi, 1))
        return out

    def breaks(s, r0, r1, z0, z1, h):
        """radii in (r0, r1) where the column's make-up changes, plus a grading along the film and towards the equators"""
        B = [r0, r1]
        for zz in (z0, z1):
            for cen, rad in ((s.zc, s.a), (0., s.Rc)):
                q = rad ** 2 - (zz - cen) ** 2
                if q > 0:
                    B.append(np.sqrt(q))
        for rad in (s.a, s.Rc):
            B.append(rad)
            B += [rad - h * .5 ** k for k in range(1, 14)]
        if z1 > s.zc + s.a - 2 * h:                                   # the film's cells: panels on which the gap grows by a half
            kap = 1. / s.a - 1. / s.Rc
            k = 1
            while True:
                rk = np.sqrt(2 * s.gap * (1.5 ** k - 1) / kap)
                if rk > r1 or rk > .8 * s.a:
                    break
                B.append(rk)
                k += 1
        B = sorted(b for b in set(B) if r0 <= b <= min(r1, s.Rc))
        out = [B[0]]
        for b in B[1:]:
            if b - out[-1] > 1e-13:
                out.append(b)
        return out


class GeoW:
    """ball of radius a at height gap over the plane floor z = 0, closed by a dome of radius Rd about the origin"""

    def __init__(s, gap, a=3., Rd=9.):
        s.a, s.Rd, s.gap = a, Rd, gap
        s.zc = a + gap
        s.rmax, s.zmin, s.zmax = Rd, 0., Rd

    def walls(s, R, Z):
        wb = (R * R + (Z - s.zc) * (Z - s.zc) - s.a ** 2) * (.5 / s.a)
        wd = (s.Rd ** 2 - R * R - Z * Z) * (.5 / s.Rd)
        return wb, Z * wd / (Z + wd)

    def wet(s, r, z0, z1):
        c = np.sqrt(max(s.Rd ** 2 - r * r, 0.))
        lo, hi = max(z0, 0.), min(z1, c)
        if hi <= lo:
            return []
        if r >= s.a:
            return [(lo, hi, 2)]
        b = np.sqrt(s.a ** 2 - r * r)
        out = []
        if min(hi, s.zc - b) > lo:
            out.append((lo, min(hi, s.zc - b), 0))
        if hi > max(lo, s.zc + b):
            out.append((max(lo, s.zc + b), hi, 1))
        return out

    def breaks(s, r0, r1, z0, z1, h):
        B = [r0, r1]
        for zz in (z0, z1):
            for cen, rad in ((s.zc, s.a), (0., s.Rd)):
                q = rad ** 2 - (zz - cen) ** 2
                if q > 0:
                    B.append(np.sqrt(q))
        for rad in (s.a, s.Rd):
            B.append(rad)
            B += [rad - h * .5 ** k for k in range(1, 14)]
        if z0 < s.zc - s.a + 2 * h:
            k = 1
            while True:
                rk = np.sqrt(2 * s.gap * (1.5 ** k - 1) * s.a)
                if rk > r1 or rk > .8 * s.a:
                    break
                B.append(rk)
                k += 1
        B = sorted(b for b in set(B) if r0 <= b <= min(r1, s.Rd))
        out = [B[0]]
        for b in B[1:]:
            if b - out[-1] > 1e-13:
                out.append(b)
        return out


GX, GW = np.polynomial.legendre.leggauss(8)
GX, GW = .5 * (GX + 1), .5 * GW
GXR, GWR = np.polynomial.legendre.leggauss(6)
GXR, GWR = .5 * (GXR + 1), .5 * GWR


def cellpoints(g, r0, z0, h):
    """integration points of the wet part of a cell: r, z, weight (with the factor r), piece number"""
    P = []
    bs = g.breaks(r0, r0 + h, z0, z0 + h, h)
    for i in range(len(bs) - 1):
        for x, w in zip(GXR, GWR):
            r = bs[i] + (bs[i + 1] - bs[i]) * x
            for lo, hi, kind in g.wet(r, z0, z0 + h):
                zz = lo + (hi - lo) * GX
                ww = (bs[i + 1] - bs[i]) * w * (hi - lo) * GW * r
                P.append(np.stack([np.full(len(GX), r), zz, ww, np.full(len(GX), float(kind))], 1))
    if not P:
        return None
    P = np.concatenate(P)
    kinds = set(P[:, 3].astype(int))
    if 2 in kinds or not (0 in kinds and 1 in kinds):
        P[:, 3] = 0                                                   # one connected piece
    return P


def strain(ur, uf, uz, r, m):
    """rows of the symmetric gradient (six, the mixed ones times root 2) and the divergence of the mode (ur c, uf s, uz c)"""
    ir = 1. / r
    s2 = np.sqrt(.5)
    S = np.stack([ur.r, (m * uf.v + ur.v) * ir, uz.z, s2 * (uf.r - (m * ur.v + uf.v) * ir), s2 * (ur.z + uz.r), s2 * (uf.z - m * uz.v * ir)])
    return S, ur.r + (ur.v + m * uf.v) * ir + uz.z


def curlmode(ar, af, az, R):
    """velocity mode (ur c, uf s, uz c) of the potential mode (ar s, af c, az s), mode 1"""
    iR = R.inv()
    return az * iR - af.dz(), ar.dz() - az.dr(), af.dr() + (af - ar) * iR


class Problem:
    def __init__(s, gap, h, m, lift='film', rows='w', zs=0.37, chi=True, lattice=True, deg=2, blend='cubic', shear='free', ext='normal', geo='bb'):
        s.g = Geo(gap) if geo == 'bb' else GeoW(gap)
        s.ext = ext
        s.h, s.m, s.lift, s.rows, s.chi, s.lattice, s.deg, s.blend, s.shear = h, m, lift, rows, chi, lattice, deg, blend, shear
        g = s.g
        s.nr = int(np.ceil(g.rmax / h - 1e-9))
        s.z0 = g.zmin - zs * h
        s.nz = int(np.ceil((g.zmax - s.z0) / h - 1e-9))
        s.ncomp = 2 if m == 0 else 3
        s.nn = (2 * s.nr + 1) * (2 * s.nz + 1)
        if m == 1 and lift == 'film' and chi:                         # the scalar on the ball: splines in the cosine of the polar angle
            nth = max(2, int(round(np.pi * g.a / h)))
            t = np.cos(np.linspace(np.pi, 0., nth + 1))
            kn = np.concatenate([[t[0]] * deg, t, [t[-1]] * deg])
            nb = len(kn) - deg - 1
            s.spl = BSpline(kn, np.eye(nb), deg)
            s.spl1, s.spl2 = s.spl.derivative(1), s.spl.derivative(2)
            s.nchi = nb
        else:
            s.nchi = 0
        s.nsh = 1 if (m == 1 and lift == 'film' and shear == 'free') else 0
        s.ne = s.nchi + s.nsh + 1                                     # film functions, then the lift as the last column

    def step(s, sig):
        if s.blend == 'cubic':
            return sig.of(3 * sig.v ** 2 - 2 * sig.v ** 3, 6 * sig.v * (1 - sig.v), 6 - 12 * sig.v)
        x = sig.v                                                     # planted wrong profile: quintic step
        return sig.of(x ** 3 * (10 - 15 * x + 6 * x * x), 30 * x * x * (1 - x) ** 2, 60 * x * (1 - x) * (1 - 2 * x))

    def extra(s, r, z):
        """film functions and the lift at points: list of (ur, uf, uz) with first derivatives; also the weight and the gap sum"""
        g, m = s.g, s.m
        R, Z = coords(r, z)
        wb, wc = g.walls(R, Z)
        G = wb + wc
        sig = wc / G                                                  # share of the ball: 1 on it, 0 on the cavity
        w = wb * sig
        zero = J(0 * r, 0 * r, 0 * r)
        out = []
        if s.lift == 'share':
            s1 = J(sig.v, sig.r, sig.z)
            out.append((zero, zero, s1) if m == 0 else (s1, -s1, zero))
            return out, w, G
        H = s.step(sig)
        if m == 0:
            psib = R * R * .5
            psi = H * psib - 2. * sig * sig * (1 - sig) * wb * (R * R * (1. / g.a))   # grad(wb) . grad(psib) = r^2 / a
            iR = R.inv()
            out.append((-(psi.dz() * J(iR.v, iR.r, iR.z)), zero, psi.dr() * J(iR.v, iR.r, iR.z)))
            return out, w, G
        Hr, Hz = H.dr(), H.dz()
        if s.nchi:
            rho = (R * R + (Z - g.zc) * (Z - g.zc)).sqrt()
            t = (Z - g.zc) / rho
            tv = np.clip(t.v, -1., 1.)
            B0, B1, B2 = s.spl(tv), s.spl1(tv), s.spl2(tv)
            R1 = J(R.v, R.r, R.z)
            for j in range(s.nchi):
                Y = t.of(B0[:, j], B1[:, j], B2[:, j])
                if s.ext == 'normal':                                 # the scalar is constant along the ball's normals
                    Y = Y / rho
                Yr, Yz, Y1 = Y.dr(), Y.dz(), J(Y.v, Y.r, Y.z)
                out.append((-(Hz * Y1), Hz * (Y1 + R1 * Yr) - Hr * R1 * Yz, Hr * Y1))
        ab = ((Z - g.zc) * (-.5), (Z - g.zc) * (-.5), R * .5)         # half of e_x cross (x - centre)
        fC = sig * sig * (1 - sig) * (1 - sig) * G
        if s.nsh:
            out.append(curlmode(fC * ab[0], fC * ab[1], fC * ab[2], R))
        Hl = H if s.shear != 'fixed' else H + fC * (-4. / g.a)
        out.append(curlmode(Hl * ab[0], Hl * ab[1], Hl * ab[2], R))
        return out, w, G

    def assemble(s):
        g, h, m, nc = s.g, s.h, s.m, s.ncomp
        nL = nc * s.nn
        ne = s.ne
        I, Jx, V = [], [], []
        KLE = np.zeros((nL, ne))
        KEE = np.zeros((ne, ne))
        bI, bJ, bV, BE = [], [], [], []
        nrow = 0
        ang = 2 * np.pi if m == 0 else np.pi
        nw = (2 * s.nz + 1)
        for i in range(s.nr):
            for j in range(s.nz):
                r0, z0 = i * h, s.z0 + j * h
                P = cellpoints(g, r0, z0, h)
                if P is None:
                    continue
                r, z, wt, piece = P.T
                wt = wt * ang
                ex, w, G = s.extra(r, z)
                xi, ze = (r - r0) / h, (z - z0) / h
                l = lambda x: (np.stack([(1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)]), np.stack([4 * x - 3, 4 - 8 * x, 4 * x - 1]) / h)
                (la, da), (lb, db) = l(xi), l(ze)
                cols, divs, ids = [], [], []
                zero = J(0 * r, 0 * r, 0 * r)
                if s.lattice:
                    for a in range(3):
                        for b in range(3):
                            N = J(la[a] * lb[b], da[a] * lb[b], la[a] * db[b])
                            f = J(w.v, w.r, w.z) * N
                            node = (2 * i + a) * nw + 2 * j + b
                            fh = f * .5
                            if m == 0:
                                trip = [(f, zero, zero), (zero, zero, f)]
                            else:
                                trip = [(fh, fh, zero), (fh, -fh, zero), (zero, zero, f)]
                            for c, tr in enumerate(trip):
                                S, d = strain(*tr, r, m)
                                cols.append(S)
                                divs.append(d)
                                ids.append(c * s.nn + node)
                nl = len(ids)
                for tr in ex:
                    S, d = strain(*tr, r, m)
                    cols.append(S)
                    divs.append(d)
                A = np.stack(cols, -1) * np.sqrt(2 * wt)[None, :, None]   # (6, points, functions)
                A = A.reshape(-1, A.shape[-1])
                K = A.T @ A
                D = np.stack(divs, -1)
                if nl:
                    ids = np.array(ids)
                    I.append(np.repeat(ids, nl))
                    Jx.append(np.tile(ids, nl))
                    V.append(K[:nl, :nl].ravel())
                    KLE[ids] += K[:nl, nl:]
                KEE += K[nl:, nl:]
                rc, zc = r0 + .5 * h, z0 + .5 * h
                for pc in np.unique(piece):
                    msk = piece == pc
                    qs = [np.ones(msk.sum()), (r[msk] - rc) / h, (z[msk] - zc) / h]
                    wq = []
                    if s.rows in ('plain', 'both'):
                        wq.append(np.ones(msk.sum()))
                    if s.rows in ('w', 'both'):
                        rho = 1. / G.v[msk] ** 2
                        wq.append(rho / rho.max())
                    for wr in wq:
                        for q in qs:
                            row = (q * wr * wt[msk]) @ D[msk]
                            sc = np.linalg.norm(row[:nl]) if nl else 1.
                            if sc == 0:
                                continue
                            if nl:
                                bI.append(np.full(nl, nrow))
                                bJ.append(ids)
                                bV.append(row[:nl] / sc)
                            BE.append(row[nl:] / sc)
                            nrow += 1
        s.KEE = KEE
        if not s.lattice:
            return
        K = sp.coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(Jx))), shape=(nL, nL)).tocsr()
        act = np.where(K.diagonal() > 0)[0]
        # regularity on the axis: mode 0: ur = 0; mode 1: ur + uf = 0 and uz = 0
        axis = np.arange(nw)
        drop = set(axis) if m == 0 else set(axis) | set(2 * s.nn + axis)
        act = act[~np.isin(act, np.array(sorted(drop)))]
        s.K = K[act][:, act].tocsc()
        s.KLE = KLE[act]
        B = sp.coo_matrix((np.concatenate(bV), (np.concatenate(bI), np.concatenate(bJ))), shape=(nrow, nL)).tocsr()
        s.B = B[:, act].tocsc()
        s.BE = np.array(BE)
        s.nact, s.nrow = len(act), nrow

    def solve(s):
        s.assemble()
        ne = s.ne
        info = {}
        if s.lattice:
            n, nr = s.nact, s.nrow
            eps = 1e-9 / s.K.diagonal().mean()
            A0 = sp.bmat([[s.K, s.B.T], [s.B, None]]).tocsc()
            Ae = (A0 - sp.diags(np.concatenate([np.zeros(n), np.full(nr, eps)]))).tocsc()
            lu = spl.splu(Ae)
            C = np.vstack([s.KLE, s.BE])
            Zs = lu.solve(C)
            res0 = np.abs(A0 @ Zs - C).max()
            its = 0
            for its in range(1, 31):
                Rr = C - A0 @ Zs
                rn = np.abs(Rr).max()
                if rn < 1e-11 * max(np.abs(C).max(), 1.):
                    break
                Zs = Zs + lu.solve(Rr)
            info.update(n=int(n), rows=int(nr), refine=its, res=float(np.abs(C - A0 @ Zs).max() / max(np.abs(C).max(), 1.)), res0=float(res0),
                        lam=float(np.abs(Zs[n:, -1]).max()) if nr else 0.)
            T = s.KEE - C.T @ Zs
            T = .5 * (T + T.T)
        else:
            T = s.KEE
        if ne > 1:
            Tee, TeL = T[:-1, :-1], T[:-1, -1]
            d = np.sqrt(np.abs(np.diag(Tee))) + 1e-300
            e = np.linalg.lstsq(Tee / d[:, None] / d[None, :], -TeL / d, rcond=1e-13)[0] / d
            Rv = T[-1, -1] + TeL @ e
            ev = np.linalg.eigvalsh(Tee / d[:, None] / d[None, :])
            info.update(emin=float(ev[0]), emax=float(ev[-1]), shear=float(e[s.nchi]) if s.nsh else None, nchi=int(s.nchi))
        else:
            Rv = T[-1, -1]
        info.update(R=float(Rv), lift_alone=float(s.KEE[-1, -1]))
        return info


def run(gap, h, m, arm, zs=0.37, **kw):
    cfg = dict(P=dict(lift='share', rows='plain'), PW=dict(lift='share', rows='w'), L=dict(lift='film', rows='plain'),
               LW=dict(lift='film', rows='w'), LB=dict(lift='film', rows='both'), LA=dict(lift='film', lattice=False),
               Ln=dict(lift='film', rows='w', chi=False), LnP=dict(lift='film', rows='plain', chi=False),
               LWf=dict(lift='film', rows='w', shear='fixed'), LW3=dict(lift='film', rows='w', deg=3),
               XW=dict(lift='film', rows='w', blend='quintic'), XA=dict(lift='film', lattice=False, blend='quintic'),
               LAr=dict(lift='film', lattice=False, ext='radial'), LWr=dict(lift='film', rows='w', ext='radial'),
               LWx=dict(lift='film', rows='w', shear='none'), LAx=dict(lift='film', lattice=False, shear='none'),
               LAn=dict(lift='film', lattice=False, chi=False), LAf=dict(lift='film', lattice=False, shear='fixed'))[arm]
    cfg.update(kw)
    p = Problem(gap, h, m, zs=zs, **cfg)
    out = p.solve()
    out.update(gap=gap, h=h, m=m, arm=arm, zs=zs)
    return out


if __name__ == '__main__':
    # film3.py out.jsonl geo gaps hs modes arms [shifts]
    out, geo, gaps, hs, ms, arms = sys.argv[1:7]
    zss = sys.argv[7].split(',') if len(sys.argv) > 7 else ['0.37']
    with open(out, 'a') as f:
        for zs in zss:
            for gp in gaps.split(','):
                for h in hs.split(','):
                    for m in ms.split(','):
                        for arm in arms.split(','):
                            try:
                                o = run(float(gp), float(h), int(m), arm, zs=float(zs), geo=geo)
                            except Exception as e:
                                o = dict(gap=float(gp), h=float(h), m=int(m), arm=arm, zs=float(zs), error=repr(e))
                            o['geo'] = geo
                            f.write(json.dumps(o) + '\n')
                            f.flush()
                            print(json.dumps(o), flush=True)
