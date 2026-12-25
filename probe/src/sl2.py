"""(second file: adds a flat-faced body with round ends.) 2-D steady Stokes model: cylinder above a plane wall in a closed box, cut lattice of Q2 cells.
Velocity = lift + w_hat * (lattice Q2 function); three divergence rows (1, x, y) a cell; direct solve.
Lifts compared: 'C' shares times body velocity; 'T' curl of a cubic Hermite blend of the rigid stream function;
'T0' the same without the slope term; 'Q' quintic step instead of the cubic; 'L' = T's lift alone.
Units: coarse cell h0 = 1, viscosity 1, energy 2 |eps|^2.
"""
import sys, json, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl


# ---------------------------------------------------------------- second-order jets in two variables
class J:
    __slots__ = ('v', 'g', 'h')

    def __init__(s, v, g, h): s.v, s.g, s.h = v, g, h          # v (n), g (n,2), h (n,3) = xx, xy, yy

    @staticmethod
    def const(c, n): return J(np.full(n, float(c)), np.zeros((n, 2)), np.zeros((n, 3)))

    @staticmethod
    def var(x, k):
        g = np.zeros((len(x), 2)); g[:, k] = 1; return J(x.copy(), g, np.zeros((len(x), 3)))

    def _c(s, o): return o if isinstance(o, J) else J.const(o, len(s.v))

    def __add__(s, o): o = s._c(o); return J(s.v + o.v, s.g + o.g, s.h + o.h)
    __radd__ = __add__

    def __neg__(s): return J(-s.v, -s.g, -s.h)

    def __sub__(s, o): return s + (-s._c(o))

    def __rsub__(s, o): return s._c(o) - s

    def __mul__(s, o):
        if not isinstance(o, J): return J(s.v * o, s.g * o, s.h * o)
        a, b = s, o; h = a.v[:, None] * b.h + b.v[:, None] * a.h
        h[:, 0] += 2 * a.g[:, 0] * b.g[:, 0]; h[:, 1] += a.g[:, 0] * b.g[:, 1] + a.g[:, 1] * b.g[:, 0]; h[:, 2] += 2 * a.g[:, 1] * b.g[:, 1]
        return J(a.v * b.v, a.v[:, None] * b.g + b.v[:, None] * a.g, h)
    __rmul__ = __mul__

    def fn(s, f, f1, f2):
        h = f1[:, None] * s.h
        h[:, 0] += f2 * s.g[:, 0] ** 2; h[:, 1] += f2 * s.g[:, 0] * s.g[:, 1]; h[:, 2] += f2 * s.g[:, 1] ** 2
        return J(f, f1[:, None] * s.g, h)

    def inv(s): return s.fn(1 / s.v, -1 / s.v ** 2, 2 / s.v ** 3)

    def sqrt(s): r = np.sqrt(s.v); return s.fn(r, .5 / r, -.25 / r ** 3)

    def __truediv__(s, o): return s * o.inv() if isinstance(o, J) else s * (1.0 / o)

    @staticmethod
    def where(m, a, b): return J(np.where(m, a.v, b.v), np.where(m[:, None], a.g, b.g), np.where(m[:, None], a.h, b.h))


# ---------------------------------------------------------------- geometry and fields
class Geo:
    def __init__(g, gap, R=4.0, Lx=24.0, Ly=20.0, xc=11.3):
        g.R, g.Lx, g.Ly, g.xc, g.yc, g.gap = R, Lx, Ly, xc, R + gap, gap
        g.grade, g.sides, g.half = [xc], [xc - R, xc + R], R

    def chord(g, x):
        """half height of the body at x, or None outside it"""
        return np.sqrt(g.R ** 2 - (x - g.xc) ** 2) if abs(x - g.xc) < g.R else None

    def dist(g, X, Y):
        """distance to the body and the vector d grad d, as jets"""
        dx, dy = X - g.xc, Y - g.yc; r = (dx * dx + dy * dy).sqrt(); q = 1 - g.R * r.inv(); return r - g.R, q * dx, q * dy

    def fields(g, x, y, h, lifts):
        """w_hat (value, gradient); for each lift kind and each of the motions x, y (and the flux constant for stream lifts):
        strain vector (n,3) and divergence (n)."""
        n = len(x); X, Y = J.var(x, 0), J.var(y, 1); dx, dy = X - g.xc, Y - g.yc
        dc, vx, vy = g.dist(X, Y); a = dc.inv()
        b = Y.inv() + (g.Ly - Y).inv() + X.inv() + (g.Lx - X).inv(); S = a + b; sig = a / S
        wh = (1 + h * S).inv()
        out = {}
        r2 = np.sqrt(.5)
        for kind in lifts:
            if kind == 'C':
                L = []
                for U in ((1., 0.), (0., 1.)):
                    u1x, u1y, u2x, u2y = U[0] * sig.g[:, 0], U[0] * sig.g[:, 1], U[1] * sig.g[:, 0], U[1] * sig.g[:, 1]
                    L.append((np.stack([u1x, u2y, (u1y + u2x) * r2], 1), u1x + u2y))
                out[kind] = L; continue
            t = sig.v
            if kind == 'Q': Hs = sig.fn(6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3, 30 * t ** 4 - 60 * t ** 3 + 30 * t ** 2, 120 * t ** 3 - 180 * t ** 2 + 60 * t)
            else: Hs = sig.fn(3 * t ** 2 - 2 * t ** 3, 6 * t - 6 * t ** 2, 6 - 12 * t)
            sl = sig * sig * (1 - sig) * 2.0
            L = []
            for P, m in ((dy, vy), (-dx, -vx), (J.const(1, n), None)):
                psi = Hs * P
                if m is not None and kind != 'T0': psi = psi - sl * m
                hxx, hxy, hyy = psi.h[:, 0], psi.h[:, 1], psi.h[:, 2]
                L.append((np.stack([hxy, -hxy, (hyy - hxx) * r2], 1), np.zeros(n)))
            out[kind] = L
        return wh.v, wh.g, out


class Stadium(Geo):
    """flat-faced body with round ends: all points within r of a segment of half length a; its flat face is at height gap"""
    def __init__(g, gap, r=1.0, a=4.0, Lx=24.0, Ly=20.0, xc=11.3):
        g.R, g.a, g.Lx, g.Ly, g.xc, g.yc, g.gap = r, a, Lx, Ly, xc, r + gap, gap
        g.grade, g.sides, g.half = [xc - a, xc + a], [xc - a - r, xc + a + r], a + r

    def chord(g, x):
        t = abs(x - g.xc)
        if t <= g.a: return g.R
        return np.sqrt(g.R ** 2 - (t - g.a) ** 2) if t < g.a + g.R else None

    def dist(g, X, Y):
        dy = Y - g.yc; out = None
        sg = J(np.sign(dy.v), np.zeros((len(dy.v), 2)), np.zeros((len(dy.v), 3))); mid = (dy * sg - g.R, X * 0.0, dy - sg * g.R)
        res = []
        for c in (g.xc - g.a, g.xc + g.a):
            dx = X - c; r = (dx * dx + dy * dy).sqrt(); q = 1 - g.R * r.inv(); res.append((r - g.R, q * dx, q * dy))
        mL, mR = X.v < g.xc - g.a, X.v > g.xc + g.a
        return tuple(J.where(mL, res[0][k], J.where(mR, res[1][k], mid[k])) for k in range(3))


def reynolds(geo, n=400000):
    """1-D Reynolds squeeze force of the body's lower face: integral of 12 x^2 / gap(x)^3"""
    x = (np.arange(n) + .5) / n * geo.half; t = np.maximum(x - getattr(geo, 'a', 0.0), 0.0)
    gp = geo.gap + geo.R - np.sqrt(geo.R ** 2 - t ** 2); return 2 * np.sum(12 * x ** 2 / gp ** 3) * geo.half / n


def gauss(n):
    t, w = np.polynomial.legendre.leggauss(n); return .5 * (t + 1), .5 * w


def quad(g, h, ox, oy, nx=6, ny=8, K=16):
    """points and weights in the fluid, with the cell index of each; panels in x graded towards the throat and the cylinder's sides."""
    i0 = int(np.floor((0 - ox) / h)); ncx = int(np.ceil((g.Lx - ox) / h)) - i0; j0 = int(np.floor((0 - oy) / h)); ncy = int(np.ceil((g.Ly - oy) / h)) - j0
    x0, y0 = ox + i0 * h, oy + j0 * h
    bx = [x0 + i * h for i in range(ncx + 1)] + [0., g.Lx] + list(g.sides) + list(g.grade)
    for k in range(K + 1):
        d = 2.0 ** -k
        for c in g.grade: bx += [c - d, c + d]
        if k <= 12:
            for c in g.sides: bx += [c - d, c + d]
    bx = np.unique(np.clip(bx, 0, g.Lx)); bx = bx[np.r_[True, np.diff(bx) > 1e-13]]
    tx, wx = gauss(nx); ty, wy = gauss(ny)
    ylat = [y0 + j * h for j in range(ncy + 1)]
    ygr = [g.yc + s * 2.0 ** -k for k in range(13) for s in (-1, 1)] + [g.yc]
    PX, PY, PW = [], [], []
    for A, B in zip(bx[:-1], bx[1:]):
        xs = A + (B - A) * tx; ws = (B - A) * wx
        side = min(abs(.5 * (A + B) - c) for c in g.sides) < 1.0
        yb = np.unique(np.clip(ylat + (ygr if side else []), 0, g.Ly))
        for xq, wq in zip(xs, ws):
            cuts = list(yb)
            s = g.chord(xq)
            if s is not None:
                lo, hi = g.yc - s, g.yc + s
                cuts = [c for c in cuts if c < lo] + [lo] + [None] + [hi] + [c for c in cuts if c > hi]
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                if c0 is None or c1 is None or c1 - c0 < 1e-12: continue
                PX.append(np.full(ny, xq)); PY.append(c0 + (c1 - c0) * ty); PW.append(wq * (c1 - c0) * wy)
    x, y, w = np.concatenate(PX), np.concatenate(PY), np.concatenate(PW)
    ci = np.clip(np.floor((x - x0) / h).astype(int), 0, ncx - 1); cj = np.clip(np.floor((y - y0) / h).astype(int), 0, ncy - 1)
    return x, y, w, ci, cj, (x0, y0, ncx, ncy)


def l1(t): return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], 1), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], 1)


def assemble(g, h, ox, oy, lifts, chunk=40000, **kw):
    x, y, w, ci, cj, (x0, y0, ncx, ncy) = quad(g, h, ox, oy, **kw)
    N = len(x); nn = (2 * ncx + 1) * (2 * ncy + 1); nd = 2 * nn; nc = ncx * ncy
    K = sp.csr_matrix((nd, nd)); B = sp.csr_matrix((3 * nc, nd))
    names = [(k, m) for k in lifts for m in range(2 if k == 'C' else 3)]
    KL = np.zeros((nd, len(names))); BL = np.zeros((3 * nc, len(names))); A = np.zeros((len(names), len(names)))
    r2 = np.sqrt(.5)
    for s in range(0, N, chunk):
        sl = slice(s, min(N, s + chunk)); xs, ys, ws, i, j = x[sl], y[sl], w[sl], ci[sl], cj[sl]; n = len(xs)
        wh, dwh, L = g.fields(xs, ys, h, lifts)
        fx, dfx = l1((xs - x0) / h - i); fy, dfy = l1((ys - y0) / h - j)
        phi = (fx[:, :, None] * fy[:, None, :]).reshape(n, 9)
        px = (dfx[:, :, None] * fy[:, None, :]).reshape(n, 9) / h; py = (fx[:, :, None] * dfy[:, None, :]).reshape(n, 9) / h
        Fx = phi * dwh[:, 0:1] + wh[:, None] * px; Fy = phi * dwh[:, 1:2] + wh[:, None] * py              # gradient of w_hat phi
        node = ((2 * i[:, None, None] + np.arange(3)[None, :, None]) * (2 * ncy + 1) + 2 * j[:, None, None] + np.arange(3)[None, None, :]).reshape(n, 9)
        sw = np.sqrt(2 * ws)[:, None]; pt = np.arange(n)[:, None] * np.ones((1, 9), int); z = np.zeros_like(Fx)
        # strain rows (3 a point): component 1 then component 2
        rows = np.concatenate([3 * pt, 3 * pt + 2, 3 * pt + 1, 3 * pt + 2], None)
        cols = np.concatenate([2 * node, 2 * node, 2 * node + 1, 2 * node + 1], None)
        vals = np.concatenate([Fx * sw, Fy * sw * r2, Fy * sw, Fx * sw * r2], None)
        E = sp.csr_matrix((vals, (rows, cols)), shape=(3 * n, nd))
        K = K + (E.T @ E)
        Dv = sp.csr_matrix((np.concatenate([Fx * ws[:, None], Fy * ws[:, None]], None), (np.concatenate([pt, pt], None), np.concatenate([2 * node, 2 * node + 1], None))), shape=(n, nd))
        cell = i * ncy + j; tst = np.stack([np.ones(n), (xs - x0) / h - i - .5, (ys - y0) / h - j - .5], 1)
        Rm = sp.csr_matrix((tst.ravel(), (np.repeat(np.arange(n), 3), (3 * cell[:, None] + np.arange(3)).ravel())), shape=(n, 3 * nc))
        B = B + (Rm.T @ Dv)
        eL = np.stack([(L[k][m][0] * sw).ravel() for k, m in names], 1); dL = np.stack([L[k][m][1] * ws for k, m in names], 1)
        KL += E.T @ eL; BL += Rm.T @ dL; A += eL.T @ eL
    return dict(K=K.tocsr(), B=B.tocsr(), KL=KL, BL=BL, A=A, names=names, npts=N, area=w.sum(), ncell=nc)


def solve(S, kind, lattice=True, delta=1e-12, cfree=True):
    """returns the 2 x 2 force matrix (motions x, y), the flux constants, and diagnostics"""
    names = S['names']; ix = [names.index((kind, m)) for m in range(2)]; A = S['A']
    stream = kind != 'C'; i3 = names.index((kind, 2)) if stream else None
    if not lattice:
        F = A[np.ix_(ix, ix)].copy(); c = np.zeros(2)
        if cfree:
            c = -A[i3, ix] / A[i3, i3]; F += np.outer(A[ix, i3], c)
        return F, c, {}
    K, B = S['K'], S['B']; dg = K.diagonal(); act = np.where(dg > 1e-20 * dg.max())[0]; D = sp.diags(1 / np.sqrt(dg[act]))
    Ks = D @ K[act][:, act] @ D; Bs = B[:, act] @ D
    rn = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel()); ra = np.where(rn > 1e-13 * rn.max())[0]; Dr = sp.diags(1 / rn[ra]); Bs = Dr @ Bs[ra]
    n, m = len(act), len(ra)
    kl = D @ S['KL'][act]; bl = Dr @ S['BL'][ra]
    use_c = stream and cfree
    if use_c:
        sc = 1 / np.sqrt(A[i3, i3]); col = sp.csr_matrix((kl[:, i3] * sc)[:, None])
        M = sp.bmat([[Ks, col, Bs.T], [col.T, sp.csr_matrix([[1.0]]), None], [Bs, None, -delta * sp.identity(m)]], format='csc')
    else:
        M = sp.bmat([[Ks, Bs.T], [Bs, -delta * sp.identity(m)]], format='csc')
    lu = spl.splu(M)
    F = np.zeros((2, 2)); cs = np.zeros(2); res = 0.0
    for q, iu in enumerate(ix):
        rhs = np.concatenate([-kl[:, iu], [-A[i3, iu] * sc] if use_c else [], -bl[:, iu]])
        z = lu.solve(rhs); res = max(res, np.abs(M @ z - rhs).max() / max(1e-300, np.abs(rhs).max()))
        s = z[:n]; c = z[n] * sc if use_c else 0.0; p = z[-m:]; cs[q] = c
        for q2, iv in enumerate(ix):
            F[q2, q] = A[iv, iu] + (c * A[iv, i3] if use_c else 0) + kl[:, iv] @ s + p @ bl[:, iv]
    return F, cs, dict(n=n, m=m, res=res, dropped=int(len(dg) - n))


def exact(gap, R=4.0):
    al = np.arccosh(1 + gap / R); return 4 * np.pi / al, 4 * np.pi / (al - np.tanh(al))       # slide, squeeze


def hm(t):
    """cubic Hermite on [0,1]: value0, slope0, value1, slope1; values, first and second derivatives"""
    return (np.stack([1 - 3 * t ** 2 + 2 * t ** 3, t - 2 * t ** 2 + t ** 3, 3 * t ** 2 - 2 * t ** 3, t ** 3 - t ** 2], 1),
            np.stack([-6 * t + 6 * t ** 2, 1 - 4 * t + 3 * t ** 2, 6 * t - 6 * t ** 2, 3 * t ** 2 - 2 * t], 1),
            np.stack([-6 + 12 * t, -4 + 6 * t, 6 - 12 * t, 6 * t - 2], 1))


def assemble_stream(g, h, ox, oy, lifts, chunk=40000, wpow=2, **kw):
    """psi = lift + w_hat^wpow chi, chi bicubic Hermite on the lattice. Strain of curl psi from the Hessian of psi."""
    x, y, w, ci, cj, (x0, y0, ncx, ncy) = quad(g, h, ox, oy, **kw)
    N = len(x); nd = 4 * (ncx + 1) * (ncy + 1)
    K = sp.csr_matrix((nd, nd)); names = [(k, m) for k in lifts for m in range(3)]
    KL = np.zeros((nd, len(names))); A = np.zeros((len(names), len(names))); r2 = np.sqrt(.5)
    sc = np.array([1., h, 1., h])
    for s in range(0, N, chunk):
        sl = slice(s, min(N, s + chunk)); xs, ys, ws, i, j = x[sl], y[sl], w[sl], ci[sl], cj[sl]; n = len(xs)
        X, Y = J.var(xs, 0), J.var(ys, 1); dc, _, _ = g.dist(X, Y)
        S = dc.inv() + Y.inv() + (g.Ly - Y).inv() + X.inv() + (g.Lx - X).inv(); W = (1 + h * S).inv()
        Wp = W
        for _ in range(wpow - 1): Wp = Wp * W
        _, _, L = g.fields(xs, ys, h, lifts)
        ax, a1x, a2x = hm((xs - x0) / h - i); ay, a1y, a2y = hm((ys - y0) / h - j)
        ax, a1x, a2x = ax * sc, a1x * sc / h, a2x * sc / h ** 2; ay, a1y, a2y = ay * sc, a1y * sc / h, a2y * sc / h ** 2
        T = lambda p, q: (p[:, :, None] * q[:, None, :]).reshape(n, 16)
        f, fx, fy, fxx, fxy, fyy = T(ax, ay), T(a1x, ay), T(ax, a1y), T(a2x, ay), T(a1x, a1y), T(ax, a2y)
        v, gx, gy, hxx, hxy, hyy = Wp.v[:, None], Wp.g[:, 0:1], Wp.g[:, 1:2], Wp.h[:, 0:1], Wp.h[:, 1:2], Wp.h[:, 2:3]
        Pxx = v * fxx + 2 * gx * fx + hxx * f; Pxy = v * fxy + gx * fy + gy * fx + hxy * f; Pyy = v * fyy + 2 * gy * fy + hyy * f
        a = np.arange(4); vert = ((i[:, None, None] + a[None, :, None] // 2) * (ncy + 1) + j[:, None, None] + a[None, None, :] // 2)
        dof = (4 * vert + (a[None, :, None] % 2) + 2 * (a[None, None, :] % 2)).reshape(n, 16)
        sw = np.sqrt(2 * ws)[:, None]; pt = np.arange(n)[:, None] * np.ones((1, 16), int)
        rows = np.concatenate([3 * pt, 3 * pt + 1, 3 * pt + 2], None); cols = np.concatenate([dof, dof, dof], None)
        vals = np.concatenate([Pxy * sw, -Pxy * sw, (Pyy - Pxx) * sw * r2], None)
        E = sp.csr_matrix((vals, (rows, cols)), shape=(3 * n, nd)); K = K + (E.T @ E)
        eL = np.stack([(L[k][m][0] * sw).ravel() for k, m in names], 1); KL += E.T @ eL; A += eL.T @ eL
    return dict(K=K.tocsr(), KL=KL, A=A, names=names, npts=N, area=w.sum())


def solve_stream(S, kind, cfree=True):
    names = S['names']; ix = [names.index((kind, m)) for m in range(2)]; i3 = names.index((kind, 2)); A = S['A']
    K = S['K']; dg = K.diagonal(); act = np.where(dg > 1e-20 * dg.max())[0]; D = sp.diags(1 / np.sqrt(dg[act]))
    Ks = (D @ K[act][:, act] @ D).tocsc(); kl = D @ S['KL'][act]; n = len(act)
    sc = 1 / np.sqrt(A[i3, i3]); col = sp.csr_matrix((kl[:, i3] * sc)[:, None])
    M = sp.bmat([[Ks, col], [col.T, sp.csr_matrix([[1.0]])]], format='csc') if cfree else Ks
    lu = spl.splu(M); F = np.zeros((2, 2)); cs = np.zeros(2); res = 0.0
    for q, iu in enumerate(ix):
        rhs = np.concatenate([-kl[:, iu], [-A[i3, iu] * sc] if cfree else []]); z = lu.solve(rhs)
        res = max(res, np.abs(M @ z - rhs).max() / np.abs(rhs).max()); c = z[n] * sc if cfree else 0.0; cs[q] = c
        for q2, iv in enumerate(ix): F[q2, q] = A[iv, iu] + c * A[iv, i3] + kl[:, iv] @ z[:n]
    return F, cs, dict(n=n, m=0, res=res, dropped=int(len(dg) - n))


def run(gap, lev, arms, ox=0.37, oy=0.23, **kw):
    """lattice origin fixed in space at (ox, oy - 1): vertices of finer levels contain the coarser ones"""
    h = 2.0 ** -lev; shape = kw.pop('shape', 0)
    g = Stadium(gap, xc=kw.pop('xc', 11.3)) if shape else Geo(gap, R=kw.pop('R', 4.0), xc=kw.pop('xc', 11.3)); t0 = time.time(); out = []
    ex = (float('nan'), reynolds(g)) if shape else exact(gap, g.R)
    BK = {'B': 'T', 'B0': 'T0', 'BQ': 'Q'}
    rk = sorted({('T' if a == 'L' else a) for a in arms if a not in BK}); bk = sorted({BK[a] for a in arms if a in BK})
    wpow = kw.pop('wpow', 2)
    S = assemble(g, h, ox, oy - 1, rk, **kw) if rk else None
    SB = assemble_stream(g, h, ox, oy - 1, bk, wpow=wpow, **kw) if bk else None
    for a in arms:
        if a in BK: F, c, d = solve_stream(SB, BK[a])
        else: F, c, d = solve(S, 'T' if a == 'L' else a, lattice=(a != 'L'))
        out.append(dict(arm=a, shape=shape, xc=g.xc, R=g.R, gap=gap, lev=lev, ox=ox, oy=oy, Fslide=F[0, 0], Fsq=F[1, 1], Fxy=F[0, 1], Fyx=F[1, 0], c_slide=c[0], c_sq=c[1],
                        ex_slide=ex[0], ex_sq=ex[1], npts=(S or SB)['npts'], area=(S or SB)['area'], secs=time.time() - t0, **d))
    return out


if __name__ == '__main__':
    gap, lev = float(sys.argv[1]), int(sys.argv[2]); arms = sys.argv[3].split(','); o = sys.argv[4]
    kw = {}
    for a in sys.argv[5:]:
        k, v = a.split('='); kw[k] = float(v) if k in ('ox', 'oy', 'xc', 'R') else int(v)
    with open(o, 'a') as f:
        for r in run(gap, lev, arms, **kw): f.write(json.dumps(r) + '\n'); print(json.dumps(r))
