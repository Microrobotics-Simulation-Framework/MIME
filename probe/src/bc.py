"""2-D unsteady Stokes with a volume-change law on each row.
A fixed convex polygon of fluid (no-slip walls), a lattice of Q2 cells
times one wall weight that slides through it.  Rows 1, x, y on each
cell's piece.  Own-box writing with exact rational change of basis for
functions that live in one cell only.  Dense algebra."""
import numpy as np
from fractions import Fraction as Fr

GN = 9
_gx, _gw = np.polynomial.legendre.leggauss(GN)
_gx = (_gx + 1) / 2
_gw = _gw / 2
_U, _V = np.meshgrid(_gx, _gx, indexing="ij")
_WU = np.outer(_gw, _gw) * _U
_U = _U.ravel(); _V = _V.ravel(); _WU = _WU.ravel()


def clip_half(poly, n, c):
    if len(poly) == 0:
        return poly
    d = poly @ n + c
    out = []
    k = len(poly)
    for i in range(k):
        j = (i + 1) % k
        if d[i] >= 0:
            out.append(poly[i])
        if (d[i] >= 0) != (d[j] >= 0):
            t = d[i] / (d[i] - d[j])
            out.append(poly[i] + t * (poly[j] - poly[i]))
    return np.array(out).reshape(-1, 2)


def clip_axis(poly, ax, c, sgn):
    if len(poly) == 0:
        return poly
    d = sgn * (poly[:, ax] - c)
    out = []
    k = len(poly)
    for i in range(k):
        j = (i + 1) % k
        if d[i] >= 0:
            out.append(poly[i])
        if (d[i] >= 0) != (d[j] >= 0):
            t = d[i] / (d[i] - d[j])
            p = poly[i] + t * (poly[j] - poly[i])
            p[ax] = c
            out.append(p)
    return np.array(out).reshape(-1, 2)


def area(poly):
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]; y = poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


class Domain:
    def __init__(self, H, alpha=0.35):
        t = np.array([np.cos(alpha), np.sin(alpha)])
        n = np.array([-np.sin(alpha), np.cos(alpha)])
        P = [-0.31 * t, 0.37 * t, 0.42 * t + 0.62 * n, -0.34 * t + 0.55 * n]
        self.P = np.array(P)
        self.H = H
        self.edges = []
        for e in range(4):
            a = self.P[e]; b = self.P[(e + 1) % 4]
            d = (b - a) / np.linalg.norm(b - a)
            ne = np.array([-d[1], d[0]])
            ce = -float(ne @ a)
            if e == 0:
                ne = n; ce = 0.0
            self.edges.append((ne, ce))
        zs = [(self.P.copy(), ())]
        for e, (ne, ce) in enumerate(self.edges):
            new = []
            for poly, fl in zs:
                near = clip_half(poly, -ne, H - ce)
                far = clip_half(poly, ne, ce - H)
                if area(near) > 0:
                    new.append((near, fl + (e,)))
                if area(far) > 0:
                    new.append((far, fl))
            zs = new
        self.zones = zs

    def weight(self, pts, near):
        w = np.ones(len(pts)); gw = np.zeros((len(pts), 2))
        for e in near:
            ne, ce = self.edges[e]
            tt = (pts @ ne + ce) / self.H
            s = tt * (2 - tt); ds = (2 - 2 * tt) / self.H
            gw = gw * s[:, None] + (w * ds)[:, None] * ne[None, :]
            w = w * s
        return w, gw


def quad(dom, pieces):
    """points, weights, wall weight and its gradient over (poly, near) pieces"""
    X = []; W = []; ww = []; gg = []
    for poly, near in pieces:
        a = poly[0]
        for k in range(1, len(poly) - 1):
            b = poly[k]; c = poly[k + 1]
            det = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if det == 0:
                continue
            pts = a[None, :] + _U[:, None] * (b - a)[None, :] + (_U * _V)[:, None] * (c - b)[None, :]
            w, gw = dom.weight(pts, near)
            X.append(pts); W.append(abs(det) * _WU); ww.append(w); gg.append(gw)
    if not X:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros((0, 2))
    return np.vstack(X), np.concatenate(W), np.concatenate(ww), np.vstack(gg)


def force_f(p):
    x = p[:, 0]; y = p[:, 1]
    return np.stack([-(y - 0.25) * (1 + x), (x - 0.05) + 0.5 * y * y], 1)


def force_g(p):
    x = p[:, 0]; y = p[:, 1]
    return np.stack([y, x * x - 0.1], 1)


_L = [(Fr(1), Fr(-3), Fr(2)), (Fr(0), Fr(4), Fr(-4)), (Fr(0), Fr(-1), Fr(2))]


def axis_coef(lo, hi, a, b, h):
    """one axis: cell [lo,hi], box [a,b].  returns reflect flag, origin, scale,
    3x3 exact table: node (in true order) x power of t"""
    refl = (a - lo) > (hi - b)
    if not refl:
        xa = Fr(a - lo) / Fr(h)
    else:
        xa = Fr(hi - b) / Fr(h)
    be = Fr(b - a) / Fr(h)
    tab = []
    for (c0, c1, c2) in _L:
        tab.append((c0 + c1 * xa + c2 * xa * xa, be * (c1 + 2 * c2 * xa), be * be * c2))
    if refl:
        tab = tab[::-1]
    return refl, tab


def reduce_rows(rows):
    rows = [r[:] for r in rows]
    m = len(rows); used = []
    for k in range(m):
        best = None
        for r in range(k, m):
            for c in range(9):
                if c in used:
                    continue
                v = abs(rows[r][c])
                if best is None or v > best[0]:
                    best = (v, r, c)
        v, r, c = best
        if v == 0:
            raise RuntimeError("dependent own functions")
        rows[k], rows[r] = rows[r], rows[k]
        piv = rows[k][c]
        rows[k] = [x / piv for x in rows[k]]
        for r2 in range(m):
            if r2 != k and rows[r2][c] != 0:
                f = rows[r2][c]
                rows[r2] = [x - f * y for x, y in zip(rows[r2], rows[k])]
        used.append(c)
    return rows


class Cell:
    pass


class Pose:
    def __init__(self, dom, h, s, ownbox=True):
        self.dom = dom; self.h = h; self.s = np.array(s, float)
        lo = dom.P.min(0); hi = dom.P.max(0)
        i0 = int(np.floor((lo[0] - s[0]) / h)) - 1; i1 = int(np.ceil((hi[0] - s[0]) / h)) + 1
        j0 = int(np.floor((lo[1] - s[1]) / h)) - 1; j1 = int(np.ceil((hi[1] - s[1]) / h)) + 1
        self.cells = {}
        for i in range(i0, i1):
            for j in range(j0, j1):
                x0 = s[0] + i * h; x1 = s[0] + (i + 1) * h
                y0 = s[1] + j * h; y1 = s[1] + (j + 1) * h
                pcs = []
                for poly, near in dom.zones:
                    if poly[:, 0].max() < x0 or poly[:, 0].min() > x1 or poly[:, 1].max() < y0 or poly[:, 1].min() > y1:
                        continue
                    q = clip_axis(poly, 0, x0, 1.0); q = clip_axis(q, 0, x1, -1.0)
                    q = clip_axis(q, 1, y0, 1.0); q = clip_axis(q, 1, y1, -1.0)
                    if area(q) > 0:
                        pcs.append((q, near))
                if pcs:
                    c = Cell(); c.ij = (i, j); c.box0 = (x0, x1, y0, y1); c.pieces = pcs
                    c.area = sum(area(q) for q, _ in pcs)
                    self.cells[(i, j)] = c
        # nodes
        cnt = {}
        for (i, j) in self.cells:
            for b in range(3):
                for a in range(3):
                    key = (2 * i + a, 2 * j + b)
                    cnt[key] = cnt.get(key, 0) + 1
        self.node = {k: n for n, k in enumerate(sorted(cnt))}
        self.nn = len(self.node)
        self.clist = sorted(self.cells)
        self.nc = len(self.clist)
        for ci, key in enumerate(self.clist):
            c = self.cells[key]; c.idx = ci
            i, j = key
            c.nodes = [self.node[(2 * i + a, 2 * j + b)] for b in range(3) for a in range(3)]
            excl = [k for k, (a, b) in enumerate([(a, b) for b in range(3) for a in range(3)])
                    if cnt[(2 * i + a, 2 * j + b)] == 1]
            self._setup(c, excl if ownbox else [])
        self._assemble()

    def _setup(self, c, excl):
        h = self.h
        V = np.vstack([q for q, _ in c.pieces])
        xa, ya = V.min(0); xb, yb = V.max(0)
        x0, x1, y0, y1 = c.box0
        rx, tx = axis_coef(x0, x1, xa, xb, h)
        ry, ty = axis_coef(y0, y1, ya, yb, h)
        c.tmap = (rx, xb if rx else xa, (xb - xa), ry, yb if ry else ya, (yb - ya))
        Cm = [[tx[a][p] * ty[b][q] for q in range(3) for p in range(3)] for b in range(3) for a in range(3)]
        Pm = np.array([[float(v) for v in r] for r in Cm])
        if excl:
            red = reduce_rows([Cm[k] for k in excl])
            for k, r in zip(excl, red):
                Pm[k] = [float(v) for v in r]
                Pm[k] /= np.abs(Pm[k]).max()
        c.Pm = Pm
        pts, wts, w, gw = quad(self.dom, c.pieces)
        Phi, dPx, dPy, psi = self.evalcell(c, pts, w, gw, raw=True)
        G3 = (psi * wts[:, None]).T @ psi
        R = np.linalg.cholesky(G3)
        c.Rinv = np.linalg.inv(R)
        Q = psi @ c.Rinv.T
        c.A = (dPx * wts[:, None]).T @ dPx + (dPy * wts[:, None]).T @ dPy
        c.M = (Phi * wts[:, None]).T @ Phi
        c.Dx = (Q * wts[:, None]).T @ dPx
        c.Dy = (Q * wts[:, None]).T @ dPy
        f = force_f(pts); g = force_g(pts)
        c.F = np.stack([(Phi * (wts * f[:, k])[:, None]).sum(0) for k in range(2)])
        c.G = np.stack([(Phi * (wts * g[:, k])[:, None]).sum(0) for k in range(2)])
        c.z = (Q * wts[:, None]).sum(0)

    def evalcell(self, c, pts, w, gw, raw=False):
        rx, ox, bx, ry, oy, by = c.tmap
        t = (ox - pts[:, 0]) / bx if rx else (pts[:, 0] - ox) / bx
        s = (oy - pts[:, 1]) / by if ry else (pts[:, 1] - oy) / by
        dtx = (-1.0 if rx else 1.0) / bx; dsy = (-1.0 if ry else 1.0) / by
        T = [np.ones_like(t), t, t * t]; S = [np.ones_like(s), s, s * s]
        dT = [np.zeros_like(t), np.ones_like(t) * dtx, 2 * t * dtx]
        dS = [np.zeros_like(s), np.ones_like(s) * dsy, 2 * s * dsy]
        mono = np.stack([T[p] * S[q] for q in range(3) for p in range(3)], 1)
        mx = np.stack([dT[p] * S[q] for q in range(3) for p in range(3)], 1)
        my = np.stack([T[p] * dS[q] for q in range(3) for p in range(3)], 1)
        Phi = (w[:, None] * mono) @ c.Pm.T
        psi = np.stack([np.ones_like(t), t, s], 1)
        if raw:
            dPx = (gw[:, :1] * mono + w[:, None] * mx) @ c.Pm.T
            dPy = (gw[:, 1:] * mono + w[:, None] * my) @ c.Pm.T
            return Phi, dPx, dPy, psi
        return Phi, psi @ c.Rinv.T

    def _assemble(self):
        nu = 2 * self.nn; nl = 3 * self.nc
        A = np.zeros((nu, nu)); M = np.zeros((nu, nu)); D = np.zeros((nl, nu))
        F = np.zeros(nu); G = np.zeros(nu); z = np.zeros(nl)
        for key in self.clist:
            c = self.cells[key]
            nd = np.array(c.nodes)
            for k in range(2):
                ix = 2 * nd + k
                A[np.ix_(ix, ix)] += c.A; M[np.ix_(ix, ix)] += c.M
                F[ix] += c.F[k]; G[ix] += c.G[k]
            r = 3 * c.idx + np.arange(3)
            D[np.ix_(r, 2 * nd)] += c.Dx; D[np.ix_(r, 2 * nd + 1)] += c.Dy
            z[r] = c.z
        self.A = A; self.M = M; self.D = D; self.F = F; self.G = G; self.z = z

    def solve(self, ic=0.0, theta=0.0, ru=None, rl=None, form="mixed", dtype=np.float64, free=None):
        """(A + ic M) u + D' l = ru ;  D u - theta l = rl."""
        nu = 2 * self.nn; nl = 3 * self.nc
        K = self.A + ic * self.M
        ru = self.F if ru is None else ru
        rl = np.zeros(nl) if rl is None else rl
        if form == "one":
            Kp = (K + self.D.T @ self.D / theta).astype(dtype)
            b = (ru - self.D.T @ rl / theta).astype(dtype)
            du = 1 / np.sqrt(np.diag(Kp))
            Ls = np.linalg.cholesky(Kp * du[:, None] * du[None, :])
            y = np.linalg.solve(Ls.T, np.linalg.solve(Ls, b * du))
            u = (y * du).astype(float)
            return u, (self.D @ u - rl) / theta
        du = 1 / np.sqrt(np.diag(K))
        Ds = self.D * du[None, :]
        zv = self.z.copy()
        if free is not None:
            Ds = Ds.copy(); Ds[free] = 0; zv[free] = 0
        th = np.zeros(nl) + theta
        dl = 1 / np.sqrt(np.maximum((Ds * Ds).sum(1) + th, 1e-300))
        S = np.zeros((nu + nl, nu + nl))
        S[:nu, :nu] = K * du[:, None] * du[None, :]
        S[nu:, :nu] = Ds * dl[:, None]
        S[:nu, nu:] = S[nu:, :nu].T
        S[nu:, nu:] = -np.diag(th * dl * dl)
        if free is not None:
            dl[free] = 1.0
            S[nu + np.array(free), nu + np.array(free)] = -1.0
        if np.all(th == 0):
            zz = zv / dl
            S[nu:, nu:] -= np.outer(zz, zz) / (zz @ zz)
        rhs = np.concatenate([ru * du, rl * dl])
        x = np.linalg.solve(S.astype(dtype), rhs.astype(dtype)).astype(float)
        r = rhs - S @ x
        x = x + np.linalg.solve(S.astype(dtype), r.astype(dtype)).astype(float)
        return x[:nu] * du, x[nu:] * dl


def cross(new, old):
    """mass of new functions against old ones, and of new rows against old rows"""
    Mx = np.zeros((2 * new.nn, 2 * old.nn)); Px = np.zeros((3 * new.nc, 3 * old.nc))
    dom = new.dom
    for key in new.clist:
        c = new.cells[key]
        i, j = key
        x0, x1, y0, y1 = c.box0
        sh = np.round((new.s - old.s) / new.h).astype(int)
        for ii in range(i + sh[0] - 1, i + sh[0] + 2):
            for jj in range(j + sh[1] - 1, j + sh[1] + 2):
                o = old.cells.get((ii, jj))
                if o is None:
                    continue
                a0, a1, b0, b1 = o.box0
                if a1 <= x0 or a0 >= x1 or b1 <= y0 or b0 >= y1:
                    continue
                pcs = []
                for poly, near in c.pieces:
                    q = clip_axis(poly, 0, a0, 1.0); q = clip_axis(q, 0, a1, -1.0)
                    q = clip_axis(q, 1, b0, 1.0); q = clip_axis(q, 1, b1, -1.0)
                    if area(q) > 0:
                        pcs.append((q, near))
                if not pcs:
                    continue
                pts, wts, w, gw = quad(dom, pcs)
                Pn, Qn = new.evalcell(c, pts, w, gw)
                Po, Qo = old.evalcell(o, pts, w, gw)
                m = (Pn * wts[:, None]).T @ Po
                nd = np.array(c.nodes); od = np.array(o.nodes)
                for k in range(2):
                    Mx[np.ix_(2 * nd + k, 2 * od + k)] += m
                Px[np.ix_(3 * c.idx + np.arange(3), 3 * o.idx + np.arange(3))] += (Qn * wts[:, None]).T @ Qo
    return Mx, Px


def march(h, s0, dirn, nu, nsteps, theta, iota, born0=False, force=True, H=None, init=None, ownbox=True, alpha=0.35, die0=False, keepmass=False):
    """lattice slides nu cells a step along dirn.  time unit = one step, mu = 1."""
    dom = Domain(H or h, alpha)
    ic = iota / h ** 2
    old = Pose(dom, h, s0, ownbox)
    if init is None:
        u, l = old.solve()
    else:
        u, l = init(old)
    out = []
    for n in range(1, nsteps + 1):
        s = np.array(s0) + n * nu * h * np.array(dirn)
        new = Pose(dom, h, s, ownbox)
        Mx, Px = cross(new, old)
        ru = (new.F if force else 0 * new.F) + ic * (Mx @ u)
        if die0:
            l = l.copy()
            for key in old.clist:
                if key not in new.cells:
                    k = old.cells[key].idx
                    l[3 * k:3 * k + 3] = 0
        hist = Px @ l
        if born0:
            for key in new.clist:
                if key not in old.cells:
                    k = new.cells[key].idx
                    hist[3 * k:3 * k + 3] = 0
        if keepmass:
            # each piece keeps its own stored mass (no transport of the stored pressure)
            hist = np.zeros(3 * new.nc)
            for key in new.clist:
                if key in old.cells:
                    a = old.cells[key]; c = new.cells[key]
                    hist[3 * c.idx:3 * c.idx + 3] = l[3 * a.idx:3 * a.idx + 3] * np.sqrt(a.area / c.area)
        rl = -theta * hist
        e_old = 0.5 * ic * u @ old.M @ u + 0.5 * theta * l @ l
        u, l = new.solve(ic, theta, ru, rl)
        e_new = 0.5 * ic * u @ new.M @ u + 0.5 * theta * l @ l
        out.append(dict(n=n, E=float(new.F @ u), G=float(new.G @ u), en0=float(e_old), en1=float(e_new),
                        nc=new.nc, amin=min(c.area for c in new.cells.values()) / h ** 2,
                        born=[list(k) for k in new.clist if k not in old.cells],
                        died=[list(k) for k in old.clist if k not in new.cells]))
        old = new
    return out
