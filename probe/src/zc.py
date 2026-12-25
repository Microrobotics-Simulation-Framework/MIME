"""Stream-function cut-lattice model, 2-D (attacker's own code).
psi = sum_b B(s_b) (r_b(U_b) + c_b) + lift + W^2 phi, phi bicubic B-splines.
Energy: mu * integral [4 psi_xy^2 + (psi_yy - psi_xx)^2 + alpha^2 |grad psi - grad psi_old|^2].
Third-order truncated Taylor algebra in two variables for all derivatives.
"""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla

ORD = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
IDX = {o: k for k, o in enumerate(ORD)}
PROD = [(IDX[(a[0] + b[0], a[1] + b[1])], i, j) for i, a in enumerate(ORD) for j, b in enumerate(ORD)
        if a[0] + b[0] + a[1] + b[1] <= 3]


class T:
    """Taylor coefficients c[k] = d^i_x d^j_y f / (i! j!), (i, j) = ORD[k]."""
    __slots__ = ("c",)

    def __init__(self, c):
        self.c = c

    @staticmethod
    def var(X, which):
        c = np.zeros((10,) + X.shape)
        c[0] = X
        c[1 if which == 0 else 2] = 1.0
        return T(c)

    @staticmethod
    def const(v, shape):
        c = np.zeros((10,) + shape)
        c[0] = v
        return T(c)

    def __add__(s, o):
        if isinstance(o, T):
            return T(s.c + o.c)
        c = s.c.copy(); c[0] = c[0] + o
        return T(c)
    __radd__ = __add__

    def __neg__(s):
        return T(-s.c)

    def __sub__(s, o):
        return s + (-o)

    def __rsub__(s, o):
        return (-s) + o

    def __mul__(s, o):
        if not isinstance(o, T):
            return T(s.c * o)
        c = np.zeros_like(s.c)
        for k, i, j in PROD:
            c[k] += s.c[i] * o.c[j]
        return T(c)
    __rmul__ = __mul__

    def comp(s, f0, f1, f2, f3):
        """f(s) from f and its three derivatives at s.c[0]."""
        t = T(s.c.copy()); t.c[0] = 0.0
        t2 = t * t
        t3 = t2 * t
        c = f1 * t.c + (f2 / 2.0) * t2.c + (f3 / 6.0) * t3.c
        c[0] = f0
        return T(c)

    def recip(s):
        v = s.c[0]
        return s.comp(1 / v, -1 / v**2, 2 / v**3, -6 / v**4)

    def __truediv__(s, o):
        if isinstance(o, T):
            return s * o.recip()
        return T(s.c / o)

    def __rtruediv__(s, o):
        return s.recip() * o

    def sqrt(s):
        r = np.sqrt(s.c[0])
        return s.comp(r, 0.5 / r, -0.25 / r**3, 0.375 / r**5)

    def dx(s):
        c = np.zeros_like(s.c)
        c[0] = s.c[1]; c[1] = 2 * s.c[3]; c[2] = s.c[4]; c[3] = 3 * s.c[6]; c[4] = 2 * s.c[7]; c[5] = s.c[8]
        return T(c)

    def dy(s):
        c = np.zeros_like(s.c)
        c[0] = s.c[2]; c[1] = s.c[4]; c[2] = 2 * s.c[5]; c[3] = s.c[7]; c[4] = 2 * s.c[8]; c[5] = 3 * s.c[9]
        return T(c)

    # physical derivatives
    def d(s):
        return s.c[0], s.c[1], s.c[2], 2 * s.c[3], s.c[4], 2 * s.c[5]


def Sq(a):
    return a.sqrt() if isinstance(a, T) else np.sqrt(a)


def where(m, a, b):
    if isinstance(a, T):
        return T(np.where(m, a.c, b.c))
    return np.where(m, a, b)


def val(a):
    return a.c[0] if isinstance(a, T) else a


# ---------------- surfaces: weight (zero on the surface, slope 1, positive in the fluid), line crossings -------------
class Disc:
    def __init__(s, cx, cy, a, piece, kind="dist"):
        s.cx, s.cy, s.a, s.piece, s.kind = cx, cy, a, piece, kind

    def w(s, X, Y):
        r2 = (X - s.cx) * (X - s.cx) + (Y - s.cy) * (Y - s.cy)
        if s.kind == "dist":
            return Sq(r2) - s.a
        if s.kind == "quad":
            return (r2 - s.a**2) / (2 * s.a)
        if s.kind.startswith("slope"):          # planted wrong slope: slope = factor
            return (Sq(r2) - s.a) * float(s.kind[5:])
        raise ValueError

    def cross(s, x):
        d = s.a**2 - (x - s.cx)**2
        return [] if d <= 0 else [s.cy - np.sqrt(d), s.cy + np.sqrt(d)]

    def xbreaks(s):
        return [s.cx - s.a, s.cx + s.a]

    def xcross(s, y):
        d = s.a**2 - (y - s.cy)**2
        return [] if d <= 0 else [s.cx - np.sqrt(d), s.cx + np.sqrt(d)]

    def moved(s, dx, dy):
        return Disc(s.cx + dx, s.cy + dy, s.a, s.piece, s.kind)


class CircWall:
    def __init__(s, R, piece=0):
        s.R, s.piece = R, piece

    def w(s, X, Y):
        return (s.R**2 - X * X - Y * Y) / (2 * s.R)

    def cross(s, x):
        d = s.R**2 - x**2
        return [] if d <= 0 else [-np.sqrt(d), np.sqrt(d)]

    def xbreaks(s):
        return [-s.R, s.R]

    def xcross(s, y):
        d = s.R**2 - y**2
        return [] if d <= 0 else [-np.sqrt(d), np.sqrt(d)]


class Ellipse:
    def __init__(s, cx, cy, A, B, ang, piece):
        s.cx, s.cy, s.A, s.B, s.ang, s.piece = cx, cy, A, B, ang, piece
        s.co, s.si = np.cos(ang), np.sin(ang)

    def w(s, X, Y):
        xp = (X - s.cx) * s.co + (Y - s.cy) * s.si
        yp = (Y - s.cy) * s.co - (X - s.cx) * s.si
        q = xp * xp / s.A**2 + yp * yp / s.B**2
        g = Sq(xp * xp / s.A**4 + yp * yp / s.B**4)
        return (q - 1.0) / (2.0 * g)

    def cross(s, x):
        # q(x, y) = 1 is a quadratic in y
        dx = x - s.cx
        a11 = s.co**2 / s.A**2 + s.si**2 / s.B**2
        a22 = s.si**2 / s.A**2 + s.co**2 / s.B**2
        a12 = s.co * s.si * (1 / s.A**2 - 1 / s.B**2)
        # a11 dx^2 + 2 a12 dx dy + a22 dy^2 = 1
        disc = (a12 * dx)**2 - a22 * (a11 * dx**2 - 1)
        if disc <= 0:
            return []
        r = np.sqrt(disc)
        return [s.cy + (-a12 * dx - r) / a22, s.cy + (-a12 * dx + r) / a22]

    def xbreaks(s):
        e = np.sqrt((s.A * s.co)**2 + (s.B * s.si)**2)
        return [s.cx - e, s.cx + e]

    def xcross(s, y):
        dy = y - s.cy
        a11 = s.co**2 / s.A**2 + s.si**2 / s.B**2
        a22 = s.si**2 / s.A**2 + s.co**2 / s.B**2
        a12 = s.co * s.si * (1 / s.A**2 - 1 / s.B**2)
        disc = (a12 * dy)**2 - a11 * (a22 * dy**2 - 1)
        if disc <= 0:
            return []
        r = np.sqrt(disc)
        return [s.cx + (-a12 * dy - r) / a11, s.cx + (-a12 * dy + r) / a11]


class Line:
    """Half-plane wall: fluid where n . (p - p0) > 0, n a unit vector."""
    def __init__(s, px, py, nx, ny, piece=0):
        s.px, s.py, s.nx, s.ny, s.piece = px, py, nx, ny, piece

    def w(s, X, Y):
        return (X - s.px) * s.nx + (Y - s.py) * s.ny

    def cross(s, x):
        if abs(s.ny) < 1e-14:
            return []
        return [s.py - (x - s.px) * s.nx / s.ny]

    def xbreaks(s):
        return [s.px] if abs(s.ny) < 1e-14 else []

    def xcross(s, y):
        if abs(s.nx) < 1e-14:
            return []
        return [s.px - (y - s.py) * s.ny / s.nx]


class Poly:
    """Convex polygon body (counter-clockwise vertices), exact distance outside."""
    def __init__(s, V, piece):
        s.V, s.piece = np.asarray(V, float), piece

    def w(s, X, Y):
        V = s.V; n = len(V)
        best = None; bv = None
        for i in range(n):
            ax, ay = V[i]; bx, by = V[(i + 1) % n]
            ex, ey = bx - ax, by - ay; L = np.hypot(ex, ey); ex /= L; ey /= L
            t = (val(X) - ax) * ex + (val(Y) - ay) * ey
            dperp = (X - ax) * ey - (Y - ay) * ex          # outward normal of a ccw polygon: (ey, -ex)
            da = Sq((X - ax) * (X - ax) + (Y - ay) * (Y - ay) + 1e-300)
            db = Sq((X - bx) * (X - bx) + (Y - by) * (Y - by) + 1e-300)
            d = where(t < 0, da, where(t > L, db, dperp))
            # in the edge slab the perpendicular distance may be negative (inside): keep it signed
            if best is None:
                best, bv = d, np.abs(val(d))
            else:
                m = np.abs(val(d)) < bv
                best = where(m, d, best); bv = np.where(m, np.abs(val(d)), bv)
        return best

    def cross(s, x):
        V = s.V; n = len(V); ys = []
        for i in range(n):
            ax, ay = V[i]; bx, by = V[(i + 1) % n]
            if (ax - x) * (bx - x) < 0:
                ys.append(ay + (by - ay) * (x - ax) / (bx - ax))
        ys.sort()
        return ys if len(ys) == 2 else []

    def xbreaks(s):
        return list(np.unique(s.V[:, 0]))

    def xcross(s, y):
        V = s.V; n = len(V); xs = []
        for i in range(n):
            ax, ay = V[i]; bx, by = V[(i + 1) % n]
            if (ay - y) * (by - y) < 0:
                xs.append(ax + (bx - ax) * (y - ay) / (by - ay))
        return xs


class Geo:
    def __init__(s, surfs, bbox, centres, ybreaks=()):
        """centres: {piece: (x, y)} for every moving piece; piece 0 is fixed."""
        s.surfs, s.bbox, s.centres = surfs, bbox, centres
        s.ybreaks = np.array(sorted(ybreaks), float)
        s.pieces = sorted(centres)

    def ws(s, X, Y):
        return [f.w(X, Y) for f in s.surfs]

    def W_s(s, X, Y):
        """W = 1 / sum(1 / w_k); s_piece = sum over its surfaces of (1 / w_k) / sum(1 / w)."""
        w = s.ws(X, Y); n = len(w)
        if n == 1:
            raise ValueError
        others = []
        for k in range(n):
            p = None
            for m in range(n):
                if m != k:
                    p = w[m] if p is None else p * w[m]
            others.append(p)
        D = others[0]
        for k in range(1, n):
            D = D + others[k]
        P = others[0] * w[0]
        Wt = P / D
        sp_ = {}
        for b in s.pieces:
            acc = None
            for k in range(n):
                if s.surfs[k].piece == b:
                    acc = others[k] if acc is None else acc + others[k]
            sp_[b] = acc / D
        return Wt, sp_

    def Wval(s, X, Y):
        w = np.array(s.ws(X, Y))
        ok = np.all(w > 0, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            Wv = 1.0 / np.sum(1.0 / np.where(w > 0, w, 1.0), axis=0)
        return np.where(ok, Wv, 0.0), ok

    def sval(s, X, Y):
        """s of every moving piece at points (plain numbers); points on a surface allowed."""
        w = np.array(s.ws(X, Y)); n = len(w)
        w = np.maximum(w, 0.0)
        oth = np.array([np.prod(np.delete(w, k, axis=0), axis=0) for k in range(n)])
        D = oth.sum(axis=0); D = np.where(D > 0, D, 1.0)
        return np.array([sum(oth[k] for k in range(n) if s.surfs[k].piece == b) / D for b in s.pieces])

    def crossings(s, x):
        ys = []
        for f in s.surfs:
            ys += list(f.cross(x))
        return np.array(sorted(ys))


# ---------------- quadrature: lines along y, panels in x, both graded by the geometry (reference quality) -----------
GL = {}


def gl(n):
    if n not in GL:
        GL[n] = np.polynomial.legendre.leggauss(n)
    return GL[n]


def line_segments(geo, x, ylat):
    """Wet intervals on the vertical line x, split at lattice lines. Returns (y0, y1) arrays and a geometry measure."""
    yc = geo.crossings(x)
    y0b, y1b = geo.bbox[2], geo.bbox[3]
    pts = np.concatenate([[y0b], yc[(yc > y0b) & (yc < y1b)], [y1b]])
    segs = []; tmin = np.inf; wmaxmin = np.inf
    for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        if b - a <= 0:
            continue
        ym = np.array([0.5 * (a + b), a + 0.25 * (b - a), a + 0.75 * (b - a)])
        Wv, ok = geo.Wval(np.full(3, x), ym)
        if 0 < k < len(pts) - 2:
            tmin = min(tmin, b - a)
        if ok[0]:
            wmaxmin = min(wmaxmin, Wv.max())
            segs.append((a, b))
    return segs, tmin, wmaxmin, len(yc)


def xpanels(geo, xa, xb, ylat, k1, k2, wmin, out, ext):
    """Panels in [xa, xb]: width <= k1 * (least over wet intervals of the largest joined weight),
    and <= k2 * distance to the nearest x-extreme of a surface (square-root end points)."""
    st = [(xa, xb)]
    while st:
        a, b = st.pop()
        wdt = b - a
        info = [line_segments(geo, x, ylat) for x in (a + 1e-3 * wdt, 0.5 * (a + b), b - 1e-3 * wdt)]
        cnt = {i[3] for i in info}
        wmm = min(i[2] for i in info)
        dext = np.min(np.maximum(np.maximum(a - ext, ext - b), 0.0)) if len(ext) else np.inf
        lim = min(k1 * wmm, k2 * dext)
        if wdt > wmin and (len(cnt) > 1 or wdt > lim):
            m = 0.5 * (a + b)
            st.append((a, m)); st.append((m, b))
        else:
            out.append((a, b))


def quadrature(geo, x0, y0, h, ng=6, k1=4.0, k2=1.0, ky=0.34, wmin=1e-8):
    """Points and weights in the fluid. Panels split at lattice lines and at the surfaces' x-extremes."""
    xa, xb, ya, yb = geo.bbox
    xl = x0 + h * np.arange(np.floor((xa - x0) / h), np.ceil((xb - x0) / h) + 1)
    yl = y0 + h * np.arange(np.floor((ya - y0) / h), np.ceil((yb - y0) / h) + 1)
    brk = [xa, xb] + list(xl[(xl > xa) & (xl < xb)])
    for f in geo.surfs:
        brk += [v for v in f.xbreaks() if xa < v < xb]
        for yy in yl:
            brk += [v for v in f.xcross(yy) if xa < v < xb]
    brk = np.unique(np.array(brk))
    ext = np.array([v for f in geo.surfs for v in f.xbreaks()])
    panels = []
    for a, b in zip(brk[:-1], brk[1:]):
        if b - a > 1e-14:
            xpanels(geo, a, b, yl, k1, k2, wmin, panels, ext)
    gx, gw = gl(ng)
    LX, LY0, LY1, LW = [], [], [], []
    for a, b in panels:
        for t, wt in zip(gx, gw):
            x = 0.5 * (a + b) + 0.5 * (b - a) * t
            segs = line_segments(geo, x, yl)[0]
            for s0, s1 in segs:
                yb_ = geo.ybreaks
                cuts = np.unique(np.concatenate([[s0], yl[(yl > s0) & (yl < s1)], yb_[(yb_ > s0) & (yb_ < s1)], [s1]]))
                LX.append(np.full(len(cuts) - 1, x)); LY0.append(cuts[:-1]); LY1.append(cuts[1:])
                LW.append(np.full(len(cuts) - 1, 0.5 * (b - a) * wt))
    LX = np.concatenate(LX); LY0 = np.concatenate(LY0); LY1 = np.concatenate(LY1); LW = np.concatenate(LW)
    # grade the intervals in y by the blend variable: s changes by at most ds over an interval
    for _ in range(60):
        S0 = geo.sval(LX, LY0); S1 = geo.sval(LX, LY1); Sm = geo.sval(LX, 0.5 * (LY0 + LY1))
        m = ((np.abs(S1 - S0).max(axis=0) > ky) | (np.abs(Sm - 0.5 * (S0 + S1)).max(axis=0) > 0.2 * ky)) & (LY1 - LY0 > 1e-11)
        if not m.any():
            break
        mid = 0.5 * (LY0[m] + LY1[m])
        LX = np.concatenate([LX[~m], LX[m], LX[m]]); LW = np.concatenate([LW[~m], LW[m], LW[m]])
        LY0n = np.concatenate([LY0[~m], LY0[m], mid]); LY1 = np.concatenate([LY1[~m], mid, LY1[m]]); LY0 = LY0n
    X = np.repeat(LX, ng)
    Y = (0.5 * (LY0 + LY1)[:, None] + 0.5 * (LY1 - LY0)[:, None] * gx[None, :]).ravel()
    Wt = (LW[:, None] * 0.5 * (LY1 - LY0)[:, None] * gw[None, :]).ravel()
    return X, Y, Wt


# ---------------- the field ----------------------------------------------------------------------------------------
def bsp(t):
    """Uniform cubic B-spline pieces on a cell, local t in [0, 1): values, d/dt, d2/dt2; shape (4, n)."""
    v = np.array([(1 - t)**3 / 6, (3 * t**3 - 6 * t**2 + 4) / 6, (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6, t**3 / 6])
    d = np.array([-(1 - t)**2 / 2, (9 * t**2 - 12 * t) / 6, (-9 * t**2 + 6 * t + 3) / 6, t**2 / 2])
    dd = np.array([(1 - t), (18 * t - 12) / 6, (-18 * t + 6) / 6, t])
    return v, d, dd


def blend(s, kind):
    if kind == "herm":
        return s * s * (3.0 - 2.0 * s)
    if kind == "quint":                      # planted wrong profile (C2 smooth step)
        return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
    raise ValueError


class Model:
    def __init__(s, geo, h, x0=0.0, y0=0.0, kind="herm", lift=True, alpha=0.0, **qk):
        s.geo, s.h, s.kind, s.lift, s.alpha = geo, h, kind, lift, alpha
        xa, xb, ya, yb = geo.bbox
        s.i0 = int(np.floor((xa - x0) / h)); s.j0 = int(np.floor((ya - y0) / h))
        s.ox = x0 + s.i0 * h; s.oy = y0 + s.j0 * h
        s.ncx = int(np.ceil((xb - s.ox) / h - 1e-12)); s.ncy = int(np.ceil((yb - s.oy) / h - 1e-12))
        s.nphi = (s.ncx + 3) * (s.ncy + 3)
        s.nb = len(geo.pieces)
        s.X, s.Y, s.Wt = quadrature(geo, x0, y0, h, **qk)

    def particular(s, X, Y):
        """Taylor objects at points: W^2, and for each moving piece: B_b, and the three twist fields."""
        geo = s.geo
        Xt, Yt = T.var(X, 0), T.var(Y, 1)
        Wt, sp_ = geo.W_s(Xt, Yt)
        W2 = Wt * Wt
        cols_c, cols_U = [], []
        norm = None
        if s.kind.endswith("n"):             # blend normalised to a partition of unity over all pieces, the fixed one included
            s0 = None
            for b in geo.pieces:
                s0 = sp_[b] if s0 is None else s0 + sp_[b]
            s0 = 1.0 - s0
            norm = blend(s0, s.kind[:-1])
            for b in geo.pieces:
                norm = norm + blend(sp_[b], s.kind[:-1])
        for b in geo.pieces:
            sb = sp_[b]
            Bb = blend(sb, s.kind) if norm is None else blend(sb, s.kind[:-1]) / norm
            cx, cy = geo.centres[b]
            rs = [Yt - cy, -(Xt - cx), ((Xt - cx) * (Xt - cx) + (Yt - cy) * (Yt - cy)) * (-0.5)]
            cols_c.append(Bb)
            sx, sy = sb.dx(), sb.dy()
            for r in rs:
                f = Bb * r
                if s.lift:
                    f = f + (W2 * (r.dx() * sx + r.dy() * sy)) * 2.0
                cols_U.append(f)
        return W2, cols_c, cols_U

    def rows(s, X, Y, Wq):
        """Sparse G over columns [phi | c_b | U_b (3 a piece)], rows = 4 a point (2 strain, 2 mass)."""
        n = len(X); h = s.h
        W2, cc, cU = s.particular(X, Y)
        w0, wx, wy, wxx, wxy, wyy = W2.d()
        fi = np.clip(np.floor((X - s.ox) / h).astype(int), 0, s.ncx - 1)
        fj = np.clip(np.floor((Y - s.oy) / h).astype(int), 0, s.ncy - 1)
        bx, dbx, ddbx = bsp((X - s.ox) / h - fi); by, dby, ddby = bsp((Y - s.oy) / h - fj)
        dbx = dbx / h; dby = dby / h; ddbx = ddbx / h**2; ddby = ddby / h**2
        N = (bx[:, None, :] * by[None, :, :]).reshape(16, n)
        Nx = (dbx[:, None, :] * by[None, :, :]).reshape(16, n); Ny = (bx[:, None, :] * dby[None, :, :]).reshape(16, n)
        Nxx = (ddbx[:, None, :] * by[None, :, :]).reshape(16, n); Nyy = (bx[:, None, :] * ddby[None, :, :]).reshape(16, n)
        Nxy = (dbx[:, None, :] * dby[None, :, :]).reshape(16, n)
        px = wx * N + w0 * Nx; py = wy * N + w0 * Ny
        pxx = wxx * N + 2 * wx * Nx + w0 * Nxx; pyy = wyy * N + 2 * wy * Ny + w0 * Nyy
        pxy = wxy * N + wx * Ny + wy * Nx + w0 * Nxy
        col = ((fi[None, :] + np.arange(4)[:, None])[:, None, :] * (s.ncy + 3)
               + (fj[None, :] + np.arange(4)[:, None])[None, :, :]).reshape(16, n)
        sq = np.sqrt(Wq)
        nr = 4 if s.alpha > 0 else 2
        blocks = [2 * pxy * sq, (pyy - pxx) * sq] + ([s.alpha * px * sq, s.alpha * py * sq] if nr == 4 else [])
        rr = np.concatenate([np.broadcast_to(np.arange(n) + k * n, (16, n)).ravel() for k in range(nr)])
        Gphi = sp.csr_matrix((np.concatenate([b.ravel() for b in blocks]), (rr, np.tile(col.ravel(), nr))),
                             shape=(nr * n, s.nphi))
        dense = []
        for f in cc + cU:
            v, fx, fy, fxx, fxy, fyy = f.d()
            dense.append(np.concatenate([2 * fxy * sq, (fyy - fxx) * sq]
                                        + ([s.alpha * fx * sq, s.alpha * fy * sq] if nr == 4 else [])))
        return sp.hstack([Gphi, sp.csr_matrix(np.array(dense).T)]).tocsr()

    def assemble(s, chunk=40000):
        nt = s.nphi + 4 * s.nb
        Q = sp.csr_matrix((nt, nt))
        for a in range(0, len(s.X), chunk):
            G = s.rows(s.X[a:a + chunk], s.Y[a:a + chunk], s.Wt[a:a + chunk])
            Q = Q + (G.T @ G)
        s.Q = Q.tocsr()
        return s.Q

    def solve(s, cut=1e-13, full=False):
        """Resistance matrix over the twists (3 a piece). Returns S, info."""
        Q = s.Q; nf = s.nphi + s.nb
        dg = Q.diagonal()[:nf]
        act = np.where(dg > 0)[0]
        Qfp = Q[act][:, nf:].toarray(); Qpp = Q[nf:][:, nf:].toarray()
        info = {"n": int(len(act)), "dmin": float(dg[act].min() / dg[act].max())}
        if len(act) > 6000:                  # large: sparse factorisation of the scaled matrix
            import scipy.sparse.linalg as spl
            d = 1.0 / np.sqrt(dg[act])
            Dm = sp.diags(d)
            A = (Dm @ Q[act][:, act] @ Dm).tocsc()
            Z = spl.splu(A).solve(Qfp * d[:, None]); info["chol"] = "sparse"
            s.act = act; s.sol = -(Z * d[:, None])
            return Qpp - (Qfp * d[:, None]).T @ Z, info
        Qff = Q[act][:, act].toarray()
        d = 1.0 / np.sqrt(np.diag(Qff))
        A = Qff * d[:, None] * d[None, :]
        try:
            cf = sla.cho_factor(A)
            Z = sla.cho_solve(cf, Qfp * d[:, None]); info["chol"] = True
            if full:
                ev = sla.eigvalsh(A); info["emin"] = float(ev[0]); info["emax"] = float(ev[-1])
        except sla.LinAlgError:
            ev, V = sla.eigh(A)
            keep = ev > cut * ev[-1]
            Z = V[:, keep] @ ((V[:, keep].T @ (Qfp * d[:, None])) / ev[keep][:, None])
            info["chol"] = False; info["ncut"] = int((~keep).sum()); info["emin"] = float(ev[0]); info["emax"] = float(ev[-1])
        s.act = act; s.sol = -(Z * d[:, None])
        S = Qpp - (Qfp * d[:, None]).T @ Z
        return S, info
