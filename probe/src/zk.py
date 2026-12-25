"""2-D steady Stokes, stream function on a cut lattice (own small code).
psi = B(s) (rigid stream function + c) + W^2 sum_l eta_l phi_l + sum_k a_k chi_k S_k
phi_l: bicubic B-splines on the lattice halved l times; eta_l: smooth windows about corners;
S_k: wedge eigenfunctions of the biharmonic problem. Energy = integral 4 psi_xy^2 + (psi_yy - psi_xx)^2.
Second-order jets (f, fx, fy, fxx, fxy, fyy) carry all derivatives.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.optimize as so


class J:
    __slots__ = ("c",)

    def __init__(s, c):
        s.c = c

    @staticmethod
    def xy(X, Y):
        z = np.zeros_like(X); o = np.ones_like(X)
        return J(np.array([X, o, z, z, z, z])), J(np.array([Y, z, o, z, z, z]))

    def __add__(s, o):
        if isinstance(o, J):
            return J(s.c + o.c)
        c = s.c.copy(); c[0] += o
        return J(c)
    __radd__ = __add__

    def __neg__(s):
        return J(-s.c)

    def __sub__(s, o):
        return s + (-o)

    def __rsub__(s, o):
        return (-s) + o

    def __mul__(s, o):
        if not isinstance(o, J):
            return J(s.c * o)
        a, b = s.c, o.c
        return J(np.array([a[0] * b[0], a[1] * b[0] + a[0] * b[1], a[2] * b[0] + a[0] * b[2],
                           a[3] * b[0] + 2 * a[1] * b[1] + a[0] * b[3],
                           a[4] * b[0] + a[1] * b[2] + a[2] * b[1] + a[0] * b[4],
                           a[5] * b[0] + 2 * a[2] * b[2] + a[0] * b[5]]))
    __rmul__ = __mul__

    def f(s, f0, f1, f2):
        a = s.c
        return J(np.array([f0, f1 * a[1], f1 * a[2], f2 * a[1]**2 + f1 * a[3], f2 * a[1] * a[2] + f1 * a[4],
                           f2 * a[2]**2 + f1 * a[5]]))

    def recip(s):
        v = s.c[0]
        return s.f(1 / v, -1 / v**2, 2 / v**3)

    def __truediv__(s, o):
        return s * o.recip() if isinstance(o, J) else J(s.c / o)

    def sqrt(s):
        r = np.sqrt(s.c[0])
        return s.f(r, 0.5 / r, -0.25 / r**3)

    def rot(s, co, si):
        """Derivatives taken in a frame turned by the angle (co, si) -> derivatives in the fixed frame."""
        a = s.c
        return J(np.array([a[0], co * a[1] - si * a[2], si * a[1] + co * a[2],
                           co * co * a[3] - 2 * co * si * a[4] + si * si * a[5],
                           co * si * a[3] + (co * co - si * si) * a[4] - co * si * a[5],
                           si * si * a[3] + 2 * co * si * a[4] + co * co * a[5]]))


def jwhere(m, a, b):
    return J(np.where(m, a.c, b.c))


# ---------------- wedge eigenfunctions (fluid angle 2 beta, theta from the bisector) ----------------
def _fe(lam, th, be, d=0):
    p, q = lam + 1, lam - 1
    if d == 0:
        return np.cos(q * be) * np.cos(p * th) - np.cos(p * be) * np.cos(q * th)
    if d == 1:
        return -p * np.cos(q * be) * np.sin(p * th) + q * np.cos(p * be) * np.sin(q * th)
    return -p * p * np.cos(q * be) * np.cos(p * th) + q * q * np.cos(p * be) * np.cos(q * th)


def _fo(lam, th, be, d=0):
    p, q = lam + 1, lam - 1
    if d == 0:
        return np.sin(q * be) * np.sin(p * th) - np.sin(p * be) * np.sin(q * th)
    if d == 1:
        return p * np.sin(q * be) * np.cos(p * th) - q * np.sin(p * be) * np.cos(q * th)
    return -p * p * np.sin(q * be) * np.sin(p * th) + q * q * np.sin(p * be) * np.sin(q * th)


def wedge_modes(be, lo=0.3, hi=0.999):
    """Real exponents in (lo, hi): list of (lam, parity function)."""
    out = []
    for fn in (_fe, _fo):
        g = lambda l: fn(l, be, be, 1)
        ls = np.linspace(lo, hi, 400)
        v = g(ls)
        for i in range(len(ls) - 1):
            if v[i] * v[i + 1] < 0:
                out.append((so.brentq(g, ls[i], ls[i + 1], xtol=1e-15), fn))
    return sorted(out, key=lambda t: t[0])


# ---------------- geometry ----------------
class Body:
    """Rectangle (half sides a, b; turned by ang) or disc (radius a) in a fixed circular wall of radius Rw."""

    def __init__(s, kind, cx, cy, a, b, ang, Rw, wkind="rf"):
        s.kind, s.cx, s.cy, s.a, s.b, s.ang, s.Rw, s.wkind = kind, cx, cy, a, b, ang, Rw, wkind
        s.co, s.si = np.cos(ang), np.sin(ang)
        if kind == "rect":
            loc = np.array([[a, b], [-a, b], [-a, -b], [a, -b]])
            s.V = np.array([[cx + s.co * p - s.si * q, cy + s.si * p + s.co * q] for p, q in loc])
            s.bis = [ang + np.arctan2(q, p) * 0 + np.arctan2(np.sign(q), np.sign(p)) for p, q in loc]
            s.corners = s.V
        else:
            s.V = None; s.corners = np.zeros((0, 2)); s.bis = []
        s.m = 0

    def dseg(s, X, Y, jets=False):
        """Distance to the rectangle's centre line (the segment between the centres of its end faces)."""
        xp = (X - s.cx) * s.co + (Y - s.cy) * s.si
        yp = (Y - s.cy) * s.co - (X - s.cx) * s.si
        hl = s.a - s.b + getattr(s, "sext", 0.0)
        if not jets:
            return np.hypot(np.maximum(np.abs(xp) - hl, 0), yp)
        sx = np.sign(xp.c[0])
        q = xp * sx - hl
        m = q.c[0] > 0
        return jwhere(m, (q * q + yp * yp + 1e-300).sqrt(), (yp * yp + 1e-300).sqrt())

    def solid(s, X, Y):
        """Wavy body only: inside test."""
        xp = (X - s.cx) * s.co + (Y - s.cy) * s.si
        yp = (Y - s.cy) * s.co - (X - s.cx) * s.si
        return np.hypot(xp, yp) < s.a * (1 + s.b * np.cos(s.m * np.arctan2(yp, xp)))

    def wbody(s, X, Y):
        xp = (X - s.cx) * s.co + (Y - s.cy) * s.si
        yp = (Y - s.cy) * s.co - (X - s.cx) * s.si
        if s.kind == "disc":
            return (xp * xp + yp * yp).sqrt() - s.a
        if s.kind == "wavy":     # radius a (1 + b cos(m theta)); weight (r - radius) / |its gradient|: slope 1 on the wall
            lx, ly = J.xy(xp.c[0], yp.c[0])
            r = (lx * lx + ly * ly).sqrt(); rv = r.c[0]
            x0, y0 = lx.c[0], ly.c[0]
            th = J(np.array([np.arctan2(y0, x0), -y0 / rv**2, x0 / rv**2, 2 * x0 * y0 / rv**4,
                             (y0**2 - x0**2) / rv**4, -2 * x0 * y0 / rv**4]))
            m, A, t = s.m, s.a * s.b, th.c[0]
            rad = th.f(s.a + A * np.cos(m * t), -A * m * np.sin(m * t), -A * m * m * np.cos(m * t))
            dr = th.f(-A * m * np.sin(m * t), -A * m * m * np.cos(m * t), A * m**3 * np.sin(m * t))
            q = dr / r
            return ((r - rad) / (1.0 + q * q).sqrt()).rot(s.co, s.si)
        if s.wkind.startswith("tr"):     # each face a trimmed segment (smooth away from its ends), joined by the p-norm of reciprocals
            p = float(s.wkind[2:])
            acc = None
            for f, sc, Lf in ((xp - s.a, yp, 2 * s.b), (-xp - s.a, yp, 2 * s.b), (yp - s.b, xp, 2 * s.a), (-yp - s.b, xp, 2 * s.a)):
                t = (Lf * Lf / 4 - sc * sc) / Lf
                f2 = f * f
                g = (t * t + f2 * f2 + 1e-300).sqrt() - t
                w = (f2 + 0.25 * (g * g) + 1e-300).sqrt()
                v = w.c[0]
                term = w.f(v**(-p), -p * v**(-p - 1), p * (p + 1) * v**(-p - 2))
                acc = term if acc is None else acc + term
            v = acc.c[0]
            return acc.f(v**(-1 / p), (-1 / p) * v**(-1 / p - 1), (1 / p) * (1 / p + 1) * v**(-1 / p - 2))
        if s.wkind in ("rq", "rqq"):     # as "rf", but a pair of opposite faces is one parabola (no ridge on the mid-line)
            f1, f2 = xp - s.a, -xp - s.a
            A = (xp * xp - s.a**2) / (2 * s.a) if s.wkind == "rqq" else f1 + f2 + (f1 * f1 + f2 * f2).sqrt()
            Bq = (yp * yp - s.b**2) / (2 * s.b)
            return A + Bq + (A * A + Bq * Bq).sqrt()
        if s.wkind == "rf":      # one formula: join of the four outer half planes
            f1, f2, f3, f4 = xp - s.a, -xp - s.a, yp - s.b, -yp - s.b
            A = f1 + f2 + (f1 * f1 + f2 * f2).sqrt()
            Bq = f3 + f4 + (f3 * f3 + f4 * f4).sqrt()
            return A + Bq + (A * A + Bq * Bq).sqrt()
        # true distance
        sx = np.sign(xp.c[0]); sy = np.sign(yp.c[0])
        qx = xp * sx - s.a; qy = yp * sy - s.b
        mx = qx.c[0] > 0; my = qy.c[0] > 0
        both = (qx * qx + qy * qy + 1e-300).sqrt()
        return jwhere(mx & my, both, jwhere(mx, qx, qy))

    def wwall(s, X, Y):
        return (s.Rw**2 - X * X - Y * Y) / (2 * s.Rw)

    def span(s, t, ax=0):
        """Lower and upper crossing of the body with the line (coordinate ax) = t (inf, inf when none)."""
        lo = np.full(t.shape, np.inf); hi = np.full(t.shape, np.inf)
        c = (s.cx, s.cy)
        if s.kind == "wavy":
            return lo, hi
        if s.kind == "disc":
            d = s.a**2 - (t - c[ax])**2
            m = d > 0
            r = np.sqrt(np.where(m, d, 0))
            return np.where(m, c[1 - ax] - r, lo), np.where(m, c[1 - ax] + r, hi)
        ylo = np.full(t.shape, np.inf); yhi = np.full(t.shape, -np.inf)
        for k in range(4):
            p, q = s.V[k], s.V[(k + 1) % 4]
            if abs(q[ax] - p[ax]) < 1e-14:
                continue
            m = (t - p[ax]) * (t - q[ax]) <= 0
            y = p[1 - ax] + (q[1 - ax] - p[1 - ax]) * (t - p[ax]) / (q[ax] - p[ax])
            ylo = np.where(m, np.minimum(ylo, y), ylo); yhi = np.where(m, np.maximum(yhi, y), yhi)
        m = yhi > ylo
        return np.where(m, ylo, lo), np.where(m, yhi, hi)

    def xbreaks(s):
        if s.kind == "wavy":
            return [-s.Rw, s.Rw]
        if s.kind == "disc":
            return [s.cx - s.a, s.cx + s.a, -s.Rw, s.Rw]
        return list(s.V[:, 0]) + [-s.Rw, s.Rw]


# ---------------- quadrature ----------------
def leaves(body, h, ox, oy, radii, qd, pad=0.0, seg=False):
    """Cells (x0, y0, size): lattice cells, halved where a window of the next level reaches, then qd more times
    at a corner (integration only)."""
    Rw = body.Rw
    i0 = int(np.floor((-Rw - ox) / h)); i1 = int(np.ceil((Rw - ox) / h))
    j0 = int(np.floor((-Rw - oy) / h)); j1 = int(np.ceil((Rw - oy) / h))
    I, Jx = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
    x0 = ox + I.ravel() * h; y0 = oy + Jx.ravel() * h; sz = np.full(x0.shape, h)
    cx = np.clip(0, x0, x0 + sz); cy = np.clip(0, y0, y0 + sz)
    keep = cx * cx + cy * cy < Rw * Rw
    x0, y0, sz = x0[keep], y0[keep], sz[keep]
    out = []
    C = body.corners
    L = len(radii)
    # integration only: also toward the points where an outline has a vertical tangent
    Q = [(-Rw, 0.0), (Rw, 0.0)] + ([(body.cx - body.a, body.cy), (body.cx + body.a, body.cy)] if body.kind == "disc" else [])
    Q = np.array(list(C) + Q)

    def dist(pts):
        dmin = np.full(x0.shape, np.inf)
        for p in pts:
            dx = np.maximum(np.maximum(x0 - p[0], p[0] - x0 - sz), 0)
            dy = np.maximum(np.maximum(y0 - p[1], p[1] - y0 - sz), 0)
            dmin = np.minimum(dmin, np.hypot(dx, dy))
        return dmin
    for l in range(L + qd):
        if l == L and out:      # the lattice's own cells are done: all of them go on to the integration grading
            x0, y0, sz = [np.concatenate([o[k] for o in out] + [v]) for k, v in enumerate((x0, y0, sz))]
            out = []
        if l < L and seg:       # windows about the body's centre line: cells within radius + their own diagonal of it
            xc, yc = x0 + sz / 2, y0 + sz / 2
            split = body.dseg(xc, yc) < radii[l] + 0.75 * sz
        else:
            split = dist(C) < radii[l] + pad * sz / 2 if l < L else dist(Q) < sz
        out.append((x0[~split], y0[~split], sz[~split]))
        xs, ys, ss = x0[split], y0[split], sz[split] / 2
        x0 = np.concatenate([xs, xs + ss, xs, xs + ss]); y0 = np.concatenate([ys, ys, ys + ss, ys + ss])
        sz = np.concatenate([ss] * 4)
    out.append((x0, y0, sz))
    return [np.concatenate([o[k] for o in out]) for k in range(3)]


def points(body, lv, ng):
    """Gauss points of the wet part of every cell: strips in x between the outline's breaks (its own extremes and
    its crossings of the cell's lower and upper edge), then the wet intervals in y."""
    x0, y0, sz = lv
    extra = None
    if body.kind == "wavy":
        dx = np.maximum(np.maximum(x0 - body.cx, body.cx - x0 - sz), 0); dy = np.maximum(np.maximum(y0 - body.cy, body.cy - y0 - sz), 0)
        dmin = np.hypot(dx, dy)
        dmax = np.hypot(np.maximum(np.abs(x0 - body.cx), np.abs(x0 + sz - body.cx)), np.maximum(np.abs(y0 - body.cy), np.abs(y0 + sz - body.cy)))
        rin, rout = body.a * (1 - abs(body.b)), body.a * (1 + abs(body.b))
        strip = (dmin < rout) & (dmax > rin)
        dry = dmax <= rin
        PX, PY, PW = [], [], []
        g3, w3 = np.polynomial.legendre.leggauss(3)
        g3 = (g3 + 1) / 2; w3 = w3 / 2
        for s_ in np.unique(sz[strip]):
            mm = strip & (sz == s_)
            k = int(np.ceil(s_ / body.sub))
            t = (np.arange(k)[:, None] + g3[None, :]).ravel() * (s_ / k); wt = np.tile(w3, k) * (s_ / k)
            Xs = (x0[mm][:, None, None] + t[None, :, None]) + 0 * t[None, None, :]
            Ys = (y0[mm][:, None, None] + t[None, None, :]) + 0 * t[None, :, None]
            Ws = np.broadcast_to(wt[None, :, None] * wt[None, None, :], Xs.shape)
            wet = (~body.solid(Xs, Ys)) & (Xs * Xs + Ys * Ys < body.Rw**2)
            PX.append(Xs[wet]); PY.append(Ys[wet]); PW.append(Ws[wet])
        extra = (np.concatenate(PX), np.concatenate(PY), np.concatenate(PW))
        keep = ~(strip | dry)
        x0, y0, sz = x0[keep], y0[keep], sz[keep]
    x1 = x0 + sz
    cand = [np.full(x0.shape, xb) for xb in body.xbreaks()]
    for yy in (y0, y0 + sz):
        r = np.sqrt(np.maximum(body.Rw**2 - yy * yy, 0))
        lo, hi = body.span(yy, 1)
        cand += [-r, r, lo, hi]
    Cn = np.array(cand).T
    Cn = np.where(np.isfinite(Cn), Cn, x0[:, None])
    Cn = np.clip(Cn, x0[:, None], x1[:, None])
    Cn = np.sort(np.concatenate([x0[:, None], Cn, x1[:, None]], axis=1), axis=1)
    xa, xb = Cn[:, :-1], Cn[:, 1:]
    m = xb - xa > 1e-14 * sz[:, None]
    ya = np.broadcast_to(y0[:, None], xa.shape)[m]; yb = np.broadcast_to((y0 + sz)[:, None], xa.shape)[m]
    xa, xb = xa[m], xb[m]
    g, w = np.polynomial.legendre.leggauss(ng)
    g = (g + 1) / 2; w = w / 2
    X = xa[:, None] + (xb - xa)[:, None] * g[None, :]
    WX = (xb - xa)[:, None] * w[None, :]
    yw = np.sqrt(np.maximum(body.Rw**2 - X * X, 0))
    blo, bhi = body.span(X, 0)
    ya, yb = ya[:, None], yb[:, None]
    PX, PY, PW = [], [], []
    for lo, hi in ((np.maximum(ya, -yw), np.minimum(np.minimum(yb, yw), blo)),
                   (np.maximum(np.maximum(ya, -yw), bhi), np.minimum(yb, yw))):
        ln = hi - lo
        mm = ln > 0
        ln = np.where(mm, ln, 0); lo = np.where(mm, lo, 0)
        Yp = lo[:, :, None] + ln[:, :, None] * g[None, None, :]
        Wp = (WX * ln)[:, :, None] * w[None, None, :]
        Xp = np.broadcast_to(X[:, :, None], Yp.shape)
        mm = Wp > 0
        PX.append(Xp[mm]); PY.append(Yp[mm]); PW.append(Wp[mm])
    if extra is not None:
        PX.append(extra[0]); PY.append(extra[1]); PW.append(extra[2])
    return np.concatenate(PX), np.concatenate(PY), np.concatenate(PW)


# ---------------- splines ----------------
def bs(t):
    b = np.array([(1 - t)**3 / 6, (3 * t**3 - 6 * t**2 + 4) / 6, (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6, t**3 / 6])
    d = np.array([-(1 - t)**2 / 2, (9 * t**2 - 12 * t) / 6, (-9 * t**2 + 6 * t + 3) / 6, t**2 / 2])
    dd = np.array([(1 - t), 3 * t - 2, -3 * t + 1, t])
    return b, d, dd


def chi(t, d=0, m=3):
    """Window (1 - t^2)^m for t < 1."""
    u = np.clip(1 - t * t, 0, None)
    if d == 0:
        return u**m
    if d == 1:
        return -2 * m * t * u**(m - 1)
    return -2 * m * u**(m - 1) + 4 * m * (m - 1) * t * t * u**(m - 2)


def solve(body, n, ox=0.0, oy=0.0, levels=0, r0=1.0, mu=4.0 / 3.0, win="smooth", sing=0, rho=1.0, ng=6, qd=16,
          eps=1e-12, lmin=1.0, cm=3, wc=0, wm=3, seg=0.0, sext=0.0, bc=0, info=None):
    """n cells a unit length. levels: most levels allowed; window radius r0 2^(-mu l); a level exists while its
    radius is at least lmin of its own cells. sing: wedge functions a corner (0, 1, 2), cut off at rho.
    Returns the 3 x 3 resistance (x, y, turn) and a dict."""
    h = 1.0 / n
    body.sext = sext        # windows about the centre line: the line made longer by sext at both ends
    radii = []
    for l in range(1, levels + 1):
        r = seg if seg > 0 else r0 * 2.0**(-mu * l)
        if r < lmin * h / 2**l or len(body.corners) == 0:
            break
        radii.append(r)
    L = len(radii)
    pad = 3.0 if win == "hard" else 0.0
    lv = leaves(body, h, ox, oy, radii, qd, pad, seg > 0)
    X, Y, Wq = points(body, lv, ng)
    P = len(X)
    jx, jy = J.xy(X, Y)
    wb = body.wbody(jx, jy); w0 = body.wwall(jx, jy)
    tot = wb + w0
    s = w0 / tot
    Bl = s * s * (3.0 - 2.0 * s)
    Wt = wb * w0 / tot
    G0 = Wt * Wt
    sq = np.sqrt(Wq)

    def rows(q):        # q: jet(s), shape (6, ...) -> the two strain rows
        return 2 * q[4], q[5] - q[3]

    rr, cc, vv = [], [], []
    ncol = 0
    nlev = []
    for l in range(L + 1):
        hl = h / 2**l
        if l == 0:
            idx = np.arange(P); G = G0.c
        else:
            eta = None
            if seg > 0:
                dj = body.dseg(jx, jy, True)
                t = dj.c[0] / seg
                eta = dj.f(chi(t, 0, wm), chi(t, 1, wm) / seg, chi(t, 2, wm) / seg**2)
            for p in (body.corners if seg <= 0 else []):
                rj = ((jx - p[0]) * (jx - p[0]) + (jy - p[1]) * (jy - p[1]) + 1e-300).sqrt()
                t = rj.c[0] / radii[l - 1]
                e = rj.f(chi(t, 0, wm), chi(t, 1, wm) / radii[l - 1], chi(t, 2, wm) / radii[l - 1]**2)
                eta = e if eta is None else eta + e
            if win == "smooth":
                idx = np.nonzero(eta.c[0] > 0)[0]
                G = (G0 * eta).c[:, idx]
            else:
                dm = np.min([np.hypot(X - p[0], Y - p[1]) for p in body.corners], axis=0)
                idx = np.nonzero(dm < radii[l - 1] + 3.0 * hl)[0]
                G = G0.c[:, idx]
        x, y = X[idx], Y[idx]
        kx = np.floor((x - ox) / hl).astype(np.int64); ky = np.floor((y - oy) / hl).astype(np.int64)
        bx, dx, ddx = bs((x - ox) / hl - kx); by, dy, ddy = bs((y - oy) / hl - ky)
        keys, R1, R2, RI = [], [], [], []
        for m in range(4):
            for q in range(4):
                N = bx[m] * by[q]; Nx = dx[m] * by[q] / hl; Ny = bx[m] * dy[q] / hl
                Nxx = ddx[m] * by[q] / hl**2; Nxy = dx[m] * dy[q] / hl**2; Nyy = bx[m] * ddy[q] / hl**2
                pxx = G[3] * N + 2 * G[1] * Nx + G[0] * Nxx
                pxy = G[4] * N + G[1] * Ny + G[2] * Nx + G[0] * Nxy
                pyy = G[5] * N + 2 * G[2] * Ny + G[0] * Nyy
                fi, fj = kx - 3 + m, ky - 3 + q
                ok = np.ones(len(x), bool)
                if l > 0 and win == "hard":      # a function exists if its centre is inside a window
                    fx, fy = ox + (fi + 2) * hl, oy + (fj + 2) * hl
                    ok = np.zeros(len(x), bool)
                    for p in body.corners:
                        ok |= np.hypot(fx - p[0], fy - p[1]) < radii[l - 1]
                keys.append(((fi + (1 << 30)) * (1 << 31) + fj + (1 << 30))[ok])
                R1.append((2 * pxy * sq[idx])[ok]); R2.append(((pyy - pxx) * sq[idx])[ok]); RI.append(idx[ok])
        keys = np.concatenate(keys)
        uq, inv = np.unique(keys, return_inverse=True)
        RI = np.concatenate(RI)
        rr += [RI, RI + P]; cc += [inv + ncol, inv + ncol]; vv += [np.concatenate(R1), np.concatenate(R2)]
        ncol += len(uq); nlev.append(len(uq))
    dense = []
    a1, a2 = rows(Bl.c)
    dense.append(np.concatenate([a1 * sq, a2 * sq]))            # the flux constant
    nsing = 0
    if sing and len(body.corners):
        be = 0.75 * np.pi
        modes = wedge_modes(be)[:sing]
        for p, an in zip(body.corners, body.bis):
            co, si = np.cos(an), np.sin(an)
            dxp, dyp = X - p[0], Y - p[1]
            lx, ly = J.xy(co * dxp + si * dyp, -si * dxp + co * dyp)
            r = (lx * lx + ly * ly + 1e-300).sqrt()
            m = r.c[0] < rho
            rv = r.c[0]; th = np.arctan2(ly.c[0], lx.c[0])
            z = np.zeros_like(rv)
            thj = J(np.array([th, -ly.c[0] / rv**2, lx.c[0] / rv**2, 2 * lx.c[0] * ly.c[0] / rv**4,
                              (ly.c[0]**2 - lx.c[0]**2) / rv**4, -2 * lx.c[0] * ly.c[0] / rv**4]))
            t = rv / rho
            cut = r.f(chi(t, 0, cm), chi(t, 1, cm) / rho, chi(t, 2, cm) / rho**2)
            for lam, fn in modes:
                rp = r.f(rv**(lam + 1), (lam + 1) * rv**lam, (lam + 1) * lam * rv**(lam - 1))
                S = (rp * thj.f(fn(lam, th, be), fn(lam, th, be, 1), fn(lam, th, be, 2)) * cut).rot(co, si)
                if bc:      # cut-off by the body's two far faces: a C5 step across the body's own width and length
                    xb = (jx - body.cx) * body.co + (jy - body.cy) * body.si
                    yb = (jy - body.cy) * body.co - (jx - body.cx) * body.si
                    sgx = np.sign((p[0] - body.cx) * body.co + (p[1] - body.cy) * body.si)
                    sgy = np.sign((p[1] - body.cy) * body.co - (p[0] - body.cx) * body.si)
                    for cj, half in ((xb * sgx, body.a), (yb * sgy, body.b)):
                        u = (cj + half) / (2 * half)
                        uv = np.clip(u.c[0], 0.0, 1.0)
                        st = 462 * uv**6 - 1980 * uv**7 + 3465 * uv**8 - 3080 * uv**9 + 1386 * uv**10 - 252 * uv**11
                        d1 = 2772 * uv**5 * (1 - uv)**5
                        d2 = 2772 * 5 * uv**4 * (1 - uv)**4 * (1 - 2 * uv)
                        S = S * u.f(st, d1, d2)
                if wc:      # cut-off by the other surface's own weight: blend of w0 / (w0 + r), zero with zero slope there
                    rg = ((jx - p[0]) * (jx - p[0]) + (jy - p[1]) * (jy - p[1]) + 1e-300).sqrt()
                    sg = w0 / (w0 + rg)
                    S = S * (sg * sg * (3.0 - 2.0 * sg))
                a1, a2 = rows(S.c)
                dense.append(np.concatenate([np.where(m, a1, 0) * sq, np.where(m, a2, 0) * sq]))
                nsing += 1
    Dd = sp.csc_matrix(np.array(dense).T)
    D = sp.hstack([sp.csc_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(2 * P, ncol)),
                   Dd]).tocsc()
    # the body's own motions: x, y, turn
    rx, ry = jx - body.cx, jy - body.cy
    rhs = []
    for rb in (jy, -jx, -0.5 * (rx * rx + ry * ry)):
        a1, a2 = rows((Bl * rb).c)
        rhs.append(np.concatenate([a1 * sq, a2 * sq]))
    F = np.array(rhs).T
    K = (D.T @ D).tocsc()
    dg = np.sqrt(K.diagonal())
    keep = dg > 0
    Sc = sp.diags(np.where(keep, 1 / np.where(keep, dg, 1), 0))
    Ks = (Sc @ K @ Sc + sp.diags(np.where(keep, eps, 1.0))).tocsc()
    b = -(Sc @ (D.T @ F))
    lu = spl.splu(Ks)
    xs = lu.solve(b)
    for _ in range(2):      # two corrections against the shift eps
        xs += lu.solve(b - (Ks - eps * sp.diags(keep.astype(float))) @ xs)
    U = D @ (Sc @ xs) + F
    Rm = U.T @ U
    out = dict(n=n, unknowns=int(keep.sum()), per_level=nlev, nsing=nsing, levels=L, points=int(P),
               area=float(Wq.sum()), resid=float(np.abs((Sc @ (D.T @ U))).max()))
    return Rm, out
