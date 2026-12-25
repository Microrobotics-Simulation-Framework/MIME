"""2-D cut-cell geometry from one list of wall stretches.

A body is a closed chain of panels (counter-clockwise).  Each panel is a map s in [-1, 1] -> (x, y).
Rule P: the panel is a polynomial fixed in the body frame (Chebyshev coefficients).
Rule T: the panel is the true arc; integrals by Gauss points in the arc's own parameter.
Lattice: unit cells, lines at the integers.  All numbers of all cells follow from the list of
stretches (panel, s_a, s_b, cell).  Complex poses are allowed (complex-step derivatives).
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from numpy.polynomial.legendre import leggauss

N = 20  # lattice cells a side; bodies sit near the middle
FT, CT = np.float64, np.complex128


def set_long():
    """Switch the pose-dependent arithmetic to extended precision (the body's coefficients stay doubles)."""
    global FT, CT
    FT, CT = np.longdouble, np.clongdouble


def gauss(m):
    x, w = leggauss(m)
    if FT is np.float64:
        return x, w
    x = x.astype(FT)
    for _ in range(3):                      # Newton on the Legendre polynomial, in extended precision
        p0, p1 = np.ones_like(x), x
        for k in range(2, m + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = m * (x * p1 - p0) / (x * x - 1)
        x = x - p1 / dp
    p0, p1 = np.ones_like(x), x
    for k in range(2, m + 1):
        p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    dp = m * (x * p1 - p0) / (x * x - 1)
    return x, 2 / ((1 - x * x) * dp * dp)


def lobatto(n):
    """n + 1 Gauss-Lobatto points on [-1, 1]."""
    if n == 1:
        return np.array([-1.0, 1.0])
    c = np.zeros(n + 1); c[n] = 1.0
    from numpy.polynomial import legendre as L
    r = L.legroots(L.legder(c))
    return np.concatenate(([-1.0], np.sort(r.real), [1.0]))


def bisect(f, lo, hi):
    """Vector bisection to neighbouring numbers; invariant: f(lo) < 0 <= f(hi) is assumed, not tested."""
    lo = np.array(lo, FT); hi = np.array(hi, FT)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        done = (mid == lo) | (mid == hi)
        if done.all():
            break
        up = f(mid) >= 0
        hi = np.where(up & ~done, mid, hi)
        lo = np.where(~up & ~done, mid, lo)
    return hi


def poly_real_roots(c):
    """Real roots in (-1, 1) of a real Chebyshev series where its sign changes; by the roots of its derivative."""
    c = np.asarray(c, float)
    if len(c) <= 1:
        return np.zeros(0)
    cr = poly_real_roots(C.chebder(c))
    pts = np.concatenate(([-1.0], cr, [1.0]))
    v = C.chebval(pts, c) >= 0
    out = []
    for k in range(len(pts) - 1):
        if v[k] != v[k + 1]:
            a, b = (pts[k], pts[k + 1]) if not v[k] else (pts[k + 1], pts[k])
            out.append(float(bisect(lambda s: C.chebval(s, c), [a], [b])[0]))
    return np.sort(np.array(out))


class Arc:
    """True elliptic arc in the body frame: centre + (a cos t, b sin t), t from t0 to t1."""
    def __init__(self, cx, cy, a, b, t0, t1):
        self.c = (cx, cy); self.a = a; self.b = b; self.t0 = t0; self.t1 = t1

    def body(self, s):
        t = 0.5 * (self.t0 + self.t1) + 0.5 * (self.t1 - self.t0) * s
        return self.c[0] + self.a * np.cos(t), self.c[1] + self.b * np.sin(t)

    def dbody(self, s):
        k = 0.5 * (self.t1 - self.t0)
        t = 0.5 * (self.t0 + self.t1) + k * s
        return -self.a * np.sin(t) * k, self.b * np.cos(t) * k

    def crit(self, phi, axis):
        # lattice coordinate = cos(phi) X - sin(phi) Y (axis 0) or sin(phi) X + cos(phi) Y (axis 1)
        ca, sa = np.cos(phi), np.sin(phi)
        A, B = (ca * self.a, -sa * self.b) if axis == 0 else (sa * self.a, ca * self.b)
        t = np.arctan2(B, A)  # A cos t + B sin t extreme at t, t + pi
        k = 0.5 * (self.t1 - self.t0); m = 0.5 * (self.t0 + self.t1)
        out = []
        for q in range(-4, 5):
            s = (t + q * np.pi - m) / k
            if -1 < s < 1:
                out.append(s)
        return np.sort(np.array(out))


class Poly:
    """Polynomial panel in the body frame (Chebyshev coefficients)."""
    def __init__(self, cx, cy):
        self.cx = np.asarray(cx); self.cy = np.asarray(cy)      # complex coefficients carry a rate of deformation
        # the derivative's coefficients in the working precision: in doubles they are the stored polynomial's
        # derivative only to rounding
        T = CT if np.iscomplexobj(self.cx) or np.iscomplexobj(self.cy) else FT
        self.dx = C.chebder(self.cx.astype(T)) if len(self.cx) > 1 else np.zeros(1)
        self.dy = C.chebder(self.cy.astype(T)) if len(self.cy) > 1 else np.zeros(1)
        self._crit = {}

    def body(self, s):
        return C.chebval(s, self.cx), C.chebval(s, self.cy)

    def dbody(self, s):
        return C.chebval(s, self.dx), C.chebval(s, self.dy)

    def crit(self, phi, axis):
        key = (float(phi), axis)
        if key not in self._crit:
            ca, sa = np.cos(phi), np.sin(phi)
            d = ca * self.dx.real - sa * self.dy.real if axis == 0 else sa * self.dx.real + ca * self.dy.real
            self._crit[key] = poly_real_roots(np.asarray(d, float))
        return self._crit[key]


class Wavy:
    """True wall r(t) = 2 (1 + 0.25 cos 5 t), t from t0 to t1 (only its points are used)."""
    def __init__(self, t0, t1):
        self.t0 = t0; self.t1 = t1

    def body(self, s):
        t = 0.5 * (self.t0 + self.t1) + 0.5 * (self.t1 - self.t0) * s
        r = 2.0 * (1 + 0.25 * np.cos(5 * t))
        return r * np.cos(t), r * np.sin(t)


def to_poly(arc, d):
    s = lobatto(d)
    X, Y = arc.body(s)
    return Poly(C.chebfit(s, X, d), C.chebfit(s, Y, d))


def seg(p, q):
    return Poly([0.5 * (p[0] + q[0]), 0.5 * (q[0] - p[0])], [0.5 * (p[1] + q[1]), 0.5 * (q[1] - p[1])])


def body(name, rule, d, K=4):
    """List of panels.  rule 'P': polynomials of degree d.  rule 'T': true arcs (straight sides stay polynomials)."""
    if name == 'disc':
        arcs = [Arc(0, 0, 2.3, 2.3, 2 * np.pi * k / K, 2 * np.pi * (k + 1) / K) for k in range(K)]
    elif name == 'ellipse':
        arcs = [Arc(0, 0, 4.0, 1.0, 2 * np.pi * k / K, 2 * np.pi * (k + 1) / K) for k in range(K)]
    elif name == 'box':
        a, b = 1.55, 0.85
        v = [(-a, -b), (a, -b), (a, b), (-a, b)]
        return [seg(v[k], v[(k + 1) % 4]) for k in range(4)]
    elif name == 'fin':
        Lc, sag = 3.4, 0.12
        rho = (Lc * Lc / 4 + sag * sag) / (2 * sag); al = np.arcsin(Lc / 2 / rho)
        arcs = [Arc(0, rho - sag, rho, rho, -np.pi / 2 - al, -np.pi / 2 + al),
                Arc(0, -(rho - sag), rho, rho, np.pi / 2 - al, np.pi / 2 + al)]
    elif name == 'wavy':
        # the "true" wall is its degree-40 interpolant on 8 panels (exact to rounding); rule T integrates THAT inexactly
        arcs = [Wavy(2 * np.pi * k / 8, 2 * np.pi * (k + 1) / 8) for k in range(8)]
        return [to_poly(a, 40 if rule == 'T' else d) for a in arcs]
    else:
        raise ValueError(name)
    return arcs if rule == 'T' else [to_poly(a, d) for a in arcs]


class Geo:
    """All numbers of all cells for one pose.  c = (cx, cy) and phi may be complex."""
    def __init__(self, panels, c, phi, m, plant=None, own_ends=False):
        self.own_ends = own_ends    # True: each panel judges its own end value (the wrong way, for the control)
        self.panels = panels; self.c = c; self.phi = phi; self.m = m
        self.ca, self.sa = np.cos(phi), np.sin(phi)
        self.car, self.sar = float(np.real(self.ca)), float(np.real(self.sa))
        self.xi, self.wi = gauss(m)
        self.cuts = []       # (panel, s, axis, line): every cut is made once, here
        self.stretches = []  # (panel, s_a, s_b, i, j)
        self.nflat = 0
        nv = len(panels)
        # joint k = start of panel k = end of panel k - 1: ONE pair of numbers for both panels
        self.joint = [self.xy(k, FT(-1.0)) for k in range(nv)]
        for k in range(nv):
            self._panel(k, plant)
        self._sums()

    # lattice-frame wall point and derivative on panel k (complex-safe)
    def xy(self, k, s):
        X, Y = self.panels[k].body(s)
        return self.c[0] + self.ca * X - self.sa * Y, self.c[1] + self.sa * X + self.ca * Y

    def dxy(self, k, s):
        X, Y = self.panels[k].dbody(s)
        return self.ca * X - self.sa * Y, self.sa * X + self.ca * Y

    def _coord(self, k, s, axis):
        return np.real(self.xy(k, s)[axis])

    def _panel(self, k, plant):
        p = self.panels[k]; nv = len(self.panels)
        phir = float(np.real(self.phi))
        roots = []
        for axis in (0, 1):
            cr = p.crit(phir, axis)
            pts = np.concatenate(([-1.0], cr, [1.0])).astype(FT)
            vals = np.array([self._coord(k, s, axis) for s in pts])
            if not self.own_ends:
                vals[0] = np.real(self.joint[k][axis]); vals[-1] = np.real(self.joint[(k + 1) % nv][axis])
            for q in range(len(pts) - 1):
                va, vb = vals[q], vals[q + 1]
                lo_v, hi_v = min(va, vb), max(va, vb)
                # lines X with lo_v < X <= hi_v : the two ends lie on different sides (side = v >= X)
                X = np.arange(np.floor(lo_v) + 1, np.floor(hi_v) + 1)
                if len(X) == 0:
                    continue
                a, b = (pts[q], pts[q + 1]) if va < vb else (pts[q + 1], pts[q])
                s = bisect(lambda t: self._coord(k, t, axis) - X, np.full(len(X), a), np.full(len(X), b))
                for sr, Xl in zip(s, X):
                    roots.append((FT(sr), axis, FT(Xl)))
        roots.sort()
        ss = []
        for (sr, axis, Xl) in roots:
            # the cut's rate along a complex pose (implicit derivative); the real part stays the bisection's number
            f = self.xy(k, sr)[axis] - Xl
            g = FT(np.real(self.dxy(k, sr)[axis]))
            if g != 0:
                sc = sr - 1j * np.imag(f) / g
            else:                      # the wall is exactly tangent here: the cut's rate does not exist
                sc = sr + 0j; self.nflat += 1
            if plant is not None and plant[0] == len(self.cuts):
                sc = sc + plant[1]                      # a planted move of the stored cut
            self.cuts.append([k, sc, axis, Xl])
            ss.append(sc)
        ends = [CT(-1.0)] + ss + [CT(1.0)]
        for q in range(len(ends) - 1):
            sa_, sb_ = ends[q], ends[q + 1]
            xm, ym = self.xy(k, 0.5 * (np.real(sa_) + np.real(sb_)))
            self.stretches.append((k, sa_, sb_, int(np.floor(np.real(xm))), int(np.floor(np.real(ym)))))

    def _sums(self):
        z = lambda: np.zeros((N, N), CT)
        I1x, I1y, Dy, Dx, Fl = z(), z(), z(), z(), z()
        self.npts = np.zeros((N, N), int)
        for (k, sa_, sb_, i, j) in self.stretches:
            half = 0.5 * (sb_ - sa_); s = 0.5 * (sa_ + sb_) + half * self.xi
            x, y = self.xy(k, s); xs, ys = self.dxy(k, s)
            w = self.wi * half
            xa, ya = self.xy(k, sa_); xb, yb = self.xy(k, sb_)
            I1x[i, j] += np.sum(w * (x - i) * ys)
            I1y[i, j] += -np.sum(w * (y - j) * xs)
            Dy[i, j] += yb - ya; Dx[i, j] += xb - xa
            # rotation about the centre: integral of (x - c) cross n dl = -1/2 change of |x - c|^2
            Fl[i, j] += -0.5 * ((xb - self.c[0]) ** 2 + (yb - self.c[1]) ** 2 - (xa - self.c[0]) ** 2 - (ya - self.c[1]) ** 2)
            self.npts[i, j] += self.m
        # dry length of the face x = i in row j: all wall beyond it in the row; same for y
        tail = lambda a, ax: np.flip(np.cumsum(np.flip(a, ax), ax), ax)
        self.Ldx = tail(Dy, 0)                       # [i, j]: left face of cell (i, j)
        self.Ldy = -tail(Dx, 1)                      # [i, j]: bottom face of cell (i, j)
        Ldx_r = np.concatenate((self.Ldx[1:], np.zeros((1, N))), 0)
        Ldy_t = np.concatenate((self.Ldy[:, 1:], np.zeros((N, 1))), 1)
        self.Ax = I1x + Ldx_r                        # body area in the cell by lines along x
        self.Ay = I1y + Ldy_t                        # by lines along y
        self.Dx, self.Dy, self.Fl = Dx, Dy, Fl
        self.cut = (self.npts > 0)

    def flux(self, U, om):
        """Rigid velocity (U, om about the centre) through each cell's wall, by the wall numbers."""
        return np.real(U[0] * self.Dy - U[1] * self.Dx + om * self.Fl)

    def check_cuts(self):
        """Each cut against its own definition; returns the misses over their own rounding floor."""
        out = []
        eps = np.finfo(float).eps
        for (k, sc, axis, Xl) in self.cuts:
            s = np.real(sc)
            v = self._coord(k, s, axis)
            g = abs(np.real(self.dxy(k, s)[axis]))
            floor = 8 * eps * (abs(Xl) + abs(np.real(self.c[axis])) + 5.0) + 4 * g * eps
            out.append(abs(v - Xl) / floor)
        return np.array(out)


def extremes(panels, phi):
    """Largest and smallest x and y of the body at angle phi, centre at the origin."""
    g = Geo.__new__(Geo); g.panels = panels; g.c = (0.0, 0.0); g.phi = phi
    g.ca, g.sa = np.cos(phi), np.sin(phi)
    v = [[], []]
    for k, p in enumerate(panels):
        for axis in (0, 1):
            pts = np.concatenate(([-1.0], p.crit(phi, axis), [1.0]))
            v[axis] += [float(g._coord(k, s, axis)) for s in pts]
    return max(v[0]), min(v[0]), max(v[1]), min(v[1])
