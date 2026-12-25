"""Exact 2-D reference for a body of polynomial panels cut by the unit lattice.

All numbers are exact rationals (the panels' coefficients and the pose are doubles, so dyadic); the cuts are
bracketed to 2^-K.  Dry face lengths are taken from the cuts ON each lattice line (clipped lengths), areas by
exact antiderivatives over the stretches between cuts.  Cells are half-open: a point on a line belongs to the
upper cell (side = value >= X), a face is the line approached from below.
"""
from fractions import Fraction as Fr
import math
import numpy as np

K = 150
ONE = 1 << K


def cheb2mono(c):
    c = [Fr(float(x)) for x in c]
    n = len(c); out = [Fr(0)] * n
    Tp, Tc = [Fr(1)], [Fr(0), Fr(1)]
    for i, t in enumerate(Tp):
        out[i] += c[0] * t
    if n > 1:
        for i, t in enumerate(Tc):
            out[i] += c[1] * t
    for k in range(2, n):
        Tn = [Fr(0)] + [2 * t for t in Tc]
        for i, t in enumerate(Tp):
            Tn[i] -= t
        for i, t in enumerate(Tn):
            out[i] += c[k] * t
        Tp, Tc = Tc, Tn
    return out


def pev(p, s):
    a = Fr(0)
    for c in reversed(p):
        a = a * s + c
    return a


def pder(p):
    return [k * p[k] for k in range(1, len(p))] or [Fr(0)]


def pint(p):
    return [Fr(0)] + [p[k] / (k + 1) for k in range(len(p))]


def pmul(p, q):
    r = [Fr(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                r[i + j] += a * b
    return r


def padd(p, q, a=1, b=1):
    n = max(len(p), len(q)); r = [Fr(0)] * n
    for i, c in enumerate(p):
        r[i] += a * c
    for i, c in enumerate(q):
        r[i] += b * c
    return r


def to_int(p):
    e = [c.denominator.bit_length() - 1 for c in p]; E = max(e)
    return [c.numerator << (E - ei) for c, ei in zip(p, e)]


def side_int(pi, n):
    """True where p(n / 2^K) >= 0."""
    d = len(pi) - 1; acc = pi[d]
    for i in range(d - 1, -1, -1):
        acc = acc * n + (pi[i] << (K * (d - i)))
    return acc >= 0


def trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def crit_points(p):
    """Points of [-1, 1] (as integers n, s = n / 2^K) between which p is monotone: the side changes of p'."""
    p = trim(p)
    if len(p) <= 2:
        return []
    dp = pder(p)
    return [n for n, _ in changes(dp, crit_points(dp))]


def changes(p, crit, shift=None):
    """Side changes of p (- shift) on [-1, 1]: list of (n, dirn), dirn = +1 where it goes from < 0 to >= 0."""
    q = trim(p)
    if shift is not None:
        q = list(q); q[0] = q[0] - shift
    pi = to_int(q)
    pts = [-ONE] + list(crit) + [ONE]
    sd = [side_int(pi, n) for n in pts]
    out = []
    for k in range(len(pts) - 1):
        if sd[k] != sd[k + 1]:
            lo, hi = pts[k], pts[k + 1]          # the returned point is always on the >= side
            up = sd[k + 1]
            a, b = (lo, hi) if up else (hi, lo)  # a: < 0 side, b: >= 0 side
            while abs(b - a) > 1:
                m = (a + b) // 2
                if side_int(pi, m):
                    b = m
                else:
                    a = m
            out.append((b, 1 if up else -1))
    return out


class Ref:
    """Exact numbers of all cells: chains = list of bodies, each a list of (cx coefficients, cy coefficients) in Chebyshev form."""
    def __init__(self, chains, c, ca, sa, N=20):
        self.N = N
        z = lambda: np.full((N, N), Fr(0), dtype=object)
        self.I1x, self.I1y, self.Dx, self.Dy, self.Ldx, self.Ldy = z(), z(), z(), z(), z(), z()
        self.wall = np.zeros((N, N), bool); self.ncut = 0
        cx, cy, ca, sa = Fr(float(c[0])), Fr(float(c[1])), Fr(float(ca)), Fr(float(sa))
        for panels in chains:
            for (PXc, PYc) in panels:
                PX, PY = cheb2mono(PXc), cheb2mono(PYc)
                x = padd(PX, PY, ca, -sa); x[0] += cx
                y = padd(PX, PY, sa, ca); y[0] += cy
                self._panel(x, y)
        self.Ax = z(); self.Ay = z()
        for i in range(N):
            for j in range(N):
                self.Ax[i, j] = self.I1x[i, j] + (self.Ldx[i + 1, j] if i + 1 < N else 0)
                self.Ay[i, j] = self.I1y[i, j] + (self.Ldy[i, j + 1] if j + 1 < N else 0)

    def _panel(self, x, y):
        N = self.N
        cuts = []
        for axis, p, o in ((0, x, y), (1, y, x)):
            cr = crit_points(p)
            pts = [-ONE] + cr + [ONE]
            vals = [pev(p, Fr(n, ONE)) for n in pts]
            lo, hi = min(vals), max(vals)
            for X in range(math.floor(lo) + 1, math.floor(hi) + 1):
                for n, dirn in changes(p, cr, shift=X):
                    s = Fr(n, ONE); t = pev(o, s)
                    cuts.append((s, axis, X, dirn)); self.ncut += 1
                    # dry lengths of the faces on this line
                    L = self.Ldx if axis == 0 else self.Ldy
                    sg = -dirn if axis == 0 else dirn
                    ft = math.floor(t)
                    for q in range(0, min(ft, N)):
                        if axis == 0:
                            L[X, q] += sg
                        else:
                            L[q, X] += sg
                    if 0 <= ft < N:
                        if axis == 0:
                            L[X, ft] += sg * (t - ft)
                        else:
                            L[ft, X] += sg * (t - ft)
        cuts.sort(key=lambda u: u[0])
        ends = [Fr(-1)] + [u[0] for u in cuts] + [Fr(1)]
        Gx = pint(pmul(x, pder(y))); Gy = pint(pmul(y, pder(x)))
        for a, b in zip(ends[:-1], ends[1:]):
            if b <= a:
                continue
            m = (a + b) / 2
            i, j = math.floor(pev(x, m)), math.floor(pev(y, m))
            xa, xb, ya, yb = pev(x, a), pev(x, b), pev(y, a), pev(y, b)
            self.I1x[i, j] += pev(Gx, b) - pev(Gx, a) - i * (yb - ya)
            self.I1y[i, j] += -(pev(Gy, b) - pev(Gy, a) - j * (xb - xa))
            self.Dx[i, j] += xb - xa; self.Dy[i, j] += yb - ya
            if b - a > Fr(1, 1 << 100):
                self.wall[i, j] = True


def fl(a):
    """Object array of rationals -> doubles."""
    return np.array([[float(v) for v in r] for r in a])


def diff(w, r):
    """Exact difference (double array - rational array), as doubles."""
    return np.array([[float(Fr(float(w[i, j])) - r[i, j]) for j in range(r.shape[1])] for i in range(r.shape[0])])
