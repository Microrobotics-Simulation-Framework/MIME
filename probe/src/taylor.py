"""taylor.py: polynomials of degree 3 in (x, y) about each point, as arrays (10, n). Exact first and second derivatives of any formula."""
import numpy as np
EX = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
IX = {e: i for i, e in enumerate(EX)}
MUL = [(i, j, IX[(a[0] + b[0], a[1] + b[1])]) for i, a in enumerate(EX) for j, b in enumerate(EX) if sum(a) + sum(b) <= 3]
class T:
    __array_priority__ = 100
    def __init__(s, c): s.c = c
    @staticmethod
    def xy(X):
        n = len(X); a = np.zeros((10, n)); b = np.zeros((10, n)); a[0] = X[:, 0]; a[1] = 1; b[0] = X[:, 1]; b[2] = 1
        return T(a), T(b)
    def _t(s, o):
        if isinstance(o, T): return o
        c = np.zeros_like(s.c); c[0] = o; return T(c)
    def __add__(s, o): return T(s.c + s._t(o).c)
    __radd__ = __add__
    def __neg__(s): return T(-s.c)
    def __sub__(s, o): return T(s.c - s._t(o).c)
    def __rsub__(s, o): return T(s._t(o).c - s.c)
    def __mul__(s, o):
        if not isinstance(o, T): return T(s.c * o)
        r = np.zeros_like(s.c)
        for i, j, k in MUL: r[k] += s.c[i] * o.c[j]
        return T(r)
    __rmul__ = __mul__
    def f(s, f0, f1, f2, f3):
        """g(s) from g and its three derivatives at the value."""
        d = T(s.c.copy()); d.c[0] = 0; d2 = d * d; d3 = d2 * d
        r = f1 * d.c + (f2 / 2) * d2.c + (f3 / 6) * d3.c; r[0] = f0; return T(r)
    def pow(s, p):
        v = s.c[0]; return s.f(v**p, p * v**(p - 1), p * (p - 1) * v**(p - 2), p * (p - 1) * (p - 2) * v**(p - 3))
    def inv(s): return s.pow(-1.0)
    def sqrt(s): return s.pow(0.5)
    def dx(s):
        """slope, right to degree 2."""
        r = np.zeros_like(s.c)
        for (a, b), i in IX.items():
            if a > 0: r[IX[(a - 1, b)]] = a * s.c[i]
        return T(r)
    def dy(s):
        r = np.zeros_like(s.c)
        for (a, b), i in IX.items():
            if b > 0: r[IX[(a, b - 1)]] = b * s.c[i]
        return T(r)
    def d2(s): c = s.c; return np.stack([c[0], c[1], c[2], 2 * c[3], c[4], 2 * c[5]])     # value, x, y, xx, xy, yy
def where(m, a, b): return T(np.where(m, a.c, b.c))
def poly(s, co, lo, hi, vlo, vhi):
    """polynomial with coefficients co (lowest first), constant outside [lo, hi] of its argument."""
    v = s.c[0]; P = np.polynomial.Polynomial(co); ins = (v > lo) & (v < hi)
    z = np.where(ins, v, lo); g = [np.where(ins, P.deriv(k)(z) if k else P(z), 0.0) for k in range(4)]
    g[0] = np.where(v <= lo, vlo, np.where(v >= hi, vhi, g[0])); return s.f(*g)
def H3(s): return poly(s, [0, 0, 3, -2], 0, 1, 0., 1.)                 # cubic step: the flow of a thin film
def H5(s): return poly(s, [0, 0, 0, 10, -15, 6], 0, 1, 0., 1.)         # smoother step: the fade to the room
