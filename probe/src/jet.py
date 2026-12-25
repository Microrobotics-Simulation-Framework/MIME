"""truncated Taylor series in two variables, arrays of points"""
import numpy as np

_M = {}


def idx(n):
    if n not in _M:
        I = [(i, k - i) for k in range(n + 1) for i in range(k, -1, -1)]
        P = {p: a for a, p in enumerate(I)}
        T = [[(P[(p[0] - i, p[1] - j)], P[(i, j)]) for i in range(p[0] + 1) for j in range(p[1] + 1)] for p in I]
        _M[n] = (I, P, T)
    return _M[n]


class T:
    __slots__ = ('c', 'n')

    def __init__(s, c, n):
        s.c = c; s.n = n

    def __add__(a, b):
        if isinstance(b, T):
            return T(a.c + b.c, a.n)
        c = a.c.copy(); c[0] += b; return T(c, a.n)
    __radd__ = __add__

    def __neg__(a):
        return T(-a.c, a.n)

    def __sub__(a, b):
        return a + (-b)

    def __rsub__(a, b):
        return (-a) + b

    def __mul__(a, b):
        if not isinstance(b, T):
            return T(a.c * b, a.n)
        t = idx(a.n)[2]; o = np.empty_like(a.c)
        for k, l in enumerate(t):
            o[k] = sum(a.c[p] * b.c[q] for p, q in l)
        return T(o, a.n)
    __rmul__ = __mul__

    def comp(a, f):
        """f: Taylor coefficients of the outer function at a.v"""
        d = T(a.c.copy(), a.n); d.c[0] = 0
        r = T(np.zeros_like(a.c), a.n); r.c[0] = f[a.n]
        for k in range(a.n - 1, -1, -1):
            r = r * d; r.c[0] += f[k]
        return r

    def pw(a, p):
        v = a.c[0]; f = [v ** p]
        for k in range(1, a.n + 1):
            f.append(f[-1] * (p - k + 1) / k / v)
        return a.comp(f)

    def inv(a):
        return a.pw(-1.0)

    def dx(a):
        I, P, _ = idx(a.n); m = idx(a.n - 1)[0]
        return T(np.stack([(i + 1) * a.c[P[(i + 1, j)]] for i, j in m]), a.n - 1)

    def dy(a):
        I, P, _ = idx(a.n); m = idx(a.n - 1)[0]
        return T(np.stack([(j + 1) * a.c[P[(i, j + 1)]] for i, j in m]), a.n - 1)

    def cut(a, n):
        return T(a.c[:len(idx(n)[0])], n)

    @property
    def v(a): return a.c[0]


def var(x, y, n):
    m = len(idx(n)[0]); X = np.zeros((m, len(x))); Y = np.zeros((m, len(x)))
    X[0] = x; Y[0] = y; X[1] = 1; Y[2] = 1
    return T(X, n), T(Y, n)


def where(m, a, b):
    return T(np.where(m, a.c, b.c), a.n)
