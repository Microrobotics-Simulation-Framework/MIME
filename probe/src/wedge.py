"""wedge eigenfunctions of the biharmonic problem (fluid angle 2 beta, angle from the bisector) and the smooth window"""
import numpy as np, scipy.optimize as so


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


def chi(t, d=0, m=3):
    """Window (1 - t^2)^m for t < 1."""
    u = np.clip(1 - t * t, 0, None)
    if d == 0:
        return u**m
    if d == 1:
        return -2 * m * t * u**(m - 1)
    return -2 * m * u**(m - 1) + 4 * m * (m - 1) * t * t * u**(m - 2)


