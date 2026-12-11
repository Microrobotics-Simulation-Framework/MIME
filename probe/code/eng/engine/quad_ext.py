"""quad_ext (eng84, wave 84): H80's read-out rules recomputed in 40 digits (Python decimal, no new package) and rounded once to
float, as named 'ext' arms outside h80/ (read-only). H80's own tables (numpy's leggauss, and its sph_rules built from them in
float) are the control arm 'h80'. The rules (eng83's inventory, SPIKE_W83_ENGINE section 9): Gauss-Legendre n 16, 24, 32, 41, 48
(H80's sph_rules and polar read-outs) and the ball and sphere of sph_rules (GL16 in r with r^2, GL24 in cos theta, the trapezoid
48 in phi; the sphere GL32 x trapezoid 64). None of them is on the engine's build path (only H80's read-outs call them).

Arm selection: set_h80_quad('ext' | 'h80') fills H80's sph_rules cache (s3h80._SPH) with the chosen tables and gives H80's
module a leggauss that returns the chosen tables for n >= 16; every n < 16 (the build's rules) is numpy's, untouched."""
from decimal import Decimal as D, getcontext, localcontext
import numpy as np
import numpy.polynomial.legendre as npl

PREC = 40
_GL = {}
READOUT_N = (16, 24, 32, 41, 48)


def _leg(n, x):
    p0, p1 = D(1), x
    for k in range(2, n + 1):
        p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    return p1, n * (x * p1 - p0) / (x * x - 1)


def gl40(n):
    """Gauss-Legendre nodes and weights in PREC digits: Newton on the Legendre recurrence from numpy's roots (work/quad_ref.py's
    routine); weights 2 / ((1 - x^2) P_n'(x)^2)"""
    if n not in _GL:
        with localcontext() as c:
            c.prec = PREC + 10; xs, ws = [], []
            for x0 in npl.leggauss(n)[0]:
                x = D(repr(float(x0)))
                for _ in range(60):
                    p, dp = _leg(n, x); x = x - p / dp
                p, dp = _leg(n, x); xs.append(x); ws.append(D(2) / ((1 - x * x) * dp * dp))
        _GL[n] = (xs, ws)
    return _GL[n]


def gl_ext(n):
    """float tables of gl40(n), each number rounded once"""
    xs, ws = gl40(n); return np.array([float(x) for x in xs]), np.array([float(w) for w in ws])


def pi40():
    """pi by the decimal module's documented series, in PREC + 10 digits"""
    with localcontext() as c:
        c.prec = PREC + 12; three = D(3); lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
        while s != lasts:
            lasts = s; n, na = n + na, na + 8; d, da = d + da, da + 32; t = (t * n) / d; s += t
    return s


def _cos_sin(x):
    """cos and sin of a Decimal by their Taylor series (the decimal module's recipes), argument reduced to [-pi, pi]"""
    with localcontext() as c:
        c.prec = PREC + 15; P = pi40(); x = x - 2 * P * (x / (2 * P)).to_integral_value()
        i, lasts, cs, fact, num, sign = 0, 0, D(1), 1, D(1), 1
        while cs != lasts:
            lasts = cs; i += 2; fact *= i * (i - 1); num *= x * x; sign *= -1; cs += num / fact * sign
        i, lasts, sn, fact, num, sign = 1, 0, x, 1, x, 1
        while sn != lasts:
            lasts = sn; i += 2; fact *= i * (i - 1); num *= x * x; sign *= -1; sn += num / fact * sign
    return cs, sn


def sph_rules_ext(nr=16, nmu=24, nph=48, nmus=32, nphs=64):
    """H80's sph_rules (same layout and order: meshgrid 'ij' over (r, mu, phi); the sphere over (mu, phi)) with every point
    coordinate and weight computed in PREC digits and rounded once"""
    with localcontext() as c:
        c.prec = PREC + 10; P = pi40()
        xr, wr = gl40(nr); r = [(x + 1) / 2 for x in xr]; wr = [w / 2 * rr * rr for w, rr in zip(wr, r)]
        mu, wm = gl40(nmu); st = [(1 - m * m).sqrt() for m in mu]
        cph = [_cos_sin(2 * P * k / nph) for k in range(nph)]; wph = 2 * P / nph
        Qv, Wv = [], []
        for i in range(nr):
            for j in range(nmu):
                for k in range(nph):
                    cs, sn = cph[k]
                    Qv.append((r[i] * mu[j], r[i] * st[j] * cs, r[i] * st[j] * sn)); Wv.append(wr[i] * wm[j] * wph)
        mus, wms = gl40(nmus); st2 = [(1 - m * m).sqrt() for m in mus]; cps = [_cos_sin(2 * P * k / nphs) for k in range(nphs)]
        wps = 2 * P / nphs; Ns, Ws = [], []
        for j in range(nmus):
            for k in range(nphs):
                cs, sn = cps[k]; Ns.append((mus[j], st2[j] * cs, st2[j] * sn)); Ws.append(wms[j] * wps)
    f = lambda L: np.array([[float(v) for v in t] for t in L]); g = lambda L: np.array([float(v) for v in L])
    return [f(Qv), g(Wv), f(Ns), g(Ws)]


class _NplShim:
    """H80's module-level `npl` under the ext arm: leggauss(n) is gl_ext(n) for n >= 16 (the read-outs), numpy's below"""

    def __init__(self, kind):
        self.kind = kind

    def leggauss(self, n):
        return gl_ext(n) if (self.kind == 'ext' and n >= 16) else npl.leggauss(n)

    def __getattr__(self, k):
        return getattr(npl, k)


_H80_SPH = {}


def set_h80_quad(kind='ext'):
    """select H80's read-out tables: 'ext' (40 digits, rounded once) or 'h80' (H80's own, the control). H80's file is not touched:
    the arm fills its sph_rules cache and sets its module's npl to a shim (numpy's own module under 'h80')."""
    from . import core as _core
    m = _core.m
    if 'h80' not in _H80_SPH:
        m.npl = npl; m._SPH.clear(); _H80_SPH['h80'] = [a.copy() for a in m.sph_rules()]
    if kind == 'ext' and 'ext' not in _H80_SPH:
        _H80_SPH['ext'] = sph_rules_ext()
    m._SPH.clear(); m._SPH.extend(_H80_SPH[kind]); m.npl = _NplShim('ext') if kind == 'ext' else npl
    return kind
