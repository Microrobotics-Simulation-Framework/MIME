"""reference values (mu 1, speed 1): cylinder of radius 6 moving normal to a plane in a half plane, exact; slab by Reynolds' equation with its round ends"""
import mpmath as mp
def cyl(g, R=6): mp.mp.dps = 40; a = mp.acosh(1 + mp.mpf(g) / R); r = float(4 * mp.pi / (a - mp.tanh(a))); mp.mp.dps = 160; return r
def lub(g, R=6.): return float(3 * mp.pi * mp.sqrt(2) * (R / g) ** 1.5)
def flat(g, a=4., t=1.):
    import numpy as np; from scipy.integrate import quad
    hh = lambda x: g + t - np.sqrt(max(t * t - (x - a) ** 2, 0.)); f = lambda x: 12 * x * x / hh(x) ** 3; b = np.sqrt(2 * t * g)
    return 2 * (12 * a ** 3 / 3 / g ** 3 + quad(f, a, a + t * (1 - 1e-9), epsabs=0, epsrel=1e-11, limit=400, points=[p for p in (a + .1 * b, a + b, a + 10 * b) if p < a + t])[0])
