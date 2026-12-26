"""Changed copies of single parts of the potential form, switched by name."""
import numpy as np, zpot_kern as kn, zpot_space as pot, mouth
from numba import njit
S0 = kn.shapes; W0 = mouth.weights
def reset(): kn.shapes = S0; mouth.weights = W0
@njit(cache=True)
def shares(Pc, W, deg):
    nc = len(Pc); n = W.shape[1]; H = np.empty((nc, 6, n)); s = np.empty((6, n)); t = np.empty((6, n)); w = np.empty((6, n)); c = np.empty((6, n)); tot = np.zeros((6, n))
    for k in range(nc):
        kn.mul(Pc[k], W, s, 6); kn.mul(s, s, t, 6)
        if deg == 2: H[k] = t
        else:
            kn.mul(t, s, c, 6); w[:] = 6*t-15*s; w[0] += 10; kn.mul(c, w, H[k], 6)
        tot += H[k]
    q = kn.rec(tot, 6)
    for k in range(nc): kn.mul(H[k], q, s, 6); H[k] = s
    return H
def lift(v):
    """share of a curve: s^3 (10 - 15 s + 6 s^2) for v = 5 instead of s^2 (3 - 2 s); v = 2: s^2, scaled to sum one"""
    def f(Pc, M, bod, cen, sel): H, o, a, b = S0(Pc, M, bod, cen, sel); W = kn.rec(Pc.sum(0), 10); return shares(Pc, W[:6].copy(), int(v)), o, a, b
    kn.shapes = f
def blend(v):
    """cells handed over within v of a quarter cell each side instead of the whole quarter"""
    def weights(X, h, i):
        I, a = divmod(i, 4); o = np.ones_like(X); z = 0*o
        if a in (1, 2): return [(I, (o, z, z))]
        e = I+(a == 3); t = (X/h-e)/(.5*v)+.5; q = (t > 0) & (t < 1); t = np.clip(t, 0, 1); S = 3*t**2-2*t**3; A = 6*t*(1-t)/(.5*v*h)*q; B = (3-6*t)/(.5*v*h)**2*q; return [(e-1, (1-S, -A, -B)), (e, (S, A, B))]
    mouth.weights = weights
WORDS = dict(lift=lift, blend=blend)
