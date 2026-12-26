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
# ---- more functions of the distance W: letters l (W^2 log W), m (W^2 log^2 W), n (W^3), o (W^4), e (W^2 / (1 + W / d)), f, i .. with d = SC[...]
LET = 'lmnoefij'; pot.POW = 'wgbkqrs'+LET; SC = [.03, .1, .3, 1.]
def radial(c, W):
    """value, slope, half second slope over W of W^2 x factor"""
    if c in 'lm':
        L = np.log(W); return (W**2*L, W*(2*L+1), (2*L+3)/2) if c == 'l' else (W**2*L**2, 2*W*L*(L+1), L**2+3*L+1)
    if c in 'no': k = 3 if c == 'n' else 4; return W**k, k*W**(k-1), k*(k-1)/2*W**(k-2)
    d = SC['efij'.index(c)]; q = 1/(1+W/d); return W**2*q, 2*W*q-W**2*q*q/d, q-2*W*q*q/d+W**2*q**3/d**2
def shapes_more(Pc, M, bod, cen, sel):
    sel = np.asarray(sel); a = sel < 63
    if a.all(): return S0(Pc, M, bod, cen, sel)
    lo = np.unique(np.r_[sel[a], sel[~a] % 9]); H, o, w, k = S0(Pc, M, bod, cen, lo); W = kn.rec(Pc.sum(0), 10); W2 = np.empty((6, W.shape[1])); kn.mul(W[:6].copy(), W[:6].copy(), W2, 6); I = kn.rec(W2, 6); out = np.empty((len(sel), 6, W.shape[1])); t = np.empty_like(W2); A = {}
    for i, z in enumerate(sel):
        j = o[np.searchsorted(lo, z if z < 63 else z % 9)]
        if z < 63: out[i] = j; continue
        c = LET[z//9-7]
        if c not in A:                              # factor / W^2: the lower shapes carry W^2 already
            g, g1, g2 = radial(c, W[0]); F = np.stack([g, g1*W[1], g1*W[2], g1*W[3]+g2*W[1]**2, g1*W[4]+2*g2*W[1]*W[2], g1*W[5]+g2*W[2]**2]); kn.mul(F, I, t, 6); A[c] = t.copy()
        kn.mul(j, A[c], t, 6); out[i] = t
    return H, out, w, k
kn.shapes = shapes_more
def reset(): kn.shapes = shapes_more; mouth.weights = W0
def scale(v, h=1.):
    """lengths of the added functions: cell / v, cell / v^2, cell / v^3, .."""
    for j in range(4): SC[j] = h*v**-(j+1)
def shift(v): SC[:] = [z*v for z in SC]
WORDS.update(sc=scale, shift=shift)
