"""value, slope, second slopes at points; smooth steps; cubic splines on graded knots"""
import numpy as np
VO = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]                 # order of second derivatives
VI = np.zeros((3, 3), int)
for i_, (a_, b_) in enumerate(VO): VI[a_, b_] = VI[b_, a_] = i_
EPS = np.zeros((3, 3, 3))
for i_, j_, k_ in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): EPS[i_, j_, k_] = 1; EPS[i_, k_, j_] = -1
SC = np.array([2**.5]*3+[2.]*3)                                       # rows whose squares sum to 2 eps:eps
G = np.zeros((6, 3, 6))                                               # strain row r of potential k from second derivative h
for r_, (i_, l_) in enumerate(VO):
    for j_ in range(3):
        for k_ in range(3):
            G[r_, k_, VI[j_, l_]] += .5*EPS[i_, j_, k_]*SC[r_]; G[r_, k_, VI[j_, i_]] += .5*EPS[l_, j_, k_]*SC[r_]
def sp(a, b):
    """a b^T + b a^T in the order VO"""
    return np.stack([a[:, i]*b[:, j]+a[:, j]*b[:, i] for i, j in VO], 1)
class J:
    """value, slope, second derivatives at many points"""
    def __init__(s, v, g, H): s.v, s.g, s.H = v, g, H
    def __add__(s, o): return J(s.v+o.v, s.g+o.g, s.H+o.H) if isinstance(o, J) else J(s.v+o, s.g, s.H)
    __radd__ = __add__
    def __neg__(s): return J(-s.v, -s.g, -s.H)
    def __sub__(s, o): return s+(-o)
    def __rsub__(s, o): return -s+o
    def __mul__(s, o):
        if not isinstance(o, J): return J(s.v*o, s.g*o, s.H*o)
        return J(s.v*o.v, s.v[:, None]*o.g+o.v[:, None]*s.g, s.v[:, None]*o.H+o.v[:, None]*s.H+sp(s.g, o.g))
    __rmul__ = __mul__
    def f(s, v, d, dd): return J(v, d[:, None]*s.g, d[:, None]*s.H+.5*dd[:, None]*sp(s.g, s.g))
    def inv(s): return s.f(1/s.v, -1/s.v**2, 2/s.v**3)
    def sqrt(s): q = np.sqrt(s.v); return s.f(q, .5/q, -.25/q**3)
def step(x, a, b, deg):
    """0 below a, 1 above b (numbers); deg 1 has a kink at its ends (planted fault), 3, 5, 7 smooth"""
    t = np.clip((x.v-a)/(b-a), 0, 1); q = 1/(b-a); i = (t > 0) & (t < 1)
    if deg == 1: v, d, e = t, i*1., 0*t
    if deg == 3: v, d, e = t*t*(3-2*t), 6*t*(1-t), (6-12*t)*i
    if deg == 5: v, d, e = t**3*(10-15*t+6*t*t), 30*t*t*(1-t)**2, 60*t*(1-t)*(1-2*t)
    if deg == 7: v, d, e = t**4*(35-84*t+70*t*t-20*t**3), 140*t**3*(1-t)**3, 420*t*t*(1-t)**2*(1-2*t)
    return x.f(v, d*q, e*q*q)
class Spl:
    """cubic B-splines on clamped knots; read(x) gives value, first, second derivative of the functions in reach"""
    def __init__(s, br):
        s.b = np.asarray(br, float); s.nc = len(s.b)-1; s.n = s.nc+3; t = np.r_[[s.b[0]]*3, s.b, [s.b[-1]]*3]; s.C = np.zeros((s.nc, 4, 4))
        from scipy.interpolate import BSpline
        for i in range(s.n):
            f = BSpline.basis_element(t[i:i+5], extrapolate=False)
            for c in range(max(0, i-3), min(s.nc, i+1)):
                h = s.b[c+1]-s.b[c]; x = s.b[c]+h*np.array([.1, .35, .65, .9]); s.C[c, i-c] = np.polyfit((x-s.b[c])/h, f(x), 3)[::-1]
        s.h = np.diff(s.b)
    def read(s, x):
        c = np.clip(np.searchsorted(s.b, x, 'right')-1, 0, s.nc-1); i0, i1 = c.min(), c.max()+4; h = s.h[c]; u = (x-s.b[c])/h; C = s.C[c]; o = 0*u
        out = np.zeros((3, len(x), i1-i0)); q = np.arange(len(x))[:, None]; k = (c-i0)[:, None]+np.arange(4)
        out[0][q, k] = np.einsum('qap,pq->qa', C, np.array([o+1, u, u*u, u**3]))
        out[1][q, k] = np.einsum('qap,pq->qa', C, np.array([o, o+1, 2*u, 3*u*u])/h)
        out[2][q, k] = np.einsum('qap,pq->qa', C, np.array([o, o, o+2, 6*u])/h**2)
        return out, np.arange(i0, i1)
def gl(n): x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2
def grow(h0, h1, r, L, flat=0.):
    """break points from 0 to L: cells h0 up to `flat`, then growing by r up to h1"""
    b = [0.]; h = h0
    while b[-1] < L-1e-9: b.append(b[-1]+h); h = h if b[-1] < flat-1e-9 else min(h1, h*r)
    b = np.array(b)
    if len(b) > 2 and L-b[-2] < .5*(b[-1]-b[-2]): b = b[:-1]
    k = np.searchsorted(b, flat+1e-9)-1 if flat > 0 else 0
    f = b[k]; return np.r_[b[:k], f+(b[k:]-f)*(L-f)/(b[-1]-f)]
