"""even source over a polygon: how a change of total volume of one stuff is felt by stuffs that keep theirs"""
import math, numpy as np
from .outline import cr
class Source:
    """even source over a polygon, volume rate 1: speed, slopes, and outside the polygon the speed as an analytic function with two slopes"""
    def __init__(s, P): q = np.roll(P, -1, 0); s.A = .5*cr(P, q).sum(); s.z0 = P[:, 0]+1j*P[:, 1]; s.z1 = np.roll(s.z0, -1); d = s.z1-s.z0; s.a = np.conj(d)/d; s.b = np.conj(s.z0)-s.a*s.z0; s.d = d; s.f = 1/(2j*2*math.pi*s.A)
    def w(s, X, n=2):
        z = (X[:, 0]+1j*X[:, 1])[:, None]; u, v = 1/(z-s.z0), 1/(z-s.z1); lam = np.log(v/u*0+(z-s.z0)/(z-s.z1)); k = s.a*z+s.b; o = [s.f*(-s.a*s.d+k*lam).sum(1), s.f*(s.a*lam+k*(u-v)).sum(1)]
        if n > 1: o.append(s.f*(2*s.a*(u-v)-k*(u*u-v*v)).sum(1))
        return o
    def vel(s, X, inside): W, W1 = s.w(X, 1); i = inside/(2*s.A); return np.stack([W.real+i*X[:, 0], -W.imag+i*X[:, 1]]), np.stack([W1.real+i, -W1.imag, -W1.imag, -W1.real+i])
