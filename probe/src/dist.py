"""R5DA: the measure a_p = 1/2 [S/c + V/k] of a closed polygon in the plane, with gradient and second derivatives, in closed form a segment.
S = int ds / r^p, V = int (n.r) / r^(p+1) ds (n outward, r from the surface point to x). d = a^(-1/(p-1)). Own code; segment frame as in row.seg."""
import numpy as np
from math import gamma, pi, sqrt
GX, GW = np.polynomial.legendre.leggauss(24)
def cp(p): return sqrt(pi)*gamma((p-1)/2)/gamma(p/2)                       # int dx / (x^2 + 1)^(p/2)
def Im(ms, a, b, y):
    """I_m = int_a^b ds / (s^2 + y^2)^(m/2) for each m in ms (integers >= 2)"""
    y = abs(y); out = {m: np.empty(len(a)) for m in ms}; lo = np.minimum(abs(a), abs(b)); same = (a*b > 0) & (y < .5*lo); g = ~same
    if same.any():                                                          # beside the segment: s = 1/u, smooth integrand
        u0 = 1/np.maximum(abs(a[same]), abs(b[same])); u1 = 1/lo[same]; u = u0[:, None]+(u1-u0)[:, None]*(GX+1)/2; w = (u1-u0)[:, None]*GW/2; z = 1+(y[same][:, None]*u)**2
        for m in ms: out[m][same] = (w*u**(m-2)*z**(-m/2)).sum(1)
    if g.any():
        a1, b1, y1 = a[g], b[g], y[g]; ra, rb = a1*a1+y1*y1, b1*b1+y1*y1; I = {1: np.arcsinh(b1/y1)-np.arcsinh(a1/y1), 2: np.arctan2((b1-a1)*y1, a1*b1+y1*y1)/y1}
        for m in range(1, max(ms)-1): I[m+2] = ((b1*rb**(-m/2)-a1*ra**(-m/2))/m+(m-1)/m*I[m])/(y1*y1)
        for m in ms: out[m][g] = I[m]
    return out
def jets(m, I, a, b, y):
    """value, x, y, xx, xy, yy of I_m in the segment's frame (x along, y across)"""
    ra, rb = a*a+y*y, b*b+y*y; e = -m/2
    return I[m], ra**e-rb**e, -m*y*I[m+2], m*(a*ra**(e-1)-b*rb**(e-1)), -m*y*(ra**(e-1)-rb**(e-1)), -m*I[m+2]+m*(m+2)*y*y*I[m+4]
def measure(X, B, p=2, half=(1., 1.)):
    """a, gradient, hessian at X for the closed polygon B (either sense; zero-length sides skipped). half: weights of S and V (control: (2, 0) = plain sum)"""
    n = len(X); A = np.zeros(n); G = np.zeros((n, 2)); H = np.zeros((n, 2, 2)); E = np.roll(B, -1, 0)-B; ar = .5*(B[:, 0]*np.roll(B[:, 1], -1)-np.roll(B[:, 0], -1)*B[:, 1]).sum(); sg = -1. if ar > 0 else 1.
    c, k = cp(p), cp(p+1)
    for i in range(len(B)):
        L = np.hypot(*E[i])
        if L < 1e-14: continue
        t = E[i]/L; nl = np.array([-t[1], t[0]]); r = X-B[i]; x = r@t; y = r@nl; a, b = -x, L-x; I = Im(range(p, p+6), a, b, y)
        s = jets(p, I, a, b, y); q = jets(p+1, I, a, b, y); v = (y*q[0], y*q[1], q[0]+y*q[2], y*q[3], q[1]+y*q[4], 2*q[2]+y*q[5])
        f = [half[0]*s[j]/(2*c)+half[1]*sg*v[j]/(2*k) for j in range(6)]; R = np.array([t, nl])
        A += f[0]; G += np.stack([f[1], f[2]], 1)@R; H += np.einsum('ai,pab,bj->pij', R, np.stack([np.stack([f[3], f[4]], 1), np.stack([f[4], f[5]], 1)], 1), R)
    return A, G, H
def inv_d(X, B, p=2, half=(1., 1.)):
    """1/d = a^(1/(p-1)) with gradient and hessian"""
    A, G, H = measure(X, B, p, half); q = 1/(p-1); F = A**q; g = q*A**(q-1)
    return F, g[:, None]*G, g[:, None, None]*H+(q*(q-1)*A**(q-2))[:, None, None]*G[:, :, None]*G[:, None, :]
def dist(X, B, p=2, half=(1., 1.)): return measure(np.atleast_2d(np.asarray(X, float)), np.asarray(B, float), p, half)[0]**(-1/(p-1))
def inv_true(X, B):
    """control: 1/(true distance) to a polygon with gradient and hessian (nearest point; slopes kink on middle lines, curvature jumps at corners' fans)"""
    E = np.roll(B, -1, 0)-B; L2 = (E*E).sum(1); ok = L2 > 1e-28; Bk, Ek = B[ok], E[ok]; t = np.clip(((X[:, None]-Bk[None])*Ek).sum(2)/L2[ok], 0, 1); r = X[:, None]-(Bk[None]+t[:, :, None]*Ek); dd = np.hypot(r[..., 0], r[..., 1]); j = dd.argmin(1); i = np.arange(len(X))
    d = dd[i, j]; g = r[i, j]/d[:, None]; tj = t[i, j]; inner = (tj > 0) & (tj < 1); H = (np.eye(2)[None]-g[:, :, None]*g[:, None, :])/d[:, None, None]; H[inner] = 0
    return 1/d, -g/d[:, None]**2, -H/d[:, None, None]**2+2*g[:, :, None]*g[:, None, :]/d[:, None, None]**3
