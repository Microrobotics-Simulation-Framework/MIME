"""film equation under a sliding ball: dissipation int 1/h + 12 |h/2 e_x + curl phi|^2 / h^3, h = g + r^2/2, phi free (rim open)"""
import numpy as np
from scipy.interpolate import BSpline
def pts(g, R=.6, nr=60, nt=48):
    s = np.sqrt(2*g); x, w = np.polynomial.legendre.leggauss(8); e = s*np.sinh(np.linspace(0, np.arcsinh(R/s), nr+1)); r = np.concatenate([(b-a)/2*x+(a+b)/2 for a, b in zip(e[:-1], e[1:])]); wr = np.concatenate([(b-a)/2*w for a, b in zip(e[:-1], e[1:])]); return r, wr, 2*np.pi*(np.arange(nt)+.5)/nt
def exact(g):
    r, wr, _ = pts(g); s = np.sqrt(2*g); n = 40; k = np.arcsinh(.6/s); z = np.arcsinh(r/s)/k*2-1; A = []                       # phi = f(r) sin t, f = r x Chebyshev in a stretched radius, + r^3
    for i in range(n): c = np.polynomial.chebyshev.Chebyshev.basis(i); f = r*c(z); d = c(z)+r*c.deriv()(z)*2/k/np.sqrt(s*s+r*r); A.append(np.r_[f/r, d])
    h = g+r*r/2; q = np.sqrt(12*np.pi*wr*r/h**3); A = np.array(A).T*np.r_[q, q][:, None]; b = -np.r_[q, q]*np.r_[h, h]/2; c, *_ = np.linalg.lstsq(A, b, rcond=1e-14); return 2*np.pi*(wr*r/h).sum()+((A@c-b)**2).sum()
def spl(g, p, node, off):
    r, wr, t = pts(g); X = np.stack([np.outer(r, np.cos(t)), np.outer(r, np.sin(t))], 2).reshape(-1, 2); w = np.outer(wr*r, np.full(len(t), 2*np.pi/len(t))).ravel(); h = g+(X**2).sum(1)/2; q = np.sqrt(12*w/h**3); B = []
    for d in (0, 1):
        k = (np.arange(-p-3, p+5)+off[d])*node; T = BSpline.design_matrix; n = len(k)-p-1; v = X[:, d]; b = np.zeros((n, len(v))); db = b.copy()
        for i in range(n): s = BSpline.basis_element(k[i:i+p+2], extrapolate=False); b[i] = np.nan_to_num(s(v)); db[i] = np.nan_to_num(s.derivative()(v))
        B.append((b, db))
    A = np.array([np.r_[bx*dy*q, -dx*by*q] for bx, dx in zip(*B[0]) for by, dy in zip(*B[1])]).T; b = -np.r_[q*h/2, 0*h]; c, *_ = np.linalg.lstsq(A, b, rcond=1e-13); return (w/h).sum()+((A@c-b)**2).sum()
for g in (.1, .01, .001, .0001):
    e = exact(g); print('gap', g, 'exact', round(e, 4), {p: [round(100*(spl(g, p, .5, o)/e-1), 2) for o in ((0, 0), (.25, .1), (.5, .5), (.37, .21))] for p in (2, 3)}, 'nodes 1/4, degree 2', round(100*(spl(g, 2, .25, (.37, .21))/e-1), 2), flush=True)
