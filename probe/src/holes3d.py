"""How many curl-free fields (hole numbers a stiff body can carry) does a body's own spline space hold in 3-D? Vector splines of degree 3, or degree 2 x the six rigid fields' polynomials; n elements a side. Then the same with gradients of scalar splines (degree 3) added."""
import sys, numpy as np
from core import spl, knots
def basis(n, p):
    k = knots(np.linspace(0, 1, n+1), p); g, _ = np.polynomial.legendre.leggauss(p+2); x = ((np.arange(n)[:, None]+(g+1)/2)/n).ravel(); i, N = spl(k, p, x); m = len(k)-p-1; o = np.zeros((3, len(x), m))
    for d in range(3): o[d][np.arange(len(x))[:, None], i[:, None]+np.arange(p+1)] = N[d]
    return x, o
def rank(M): s = np.linalg.svd(M, compute_uv=False); return int((s > 1e-9*s[0]).sum())
def three(n, p):
    x, B = basis(n, p); f = lambda a, b, c: np.einsum('ia,jb,kc->ijkabc', B[a], B[b], B[c]).reshape(len(x)**3, -1); return x, f
def curl(gx, gy, gz): z = 0*gx; return np.concatenate([np.concatenate([z, -gz, gy], 1), np.concatenate([gz, z, -gx], 1), np.concatenate([-gy, gx, z], 1)])
for p, ns in ((2, (1, 2, 3)), (3, (1, 2))):
    for n in ns:
        x, f = three(n, p); C = curl(f(1, 0, 0), f(0, 1, 0), f(0, 0, 1)); N = f(0, 0, 0); print('degree', p, 'elements a side', n, 'numbers', C.shape[1], 'curl-free fields', C.shape[1]-rank(C), '| with gradients of scalar splines of the same degree:', '+%d numbers, all curl-free' % (N.shape[1]-1), flush=True)
