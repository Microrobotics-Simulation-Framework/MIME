"""The scene in words that know no mesh. Room 8 x 6 x 6 of still water, viscosity 1, no slip on its walls. One rubber sheet (half sizes h, centre c, stiffness G, density that of the water), free.
No outside force at all. Its declared law: the shape it would take if left alone is a plane bend of constant volume whose curvature travels, kap(X, t) = K r(t) cos(k X1 - w t) ('stand': K r cos(k X1) sin(w t));
stretch at rest A = diag(a, 1, 1/a), a = sqrt(1 - 2 kap X3); stress from F A^-1. r rises over half a period."""
import numpy as np
ROOM = (8., 6., 6.)
def case(h=(2., 1., .15), c=(4., 3., 3.), G=1e5, rho=10., K=.5, lam=4., P=1., kind='go', T=2.5): return dict(h=h, c=c, G=G, rho=rho, K=K, lam=lam, P=P, kind=kind, T=T)
C = dict(s10=case(), s01=case(rho=.1), back10=case(lam=-4.), stand10=case(kind='stand'), half10=case(K=.25), off10=case(c=(4.31, 3., 3.23)), planted=case(K=.525), thin10=case(h=(2., 1., .05), G=1e6), thin01=case(h=(2., 1., .05), G=1e6, rho=.1))
def ramp(o, t): return np.sin(np.pi * t / o['P'])**2 if t < o['P'] / 2 else 1.
def wave(o, t):                                     # kap = c1 cos(k X) + s1 sin(k X)
    k, w = 2 * np.pi / o['lam'], 2 * np.pi / o['P']; r = o['K'] * ramp(o, t); return (k, r * np.cos(w * t), r * np.sin(w * t)) if o['kind'] == 'go' else (k, r * np.sin(w * t), 0.)
def stretch(o, X, t): k, c, s = wave(o, t); return np.sqrt(1 - 2 * (c * np.cos(k * X[:, 0]) + s * np.sin(k * X[:, 0])) * X[:, 2])
def probes(o): return np.array([[x, 0, 0] for x in np.linspace(-1, 1, 9)]) * o['h']
