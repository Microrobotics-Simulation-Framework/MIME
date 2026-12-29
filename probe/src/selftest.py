"""code check on harmless input: price matrix against a brute sum; a rigid told step is carried exactly"""
import numpy as np, scene3 as sc
from march3 import March
M = March(dict(name='s', room=[8., 6., 6.], bodies=[sc.box('s', 1, (4, 3, 3), (1, .8, .3))]), [1.], 10., None, n=4, nr=3, pay=1e-6); B = M.m.bd[0]; r = np.random.default_rng(0); c = r.standard_normal(B.X0.shape)*.1
c = (c + c[:, ::-1]*[1, -1, 1])/2; L = -B.lo; e = [np.unique(np.r_[B.lo[d]+B.mh*np.arange(B.n[d]-2), -B.h[d], B.h[d]]) for d in range(3)]; a, g = np.polynomial.legendre.leggauss(4); G = [((q[:-1, None]+q[1:, None])/2+np.diff(q)[:, None]/2*a, np.diff(q)[:, None]/2*g) for q in e]; X = np.stack(np.meshgrid(*[q[0].ravel() for q in G], indexing='ij'), -1).reshape(-1, 3); w = np.einsum('i,j,k->ijk', *[q[1].ravel() for q in G]).ravel(); o = (abs(X) > B.h).any(1); old = B.c; B.c = c; J = B.at(X[o])[1]; brute = float(w[o]@(J**2).sum((1, 2))); A0 = B.A; q = c.reshape(-1, 3)
x = B.at(M.Xa)[0]; body = 2*float(B.wt@(x**2).sum(1)) ; print('price matrix / brute sum - 1:', (float((q*(A0@q)).sum())-1e-15*(q**2).sum()-body)/1e-6/brute-1)
B.c = old; x = B.at(M.Xa)[0]; v = np.array([.1, 0, .2])+np.cross([0, .3, 0], x-3.); d = B.fit(v); Y = B.at(X)[0]; B.c = d; print('rigid step missed by', np.abs(B.at(X)[0]-np.array([.1, 0, .2])-np.cross([0, .3, 0], Y-3.)).max())
