"""the coat's map, from r7aco/pub/march.py, unchanged"""
import os, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.spatial import cKDTree
from core import *
from coat import gauss
WAY = 3
class SplineMap:
    """x(X) = cubic splines on a plain grid that reaches past the coat; the increment is fitted on the body and continued smoothly (least third slopes)"""
    def __init__(s, base, half, reach=1.7, h=.5):
        s.L = np.array(half)+reach; n = [max(4, round(2*l/h)) for l in s.L]; s.ks = [knots(np.linspace(-l, l, m+1), 3) for l, m in zip(s.L, n)]; g = [np.linspace(-l, l, 3*m+1) for l, m in zip(s.L, n)]; s.S = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 2); s.half = np.array(half)
        g = [gauss(np.unique(k), 4) for k in s.ks]; Q = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); w = np.outer(g[0][1], g[1][1]).ravel(); s.m = (len(s.ks[0])-4)*(len(s.ks[1])-4); D = s.mat(Q); e = 1e-3
        dd = [(s.mat(Q+np.eye(2)[k]*e)[j]-s.mat(Q-np.eye(2)[k]*e)[j])/(2*e) for j in (3, 4, 5) for k in (0, 1)] if WAY == 3 else [D[3], 2**.5*D[4], D[5]] if WAY == 2 else [D[1], D[2]]; s.R = sum(v.T@sp.diags(w)@v for v in dd)+1e-6*sum(D[j].T@sp.diags(w)@D[j] for j in (3, 4, 5)); s.R4 = sum(D[j].T@sp.diags(w)@D[j] for j in (1, 2))+4*D[0].T@sp.diags(w)@D[0]; s.c = s.fit(Q, base.fwd(Q), w)
    def mat(s, X):
        I, T = tens(s.ks, (3, 3), X[:, 0], X[:, 1]); r = np.repeat(np.arange(len(X)), I.shape[1]); return [sp.csr_matrix((T[k].ravel(), (r, I.ravel())), (len(X), s.m)) for k in range(6)]
    def coarse(s, X): a, b = X[:, 0], X[:, 1]; return np.stack([a**i*b**j for i in range(4) for j in range(2)], 1)
    def fit(s, X, v, w, lam=float(os.environ.get('LAM', 1e-11))):
        M = s.mat(X)[0]
        if WAY == 4:
            C = s.coarse(X); c = np.linalg.solve((C.T*w)@C, (C.T*w)@v)
            if not hasattr(s, 'Cp'): g = s.S; Mg = s.mat(g)[0]; s.Cp = sla.spsolve((Mg.T@Mg+1e-13*sp.eye(s.m)).tocsc(), Mg.T@s.coarse(g))   # the coarse part as splines, exact
            return s.Cp@c+sla.spsolve((M.T@sp.diags(w)@M+1e-7*s.R4+1e-15*sp.eye(s.m)).tocsc(), M.T@(w[:, None]*(v-C@c)))
        return sla.spsolve((M.T@sp.diags(w)@M+lam*s.R+1e-15*sp.eye(s.m)).tocsc(), M.T@(w[:, None]*v))
    def copy(s): o = object.__new__(SplineMap); o.__dict__ = dict(s.__dict__); return o
    def fwd(s, X): return s.mat(X)[0]@s.c
    def jets(s, X): return [m@s.c for m in s.mat(X)]
    def F(s, X): j = s.jets(X); return np.stack([j[1], j[2]], 2)
    def inv(s, x):
        P = s.fwd(s.S); d, i = cKDTree(P).query(x); X = s.S[i].copy(); far = d > .6; X[far] = 99.; q = np.flatnonzero(~far)
        for _ in range(9): j = s.jets(np.clip(X[q], -s.L, s.L)); J = np.stack([j[1], j[2]], 2); X[q] += np.clip(np.linalg.solve(J, (x[q]-j[0])[..., None])[..., 0], -.3, .3); X[q] = np.clip(X[q], -s.L, s.L)
        bad = np.hypot(*(s.fwd(X[q])-x[q]).T) > 1e-8; X[q[bad]] = 99.; a, b = np.zeros((6, len(x))), np.zeros((6, len(x))); a[0], b[0] = X[:, 0], X[:, 1]; a[1] = b[2] = 1.; q = q[~bad]; j = s.jets(X[q]); J = np.linalg.inv(np.stack([j[1], j[2]], 2)); M = np.stack([np.stack([j[3], j[4]], 2), np.stack([j[4], j[5]], 2)], 3)  # J[X_a, x_i]; M[x_i, X_a, X_b]
        N = -np.einsum('nai,nibc,nbj,nck->najk', J, M, J, J)
        for o, k in ((a, 0), (b, 1)): o[1, q] = J[:, k, 0]; o[2, q] = J[:, k, 1]; o[3, q] = N[:, k, 0, 0]; o[4, q] = N[:, k, 0, 1]; o[5, q] = N[:, k, 1, 1]
        return a, b
