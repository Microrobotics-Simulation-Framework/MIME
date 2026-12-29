"""the coat's map with a price on the increment's slopes outside the body (r7vol's Map, its text). rig: where the best rigid part is taken: 'rest' (as r7vol: turning of the rest shape) or 'now' (turning of the present shape, carried exactly by the map itself)"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg
from coat import gauss
from smap import SplineMap
class Map(SplineMap):
    def price(s, pay, rig='rest'):
        g = [gauss(np.unique(np.r_[np.unique(k), -l, l]), 4) for k, l in zip(s.ks, s.half)]; Q = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); q = np.outer(g[0][1], g[1][1]).ravel(); D = s.mat(Q); o = sp.diags(q*(abs(Q) > s.half).any(1)); s.Q = [Q, D[0].T@sp.diags(q), s.lu((D[0].T@sp.diags(q)@D[0]).tocsc())]; s.pay = pay*(D[1].T@o@D[1]+D[2].T@o@D[2]); s.rig = rig; s.one = s.Q[2].solve(s.Q[1]@np.ones(len(Q))); s.priced = True; return s
    def lu(s, A): return sp.linalg.splu(A+1e-15*sp.eye(s.m, format='csc'))
    def fit(s, X, v, w, **k):
        if not getattr(s, 'priced', 0): return SplineMap.fit(s, X, v, w, **k)
        if not hasattr(s, 'A'): M = s.mat(X)[0]; s.A = [M.T@sp.diags(w), s.lu((M.T@sp.diags(w)@M+s.pay).tocsc()), M]
        x = X if s.rig == 'rest' else s.A[2]@s.c; A = w.sum(); c = w@x/A; u = w@v/A; y = x-c; om = (w@(y[:, 0]*(v-u)[:, 1]-y[:, 1]*(v-u)[:, 0]))/(w@(y**2).sum(1)); r = lambda x: u+om*np.stack([-(x-c)[:, 1], (x-c)[:, 0]], 1)
        R = s.Q[2].solve(s.Q[1]@r(s.Q[0])) if s.rig == 'rest' else np.outer(s.one, u-om*np.array([-c[1], c[0]]))+om*np.stack([-s.c[:, 1], s.c[:, 0]], 1)
        return R+s.A[1].solve(s.A[0]@(v-r(x)))
    def copy(s): o = object.__new__(Map); o.__dict__ = dict(s.__dict__); return o
