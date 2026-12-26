"""first form with a swelling motion: only its lift is new"""
import math, types, numpy as np, scipy.sparse as sp
import pr, present, iface
from geo import *
from lcore import whichsolid
from p4cells import Ratio
from scn import star, inner
class SP(pr.Space):
    sw = None
    def funcs(s, X, a, pc):
        k = s.nm; s.nm = 3*len(s.cen)
        try: F, L, dL = super().funcs(X, a, pc)
        finally: s.nm = k
        if s.sw is None or k == s.nm-0 and k == 3*len(s.cen): return F, L, dL
        w, gw, ph, P, G, l, gl = s.weight(X, pc); cs, R, bad = s.sw; u = np.zeros((2, len(X))); D = np.zeros((4, len(X)))
        if cs.kind == 'r':
            v, d = star(X, s.cen[0]); sh = 1-w; u = sh*v
            for i in (0, 1):
                for j in (0, 1): D[2*i+j] = -gw[:, j]*v[i]+sh*d[2*i+j]
        else:
            for q in range(cs.nb):
                z = [ph[b] for b in np.where(s.rid == q)[0]]; p = sum(a for a, _ in z); g = sum(a for _, a in z); sh = l*p*w; gs = (p*w)[:, None]*gl+(l*w)[:, None]*g+(l*p)[:, None]*gw; f = cs.sgn[q]*bad/(2*math.pi*R[q]**2); y = (X-s.cen[q])*f
                for i in (0, 1):
                    u[i] += sh*y[:, i]
                    for j in (0, 1): D[2*i+j] += gs[:, j]*y[:, i]+sh*f*(i == j)
        return F, np.concatenate([L, u.T[:, :, None]], 2), np.concatenate([dL, D.T[:, :, None]], 2)
class Step:
    def __init__(s, cs, c, R, h, off, al, dt, prev, bad=1.):
        s.cs, s.c, s.R = cs, c.copy(), R.copy(); sc = cs.scene(c, R); B, op = present.bodies(sc, np.zeros((cs.nb, 3))); V = B[0].V; a, b = V.min(0), V.max(0); off = np.array(off, float); rho = al*dt
        if prev is None: o = off+h*np.floor((a-off)/h-1e-9); o = np.where(a-o < .02*h, o-h, o); n = int(np.ceil(((b-o)/h).max()+.02))
        else: o, n = prev.S.tree.o, prev.S.tree.n
        rat = Ratio(B, h, h); S = s.S = SP([pr.Src(q.t/1.2, q) for q in B if not q.outer], B, rat, o, n, h=h, old=prev.S if prev else None, rho=rho, ng=present.NG, dt=dt if al else None)
        S.nend = len(op); S.sw = cs, R, bad; S.nm += 1; S.N += 1; S.matrices(); S.capped = int((rat(S.tree.X, S.tree.H) > 1+1e-6).sum()); S.big, S.bigq = rat.look(S.tree.X, S.tree.H)
        N = 2*S.ns; K = S.A if not al else (S.M*(1/dt)+S.A).tocsr(); r = np.zeros(S.N)
        if al: w = prev.vel(S.X); r = S.V[0].T@(S.W*al*w[:, 0])+S.V[1].T@(S.W*al*w[:, 1])
        f = S.kkt(K, np.arange(N)); x, p = f(np.column_stack([-K[:N, N:].toarray(), r[:N]]), np.column_stack([-S.B[:, N:].toarray(), np.zeros(S.B.shape[0])])); s.x, s.p = x, p; M = K[N:, :N]@x+S.B[:, N:].T@p; s.G = M[:, :-1]+K[N:, N:].toarray(); s.g0 = M[:, -1]-r[N:]; s.nun = S.N+S.B.shape[0]; s.nadd = 1
    def finish(s, q):
        S = s.S; s.q = q; z = np.r_[q, 1.]; s.v = np.r_[s.x@z, q]; s.pp = s.p@z; s.Q = S.ends()@s.v if S.nend else np.zeros(0); rc = max(np.abs(q[:-1].reshape(-1, 3)*np.column_stack([np.ones(s.cs.nb), np.ones(s.cs.nb), s.R])).max(), abs(q[-1])/(2*math.pi*s.R.min()), 1e-300); nm = S.nm; s.warn, m = present.marks(S, s.v[:, None], s.pp[:, None], np.array([rc])); s.marks = {k: float(m[k]) for k in ('net', 'through', 'capped', 'big', 'res')}
        S.V = S.M = None
    def vel(s, X):
        S = s.S; C, E = pack(S.bodies); w = whichsolid(X, C, E); o = np.zeros((len(X), 2)); f = np.where(w < 0)[0]; n = S.ns
        for a in range(0, len(f), pr.LOT):
            h = f[a:a+pr.LOT]; t = S.tree.find(X[h]); F, L, _ = S.funcs(X[h], t, S.piece(X[h], t)); o[h] = np.stack([F[0]@s.v[:n]+L[:, 0]@s.q, F[0]@s.v[n:2*n]+L[:, 1]@s.q], 1)
        for k in range(s.cs.nb): m = np.isin(w, np.where(S.rid == k)[0]); o[m] = inner(X[m], s.c[k], s.R[k], s.q[3*k:3*k+3], s.q[-1]*s.cs.sgn[k])
        return o
