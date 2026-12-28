"""A plain number a point (heat, dissolved stuff, filled share): one step of storage + spreading on ordinary lattice functions, symmetric positive.
A law gives the conjugate g(p) of its stored energy: value c = g'(p). Least of sum [g(p) - c_foot p] + T/2 sum M |grad p|^2, M = spread g''(p) from the last pass."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, leanb as L
sig = lambda p: 1/(1+np.exp(-np.clip(p, -700, 700)))
ex = lambda p: np.exp(np.clip(p, -700, 300))
LAWS = dict(quad=(lambda p: .5*p*p, lambda p: p, lambda p: 1+0*p, lambda c: c), mix=(ex, ex, ex, lambda c: np.log(np.maximum(c, 1e-300))),
            share=(lambda p: np.logaddexp(0, p), sig, lambda p: sig(p)*sig(-p), lambda c: np.log(np.clip(c, 1e-300, 1))-np.log(np.maximum(1-c, 1e-16))))
class Field:
    def __init__(s, P, h, off, nq=6):
        s.h, s.off = h, np.array(off); s.X, s.W, I = L.quad([np.array(q, float) for q in P], s.off, h, h/2, nq, .1, 1.); s.lo = np.floor((np.min(P[0], 0)-s.off)/h+1e-9).astype(int); s.n = np.ceil((np.max(P[0], 0)-s.off)/h-1e-9).astype(int)-s.lo+2; s.B = s.rows(s.X)
    def rows(s, X):
        """value and slope matrices, points x functions"""
        I = np.clip(np.floor((X-s.off)/s.h).astype(int), s.lo, s.lo+s.n-3); t = (X-s.off)/s.h-I; b = lambda t: (np.stack([.5*(1-t)**2, .5+t-t*t, .5*t*t], 1), np.stack([t-1, 1-2*t, t], 1)/s.h); (x, dx), (y, dy) = b(t[:, 0]), b(t[:, 1]); a = I-s.lo; c = ((a[:, 0, None]+np.arange(3))[:, :, None]*s.n[1]+(a[:, 1, None]+np.arange(3))[:, None, :]).reshape(len(X), 9); r = np.repeat(np.arange(len(X)), 9); m = lambda u, v: sp.csr_matrix(((u[:, :, None]*v[:, None, :]).ravel(), (r, c.ravel())), (len(X), int(s.n[0]*s.n[1]))); return m(x, y), m(dx, y), m(x, dy)
    def step(s, law, c, T, spread, passes=40, tol=1e-8):
        """c: carried values at the points -> numbers p; Newton steps, passes, last change"""
        g, g1, g2, inv = LAWS[law]; N, Nx, Ny = s.B; W = s.W; b = N.T@(W*c); act = np.flatnonzero(np.asarray(N.power(2).T@W).ravel() > 1e-14*W.sum()); p = np.zeros(N.shape[1])+float(inv(np.array(W@c/W.sum()))); it = 0; ch = 9.; passes = 1 if law == 'quad' else passes
        for k in range(passes):
            M = spread*g2(N@p); Kd = (T*(Nx.T@sp.diags(W*M)@Nx+Ny.T@sp.diags(W*M)@Ny)).tocsr(); q0 = p.copy(); f = lambda z: float(W@(g(N@z)-c*(N@z)))+.5*float(z@(Kd@z))
            for j in range(100):
                v = N@p; r = (b-N.T@(W*g1(v))-Kd@p)[act]; H = (N.T@sp.diags(W*g2(v))@N+Kd)[act][:, act].tocsc(); d = np.sqrt(np.maximum(H.diagonal(), 1e-300)); z = np.zeros_like(p); z[act] = sla.spsolve((sp.diags(1/d)@H@sp.diags(1/d)+1e-13*sp.eye(len(act))).tocsc(), r/d)/d; it += 1; t = 1.; f0 = f(p); sl = float(r@z[act])
                while f(p+t*z) > f0-1e-4*t*sl+1e-13*abs(f0) and t > 1e-6: t /= 2
                p = p+t*z
                if law == 'quad' or sl < 1e-17: break
            ch = float(np.abs(g1(N@p)-g1(N@q0)).max())
            if ch < tol: break
        return p, it, k+1, ch
    def value(s, law, p): return lambda X: LAWS[law][1](s.rows(X)[0]@p)
