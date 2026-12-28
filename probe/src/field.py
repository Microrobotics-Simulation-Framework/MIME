"""A plain number a point (heat, dissolved stuff, filled share): one step of storage + spreading on ordinary lattice functions, symmetric positive.
A law gives the conjugate g(p) of its stored energy: value c = g'(p). Least of sum [g(p) - c_foot p] + T/2 sum M |grad p|^2, M = spread g''(p) from the last pass."""
import path, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, leanb as L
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
    def step(s, law, c, T, spread, passes=200, tol=1e-6, W=None, trace=1e-6):
        """c: carried values at the points -> numbers p; Newton steps, passes, last change. W: weights of the points (balance.py) in place of the plain ones.
        trace: the stuff is never wholly absent: it also spreads as this share of a full filling would. Keeps the total and the range; without it the potential of an empty place is minus infinity and what stands between two points is anything"""
        g, g1, g2, inv = LAWS[law]; N, Nx, Ny = s.B; W = s.W if W is None else W; quad = law == 'quad'; b = N.T@(W*c); act = np.flatnonzero(np.asarray(N.power(2).T@W).ravel() > 1e-14*W.sum()); p = np.zeros(N.shape[1])+float(inv(np.array(W@c/W.sum()))); it = 0; ch = 9.; passes = 1 if law == 'quad' else passes
        A = [z[:, act].tocsr() for z in (N, Nx, Ny)]; At = [z.T.tocsr() for z in A]; ba = b[act]; p = p[act]
        for k in range(passes):                                                # a pass: spreading strength from the last numbers, one Newton step; the last pass is solved out, which makes the total exact
            v = A[0]@p; M = spread*(g2(v)+(0. if quad else trace)); Kd = T*(At[1]@A[1].multiply((W*M)[:, None])+At[2]@A[2].multiply((W*M)[:, None])).tocsr(); f = lambda z: float(W@(g(A[0]@z)-c*(A[0]@z)))+.5*float(z@(Kd@z)); last = law == 'quad' or ch < tol or k == passes-1; c_ = g1(v)
            for j in range(200 if last else 1):
                v = A[0]@p; r = ba-At[0]@(W*g1(v))-Kd@p; H = At[0]@A[0].multiply((W*g2(v))[:, None])+Kd; d = np.sqrt(np.maximum(H.diagonal(), 1e-300)); z = sla.spsolve((sp.diags(1/d)@H@sp.diags(1/d)+1e-13*sp.eye(len(d))).tocsc(), r/d)/d; it += 1; t = 1.; f0 = f(p); sl = float(r@z)
                while not f(p+t*z) <= f0-1e-4*t*sl+1e-13*abs(f0) and t > 1e-40: t /= 2
                p = p+t*z
                if law == 'quad' or sl < 1e-17: break
            ch = float(np.abs(g1(A[0]@p)-c_).max())
            if last: break
        if not np.isfinite(p).all(): raise path.Miss('the stuff has no numbers')
        q = np.zeros(N.shape[1]); q[act] = p; return q, it, k+1, ch
    def value(s, law, p): return lambda X: LAWS[law][1](s.rows(X)[0]@p)
