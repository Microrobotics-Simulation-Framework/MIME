"""solve.py: one direct solver for every linear system, and the check of every answer."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from pypardiso import PyPardisoSolver
from form import Stop
LINE = 1e-8                                                       # leftover allowed in any row, as a share of that row's own terms
class Solver:
    """A x = load with x[told] = val. spd: Cholesky (a pivot at or below nought stops the run); otherwise LU. Kept for more loads; free() gives the memory back. U, c: a few dense rows U c U' added to A.
    Every answer's leftover is read. Over LINE the system is factored again with true pivoting; over it again: stop."""
    worst = 0.; count = {}; again = 0                              # of the run, for the report
    def __init__(s, A, told=(), spd=True, U=None, c=None):
        s.A = A.tocsr(); s.n = A.shape[0]; z = np.ones(s.n, bool); z[np.asarray(told, int)] = False; s.fr = np.flatnonzero(z); s.told = np.asarray(told, int); s.spd = spd; s.U, s.c = U, c; B = s.A[s.fr][:, s.fr]; d = abs(B.diagonal())
        if spd and (B.diagonal() <= 0).any(): raise Stop('a function has no energy')
        s.w = 1/np.sqrt(np.where(d > 0, d, 1.)); s.B = sp.csr_matrix(sp.diags(s.w)@B@sp.diags(s.w)); s.abs = abs(s.A); T = sp.csr_matrix(sp.triu(s.B) if spd else s.B); T.sort_indices(); s.T = T; s.p = PyPardisoSolver(mtype=2 if spd else 11); s.p.set_iparm(8, 2); k = ('symmetric' if spd else 'unsymmetric')+' %d' % len(s.fr); Solver.count[k] = Solver.count.get(k, 0)+1
        try: s.p.factorize(T)
        except Exception as e: s.free(); raise Stop('pivot: '+str(e)[:80])
        s.f = lambda b: s.p.solve(T, np.asfortranarray(b)).reshape(b.shape); s.dense()
    def dense(s):
        if s.U is not None: u = s.w[:, None]*s.U[s.fr]; s.Z = s.f(u); s.I = np.eye(len(s.c))+s.c@(u.T@s.Z); s.u = u
    def free(s): s.p.free_memory(everything=True)
    def times(s, x): y = s.A@x; return y if s.U is None else y+s.U@(s.c@(s.U.T@x))
    def __call__(s, load, val=0.):
        """-> x, and what the told rows leave over (A x - load)"""
        load = np.asarray(load, float); x = np.zeros_like(load); x[s.told] = val; w = s.w.reshape((-1,)+(1,)*(load.ndim-1))
        for tries in (0, 1):
            for k in range(1 if s.U is None and not tries else 3):   # dense rows, second factor: twice more on what is left
                b = w*(load-s.times(x))[s.fr]; y = s.f(b)
                if s.U is not None: y = y-s.Z@np.linalg.solve(s.I, s.c@(s.u.T@y))
                x[s.fr] += w*y
            r = (s.times(x)-load)[s.fr]; t = (s.abs@abs(x)+abs(load))[s.fr]; e = float((abs(r)/np.where(t > 0, t, 1.)).max()); Solver.worst = max(Solver.worst, e if np.isfinite(e) else 9.)
            if e < LINE: return x, (s.times(x)-load)[s.told]
            if tries: raise Stop('a solve leaves %.1e' % e)
            Solver.again += 1; s.free(); lu = sl.splu(sp.csc_matrix(s.B), diag_pivot_thresh=1.); s.f = lambda b: lu.solve(b); s.dense(); x[:] = 0; x[s.told] = val
