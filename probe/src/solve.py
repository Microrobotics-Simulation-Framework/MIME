"""solve.py: one direct solver for every linear system, and the check of every answer."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from pypardiso import PyPardisoSolver
from form import Stop
LINE = 1e-8                                                       # leftover allowed in any row, as a share of the largest load (rows scaled by their diagonal; told values count as load)
FAR = 1e-6                                                        # a leftover that stops the run (R11SFT: as 100 x LINE before, now with a name)
class Solver:
    """A x = load with x[told] = val. spd: Cholesky; otherwise LU. Kept for more loads; free() gives the memory back.
    Every answer's leftover is read. Over LINE the system is factored again with true pivoting; over it again: stop."""
    worst = 0.; count = {}; again = 0                              # of the run, for the report
    def __init__(s, A, told=(), spd=True):
        s.A = A.tocsr(); s.told = np.asarray(told, int); z = np.ones(A.shape[0], bool); z[s.told] = False; s.fr = np.flatnonzero(z); B = s.A[s.fr][:, s.fr]; d = abs(B.diagonal())
        if spd and (B.diagonal() <= 0).any(): raise Stop('a function has no energy')
        s.w = 1/np.sqrt(np.where(d > 0, d, 1.)); s.B = sp.csr_matrix(sp.diags(s.w)@B@sp.diags(s.w)); T = sp.csr_matrix(sp.triu(s.B) if spd else s.B); T.sort_indices(); s.p = PyPardisoSolver(mtype=2 if spd else 11); s.p.set_iparm(8, 2); k = ('symmetric' if spd else 'unsymmetric')+' %d' % len(s.fr); Solver.count[k] = Solver.count.get(k, 0)+1
        try: s.p.factorize(T); s.f = lambda b: s.p.solve(T, np.asfortranarray(b)).reshape(b.shape)
        except Exception: s.f = lambda b: np.full_like(b, np.nan)     # no answer: as an answer that leaves everything
    def free(s): s.p.free_memory(everything=True)
    def __call__(s, load, val=0.):
        """-> x, and what the told rows leave over (A x - load)"""
        load = np.asarray(load, float); x = np.zeros_like(load); x[s.told] = val; w = s.w.reshape((-1,)+(1,)*(load.ndim-1)); k = s.A@x
        for tries in (0, 1):
            for _ in range(1+2*tries): x[s.fr] += w*s.f(w*(load-s.A@x)[s.fr])        # second factor: twice more on what is left
            r = s.A@x-load; top = lambda v: abs(w*v[s.fr]).max(0); e = float((top(r)/np.maximum(top(load-k), 1e-300)).max()); e = e if np.isfinite(e) else 9.; Solver.worst = max(Solver.worst, e) if tries or e < LINE else Solver.worst
            if e < LINE: return x, r[s.told]
            if tries and e > FAR: raise Stop('a solve leaves %.1e' % e)
            if tries: return x, r[s.told]                         # said aloud by the step
            Solver.again += 1; s.free(); s.f = sl.splu(sp.csc_matrix(s.B), diag_pivot_thresh=1.).solve; x[:] = 0; x[s.told] = val
