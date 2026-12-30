"""bench3.py: the same step counter for every form. A form hands over its equations; this file counts steps of conjugate gradients with three plain helpers.
steps(K, F, lab, shift, tols) : K symmetric (scipy sparse full or upper, or dense), F (unknowns, loads), lab[i] = 0 room's unknown, k = body k's own unknown.
 'diag'  : diagonal only
 'split' : room exact, all bodies' own unknowns exact, added
 'lap'   : (own unknowns + every room unknown they are coupled with) exact, all room unknowns exact, added
Count = steps until the energy left is under tol of the work, worst load (work itself is then right to tol). 0: not reached in `most` steps. The truth is the direct answer of the same equations.
Every matrix is scaled to unit diagonal and gets `shift` on it, the helper term."""
import time, numpy as np, scipy.sparse as sp, scipy.linalg as la
def full(K):
    K = sp.csr_matrix(K); L = sp.tril(K, -1); return (K + sp.triu(K, 1).T).tocsr() if L.nnz == 0 and K.shape[0] > 1 else K
class Exact:
    def __init__(s, A):
        s.n = A.shape[0]; s.dense = s.n < 6000
        if s.dense: s.c = la.cho_factor(A.toarray(), lower=True, overwrite_a=True, check_finite=False); s.nnz = s.n * (s.n + 1) // 2
        else: import pypardiso; s.A = sp.triu(A).tocsr(); s.A.sort_indices(); s.p = pypardiso.PyPardisoSolver(mtype=2); s.p.factorize(s.A); s.nnz = int(s.p.get_iparm(18))
    def __call__(s, b): return la.cho_solve(s.c, b, check_finite=False) if s.dense else s.p.solve(s.A, b).reshape(b.shape)
    def free(s):
        if not s.dense: s.p.free_memory(everything=True)
def steps(K, F, lab, shift=1e-10, tols=(1e-2, 1e-3, 1e-4, 1e-6), most=600, kinds=('diag', 'split', 'lap')):
    t0 = time.time(); A = full(K); lab = np.asarray(lab); d = A.diagonal(); on = d > 1e-22 * d.max(); A = A[on][:, on]; lab = lab[on]; d = 1 / np.sqrt(d[on]); S = sp.diags(d); A = (S @ A @ S + shift * sp.identity(len(d))).tocsr(); b = d[:, None] * np.asarray(F)[on]; keep = (np.abs(b) > 0).any(0); b = b[:, keep]
    X = Exact(A); x_ = X(b); E = (b * x_).sum(0); out = dict(unknowns=len(d), own=int((lab > 0).sum()), stored_matrix=int((A.nnz + len(d)) // 2), stored_factor=X.nnz, per_row=round(A.nnz / len(d))); X.free(); own = np.flatnonzero(lab > 0); room = np.flatnonzero(lab == 0)
    for kind in kinds:
        if kind == 'diag': H = []
        elif kind == 'split': H = [own, room]
        else: t = np.asarray(abs(A[own]).sum(0)).ravel() > 1e-12; t[own] = True; H = [np.flatnonzero(t), room]; out['touched_room'] = int(t.sum() - len(own))
        H = [(i, Exact(A[i][:, i])) for i in H if len(i)]; m = b.shape[1]
        def M(r):
            if not H: return r.copy()
            z = np.zeros_like(r)
            for i, e in H: z[i] += e(np.asfortranarray(r[i]))
            return z
        x = np.zeros_like(b); r = b.copy(); z = M(r); p = z.copy(); rz = (r * z).sum(0); c = np.zeros((m, len(tols)), int); go = np.ones(m, bool)
        for it in range(1, most + 1):
            q = A @ p; a = np.where(go, rz / np.where(go, (p * q).sum(0), 1), 0); x += a * p; r -= a * q; e = x_ - x; left = np.abs((e * (A @ e)).sum(0)) / E
            for k, t in enumerate(tols): c[(c[:, k] == 0) & (left < t), k] = it
            go = c[:, -1] == 0
            if not go.any(): break
            z = M(r); t = (r * z).sum(0); p = z + np.where(go, t / np.where(rz > 0, rz, 1), 0) * p; rz = np.where(go, t, 1)
        out[kind] = [0 if (c[:, k] == 0).any() else int(c[:, k].max()) for k in range(len(tols))]
        for _, e in H: e.free()
    out['t_count'] = round(time.time() - t0, 1); return out
