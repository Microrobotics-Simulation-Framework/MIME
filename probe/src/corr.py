"""corr.py: corrections in doubles for ref.py, shared by both codes. The stiffness formed in the raw functions loses the nearly dependent ones (their share is the square of a small singular value), so the factor is made in the second code's
changed unknowns U = T z (its loop.rebase, unchanged), with its scaling, its shift and its solver settings. gcr: corrections combined in z so that rows the shift leaves slow are taken out. Nothing here enters the answer: residuals and drag are ref.py's."""
import numpy as np, scipy.sparse as sp
from loop import rebase, RAUG
from levels import Level
nr = np.linalg.norm
def level(D, cell, n):
    """a second-code Level from sparse energy rows; cell = the leaf of each row (sorted)"""
    D = D.tocsr(); nl = int(cell[-1]) + 1; at = np.searchsorted(cell, np.arange(nl + 1)); cols, Ds = [], []
    for i in range(nl): A = D[at[i]:at[i + 1]]; c = np.unique(A.indices[A.data != 0]); cols.append(c); Ds.append(A[:, c].toarray())
    return Level(0, list(range(nl)), cols, Ds, None, None, None, None, [], n)
class Corr:
    def __init__(s, D, B, l, gcr=True, shift=1e-9):
        from pypardiso import PyPardisoSolver
        s.gcr = gcr; s.T, s.info = rebase(l); T = s.T; n, m = T.shape[1], B.shape[0]; s.n = n; s.Tt = T.T.tocsr(); s.Bz = Bz = (B @ T).tocsr(); s.Dz = Dz = (D @ T).tocsr(); K = (Dz.T @ Dz + RAUG * (Bz.T @ Bz)).tocsr(); s.su = su = 1 / np.sqrt(K.diagonal()); Bs = Bz @ sp.diags(su); q = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel()); li = q > 0; s.sr = np.where(li, 1 / np.where(li, q, 1), 0.); Bs = sp.diags(s.sr) @ Bs
        M = sp.triu(sp.bmat([[sp.diags(su) @ K @ sp.diags(su), Bs.T], [Bs, -shift * sp.identity(m)]]), format='csr'); M.sort_indices(); s.M = M; s.ps = PyPardisoSolver(mtype=-2)
        for k, v in {1: 1, 2: 2, 8: 2, 10: 13, 11: 1, 13: 1, 21: 1}.items(): s.ps.set_iparm(k, v)
        s.ps.factorize(M); s.Z = []; s.log = []
    def __call__(s, ru, rp):
        su, sr, n = s.su[:, None], s.sr[:, None], s.n; r = np.vstack([su * (s.Tt @ ru), sr * rp])                     # scaled residual of the plain system in z
        def sol(r): return s.ps.solve(s.M, np.asfortranarray(np.vstack([r[:n] + RAUG * su * (s.Bz.T @ (r[n:] / np.where(sr > 0, sr, 1))), r[n:]])))
        def img(z): x = su * z[:n]; return np.vstack([su * (s.Dz.T @ (s.Dz @ x) + s.Bz.T @ (sr * z[n:])), sr * (s.Bz @ x)])
        z = sol(r)
        if s.gcr:
            q = img(z); t0 = nr(q, axis=0)
            for _ in range(2):
                for y, p in s.Z: c = np.einsum('ij,ij->j', p, q); q = q - p * c; z = z - y * c
            t = nr(q, axis=0); ok = t > 1e-8 * t0; t = np.where(ok, t, 1.); s.Z.append((z / t * ok, q / t * ok)); z = 0 * z; v = r      # a direction that repeats the old ones to rounding is not used
            for y, p in s.Z: c = np.einsum('ij,ij->j', p, v); z += y * c; v = v - p * c
            s.log.append([float((nr(v, axis=0) / np.maximum(nr(r, axis=0), 1e-300)).max()), int(ok.sum())])
        return s.T @ (su * z[:n]), sr * z[n:]
    def free(s): s.ps.free_memory(everything=True); s.Z = []
