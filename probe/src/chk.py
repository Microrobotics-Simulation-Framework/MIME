"""linear solve with a check: residue block by block, and two other ways of solving the same system
MODE: 'mkl' as the code does it, 'mkl1' one more refinement, 'splu' another direct solver (full pivoting, same refinements)"""
import os, numpy as np, scipy.sparse.linalg as sla, pypardiso
MODE = ['mkl']
LOG = []
def res(K, z, b, n):
    r = b-K@z; nb = np.maximum(np.linalg.norm(b, axis=0), 1e-300)
    return [float((np.linalg.norm(r[:n], axis=0)/nb).max()), float((np.linalg.norm(r[n:], axis=0)/nb).max())]
def solve(S, M, b, n, nref, tag):
    """S: matrix that is factorized; M: matrix meant; first n rows are speeds; nref refinements as in the original"""
    S = S.tocsr(); S.sort_indices(); b = np.asfortranarray(np.asarray(b, float).reshape(S.shape[0], -1)); mode = MODE[0]
    if os.environ.get('PLANT'): S = S.copy(); S[0, 0] *= 1.001
    if mode == 'splu': lu = sla.splu(S.tocsc(), diag_pivot_thresh=1.); f = lu.solve
    else: ps = pypardiso.PyPardisoSolver(mtype=11); ps.factorize(S); f = lambda y: np.asarray(ps.solve(S, np.asfortranarray(y))).reshape(y.shape)
    z = f(b); raw = res(S, z, b, n); first = res(M, z, b, n)
    for _ in range(nref+(mode == 'mkl1')): z = z+f(b-M@z)
    LOG.append(dict(tag=tag, mode=mode, size=S.shape[0], raw_vs_factorized=raw, raw_vs_meant=first, final=res(M, z, b, n)))
    if mode != 'splu': ps.free_memory(everything=True)
    return z
