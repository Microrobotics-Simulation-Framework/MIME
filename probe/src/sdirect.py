"""sdirect.py: a direct solve of the leaf system, for scoring. least |A u|^2/2 - f.u with every leaf's net flow and three moments given.
Unknowns: the image r = A u kept as unknowns of its own (nothing is squared), u scaled by its energy, multipliers. One unsymmetric sparse factor; residuals and sums in 80-bit numbers; corrections combined to the least residual.
Shares no line with the solvers scored or with their builders' references."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
LD = np.longdouble


def mul(A, x):
    out = np.zeros((A.shape[0], x.shape[1]), LD); ne = np.flatnonzero(np.diff(A.indptr))
    if len(ne): out[ne] = np.add.reduceat(A.data.astype(LD)[:, None] * x[A.indices], A.indptr[ne], axis=0)
    return out


def rows(Y, y, m):
    """net flow of every leaf but the largest of each connected set, and the moments"""
    nc, lab = connected_components(sp.csr_matrix((np.ones(len(Y.pi)), (Y.pi[:, 0], Y.pi[:, 1])), (Y.nl, Y.nl)), directed=False)
    vol = np.array([l.vol for l in Y.leaves]); keep = np.ones(Y.nl, bool)
    for c in range(nc): i = np.flatnonzero(lab == c); keep[i[vol[i].argmax()]] = False
    I = Y.Inc.tocsr()[keep]; return I, Y.F.tocsr(), Y.Bm.tocsr()


def solve(Y, A, f, y, m, rounds=60):
    from pypardiso import PyPardisoSolver
    A = A.tocsr(); A.eliminate_zeros(); A = A[np.flatnonzero(np.diff(A.indptr))]; I, F, Bm = rows(Y, y, m); IF = (I @ F).tocsr(); na, n, k = A.shape[0], A.shape[1], f.shape[1]; live = np.flatnonzero(np.diff(Bm.indptr))
    su = 1 / np.sqrt(np.asarray(A.multiply(A).sum(0)).ravel()); C = sp.vstack([IF, Bm[live]]).tocsr(); sc = 1 / np.sqrt(np.asarray(C.multiply(C) @ su**2).ravel()).clip(1e-300); d = sp.diags; As, Cs = (A @ d(su)).tocsr(), (d(sc) @ C @ d(su)).tocsr(); nc = len(sc)
    M = sp.bmat([[-sp.identity(na), As, None], [As.T, sp.csr_matrix((n, n)), Cs.T], [None, Cs, None]]).tocsr() + 0 * sp.identity(na + n + nc, format='csr'); M.sort_indices(); ps = PyPardisoSolver(mtype=11); ps.factorize(M)
    At, Ct, Ft, It, Bt = (X.T.tocsr() for X in (A, C, F, I, Bm[live])); r, u, p = np.zeros((na, k), LD), np.zeros((n, k), LD), np.zeros((nc, k), LD); S, G = su[:, None], sc[:, None]; ni = I.shape[0]; yL, mL, fL = y.astype(LD), m[live].astype(LD), f.astype(LD)
    def res():
        Fu = mul(F, u) - yL; q = G * p                                # each flow's own remainder first, sums after
        return np.vstack([r - mul(A, u), S * (fL - mul(At, r) - mul(Ft, mul(It, q[:ni])) - mul(Bt, q[ni:])), -G * np.vstack([mul(I, Fu), mul(Bm[live], u) - mL])])
    Z, Q, h, b = [], [], [], res(); nr = lambda x: np.sqrt((x.astype(float)**2).sum(0)); b0 = nr(b).clip(1e-300)
    for it in range(rounds):
        t = nr(b).clip(1e-300); x = np.asarray(ps.solve(M, np.asfortranarray((b / t).astype(float)))).reshape(b.shape).astype(LD) * t; i0, i1 = na, na + n
        r, u, p = r + x[:i0], u + S * x[i0:i1], p + x[i1:]; b = res()
        dr = nr(mul(A, S * x[i0:i1])); h.append(float((dr / nr(mul(A, u)).clip(1e-300)).max()))
        if not np.isfinite(h[-1]) or h[-1] < 1e-15 or it > 8 and h[-1] > .5 * min(h[-7:-1]): break
    ps.free_memory(everything=True)
    return u, dict(last=h[-1], best=min(h), its=len(h), rest=float((nr(b) / b0).max()))
