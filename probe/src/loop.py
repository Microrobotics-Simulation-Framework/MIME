"""Block CG, single CG, measures, direct solve."""
import math
import numpy as np
import scipy.sparse as sp

RAUG = 100.0
SHIFT = float(__import__("os").environ.get("SHIFT", 1e-9))


class Sys:
    def __init__(s, l, pj):
        s.l, s.B, s.pj = l, l.G, pj
        s.BT = s.B.T.tocsr()

    def K(s, x):
        return s.l.Dty(s.l.Dx(x))

def rebase(l, tol=1e-4):
    """Block change of unknowns for the direct solve: where the functions on a point's cells are nearly dependent
    (scaled singular value under tol), the functions that take part are made orthonormal in energy, group by group.
    Every direction is kept (only below 1e-14 is left out). tol only says where the change is made, not the answer."""
    Sc = l.S.tocsc()
    Sc.sort_indices()
    sup = sorted({tuple(Sc.indices[Sc.indptr[j]:Sc.indptr[j + 1]].tolist()) for j in range(l.n)})
    par = {}

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    least = 1.0
    for q in sup:
        C = l.inside(q)
        A = l.root(C, q)[0]
        A = A / np.linalg.norm(A, axis=0)
        w, V = np.linalg.eigh(A.T @ A)
        if w[0] > tol**2:
            continue
        s_, Vt = np.linalg.svd(np.linalg.qr(A, mode='r') if len(A) > len(C) else A)[1:]
        least = min(least, s_[-1])
        for v in Vt[s_ < tol]:
            g = [int(c) for c in C[np.abs(v) > 1e-6 * np.abs(v).max()]]
            for c in g:
                par.setdefault(c, c)
            for c in g[1:]:
                par[find(c)] = find(g[0])
    groups = {}
    for c in par:
        groups.setdefault(find(c), []).append(c)
    I, J, V, col = [], [], [], 0
    rest = np.setdiff1d(np.arange(l.n), np.fromiter(par, int) if par else np.zeros(0, int))
    I.append(rest), J.append(np.arange(len(rest))), V.append(np.ones(len(rest)))
    col, cut, big = len(rest), 0, 0
    for g in groups.values():
        C = np.sort(np.array(g))
        cs = np.nonzero(np.asarray(l.S[:, C].sum(1)).ravel())[0]
        A = l.root(C, cs)[0]
        c = np.linalg.norm(A, axis=0)
        s_, Vt = np.linalg.svd(np.linalg.qr(A / c, mode='r'))[1:]
        k = s_ > 1e-14 * s_[0]
        cut += int((~k).sum())
        big = max(big, len(C))
        T = (Vt[k].T / s_[k]) / c[:, None]
        I.append(np.repeat(C, T.shape[1])), J.append(np.tile(np.arange(col, col + T.shape[1]), len(C))), V.append(T.ravel())
        col += T.shape[1]
    T = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (l.n, col))
    return T, dict(groups=len(groups), biggest=big, functions=len(par), left_out=cut, least_scaled=float(least))


class Direct:
    """Symmetric indefinite factor (weighted matching) of the shifted, scaled system in the unknowns z, U = T z; refined with the
    unshifted operator through the root until the correction's energy stops falling."""
    def __init__(d, S, log=print):
        from pypardiso import PyPardisoSolver
        l = S.l
        d.S, (T, d.info) = S, rebase(l)
        d.T = T
        n, m = T.shape[1], S.B.shape[0]
        d.n = n
        Bz = (S.B @ T).tocsr()
        A = RAUG * sp.triu(Bz.T @ Bz, format='csr')
        for q in range(0, len(l.D), 1500):
            I, J, V = [], [], []
            for D, c in zip(l.D[q:q + 1500], l.cols[q:q + 1500]):
                t = T[c]
                cj = np.unique(t.indices)
                Dz = D @ t[:, cj].toarray()
                a, b = np.triu_indices(len(cj))
                I.append(cj[a].astype(np.int32)), J.append(cj[b].astype(np.int32)), V.append((Dz.T @ Dz)[a, b])
            A = A + sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n))
        del I, J, V
        d.su = su = 1 / np.sqrt(A.diagonal())
        Bs = Bz @ sp.diags(su)
        q = np.asarray(Bs.multiply(Bs).sum(1)).ravel()
        d.sr = np.where(q > 0, 1 / np.sqrt(np.where(q > 0, q, 1)), 0.0)
        Bs = sp.diags(d.sr) @ Bs
        A = sp.diags(su) @ A @ sp.diags(su)
        M = sp.bmat([[A, Bs.T], [None, -SHIFT * sp.identity(m)]], format='csr')
        del A
        M.sort_indices()
        log('matrix', M.shape[0], 'entries', M.nnz)
        d.M = M
        d.ps = ps = PyPardisoSolver(mtype=-2, size_limit_storage=0)
        for i, v in {1: 1, 2: 2, 8: 2, 10: 13, 11: 1, 13: 1, 18: -1, 21: 1}.items():
            ps.set_iparm(i, v)
        ps.factorize(M)
        d.info['factor_entries'] = int(ps.get_iparm(18))
        log('factor', d.info['factor_entries'])

    def solve(d, F, G, rounds=25):
        S, su, sr, T, n = d.S, d.su, d.sr, d.T, d.n
        l, pj = S.l, S.pj
        f, g = F + RAUG * (S.BT @ G), G
        U, p = np.zeros((l.n, F.shape[1])), np.zeros((len(sr), F.shape[1]))
        fn = np.sqrt((f**2).sum(0) + (g**2).sum(0))
        fn = np.where(fn > 0, fn, 1)
        hist, corr = [], []
        for it in range(rounds + 1):
            BU = S.B @ U
            r1 = f - S.K(U) - RAUG * (S.BT @ BU) - S.BT @ pj(p)
            r2 = pj(g - BU)
            hist.append(float((np.sqrt((r1**2).sum(0) + (r2**2).sum(0)) / fn).max()))
            if it == rounds or (len(corr) > 2 and min(corr[-2:]) > 0.5 * min(corr[:-2])):
                break
            z = d.ps.solve(d.M, np.asfortranarray(np.concatenate([su[:, None] * (T.T @ r1), sr[:, None] * r2])))
            z = z.reshape(len(z), -1)
            dU = T @ (su[:, None] * z[:n])
            U = U + dU
            p = pj(p + sr[:, None] * z[n:])
            nu = np.linalg.norm(l.Dx(U), axis=0)
            corr.append(float((np.linalg.norm(l.Dx(dU), axis=0) / np.where(nu > 0, nu, 1)).max()))
        return U, p, dict(residual=hist[-1], rounds=len(hist) - 1, last_corrections=corr[-3:])

    def free(d):
        d.ps.free_memory(everything=True)
