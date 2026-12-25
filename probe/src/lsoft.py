"""soft.Soft ('car') with little memory: kept are each region's scalar patterns, their fluxes a wet part, one carrier a part and one triangle of the small matrix. Moments are taken out by the leaves' own functions when used."""
import os
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sl
import soft, carriers
from soft import nr

WORD = np.dtype(os.environ.get('WORD', 'float32'))                        # length of the numbers kept


class Lazy:
    """a leaf's scalar functions and root, made when read; the last few are held"""

    def __init__(s, roots, cols, hold=64):
        s.r, s.c, s.hold, s.k = roots, cols, hold, {}

    def __len__(s):
        return len(s.r)

    def __getitem__(s, i):
        if i >= len(s.r):
            raise IndexError
        if i not in s.k:
            if len(s.k) >= s.hold:
                s.k.pop(next(iter(s.k)))
            s.k[i] = soft.scalar(s.r[i], np.asarray(s.c[i]))
        return s.k[i]


class Regions(soft.Regions):
    def __init__(s, roots, cols, nf, rings):
        keep, soft.scalar = soft.scalar, lambda R, c: (np.unique(c // 3), None)
        try:
            super().__init__(roots, cols, nf, rings)
        finally:
            soft.scalar = keep
        s.sc = Lazy(roots, cols)


class Soft:
    def __init__(s, Y, P, E, theta=.3, rings=2, share=.25, keep=False):
        s.st, s.Q, s.Bm, s.n = {}, Y.Q, Y.Bm.tocsr(), Y.n
        n, nl = Y.n, Y.nl
        s.H = H = carriers.make(Y, out=False).astype(WORD).astype(float)    # rounded to the kept length at once: fluxes and matrix belong to what is kept
        inc, F = Y.Inc.tocsr(), Y.F.tocsr()
        g = Regions(Y.roots, Y.slots, n // 3, rings)
        out, s.b, m = [], [], 0
        root = lambda i: (np.asarray(Y.slots[i]), Y.roots[i].full())
        for lv, J, X in g.pick(E, theta, s.st, share):
            p = X.shape[1]
            X = (X / nr(X) * np.sqrt(len(X))).astype(WORD).astype(float)
            lv = np.array(lv)
            T = inc[lv]
            ps = np.nonzero(np.asarray(abs(T).sum(0)).ravel() == 2)[0]
            M = sp.hstack([full(J, X, n), H[:, ps]], format='csr')
            for _ in range(2):
                M = M - s.Q @ (s.Bm @ M)                                    # moments out
            M = M.tocsr()
            G = np.zeros((len(ps),) * 2)
            for i in sorted({i for j in np.unique(M[:, 3 * p:].tocoo().row // 3).tolist() for i in g.of[j]}):    # a carrier may reach a leaf beyond the region
                c, D = root(i)
                Z = D @ M[c][:, 3 * p:].toarray()
                k = np.nonzero(Z.any(0))[0]
                G[np.ix_(k, k)] += Z[:, k].T @ Z[:, k]
            Il = T[:, ps].toarray()
            c = 1 / np.sqrt(np.diag(G))
            L = np.linalg.cholesky(G * c * c[:, None])
            N = la.solve_triangular(L, (Il * c).T, lower=True)
            q = (T @ (F @ M[:, :3 * p])).toarray()
            y = c[:, None] * la.solve_triangular(L.T, np.linalg.lstsq(N.T, q, rcond=1e-11)[0])
            V = (M[:, :3 * p] - M[:, 3 * p:] @ sp.csr_matrix(y)).tocsr()
            s.b.append((J.astype(np.int32), np.asfortranarray(X, WORD), ps.astype(np.int32), np.asfortranarray(y, WORD), slice(m, m + 3 * p)))
            out.append(V)
            m += 3 * p
        s.m = m
        if not m:
            s.H = None
            return
        C = sp.hstack(out, format='csr')
        del out, g
        r, c_, v, K, big = [], [], [], sp.csc_matrix((m, m)), 0
        for i in range(nl):
            c, D = root(i)
            Z = C[c]
            k = np.unique(Z.indices)
            if len(k):
                Z = D @ Z[:, k].toarray()
                Z = Z.T @ Z
                r.append(np.repeat(k, len(k))), c_.append(np.tile(k, len(k))), v.append(Z.ravel())
                big += Z.size
            if big > 100000 or i == nl - 1 and big:                         # summed up as it comes
                K = K + sp.csc_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c_))), (m, m))
                r, c_, v, big = [], [], [], 0
        del r, c_, v
        s.d = 1 / np.sqrt(K.diagonal())
        K = (sp.diags(s.d) @ K @ sp.diags(s.d)).tocsc()
        f = sl.splu(K, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        piv = f.U.diagonal()
        assert (f.perm_r == f.perm_c).all() and (piv > 0).all(), 'pivot'
        s.st['pivot'], s.st['fill'], s.st['m'] = float(piv.min()), int(f.L.nnz), m
        s.perm = np.argsort(f.perm_c).astype(np.int32)
        s.L = supernodes((f.L @ sp.diags(np.sqrt(piv))).tocsc(), WORD)
        s.keep = C @ sp.diags(s.d) if keep else None
        s.f = f if keep else None
        # one region after the other: carriers used only
        used = np.unique(np.concatenate([b[2][abs(b[3]).max(1) > 0] for b in s.b]))
        at = np.full(H.shape[1], -1)
        at[used] = np.arange(len(used))
        s.H = H[:, used].tocsc().astype(WORD)
        for i, (J, X, ps, y, z) in enumerate(s.b):
            k = at[ps] >= 0
            s.b[i] = J, X, at[ps[k]].astype(np.int32), np.asfortranarray(y[k], WORD), z

    def bytes(s):
        if not s.m:
            return 0
        z = lambda x: x.data.nbytes + x.indices.nbytes + x.indptr.nbytes
        return dict(patterns=sum(b[1].nbytes + b[0].nbytes for b in s.b), fluxes=sum(b[3].nbytes + b[2].nbytes for b in s.b), carriers=z(s.H), factor=sum(b.nbytes + i.nbytes for _, _, i, b in s.L) + s.perm.nbytes + s.d.nbytes)

    def __call__(s, r):
        n = r.shape[1]
        r = r - s.Bm.T @ (s.Q.T @ r)
        h = s.H.T @ r
        r3 = r.reshape(-1, 3 * n)
        b = np.empty((s.m, n))
        for J, X, ps, y, z in s.b:
            b[z] = (X.astype(float).T @ r3[J]).reshape(-1, n) - y.astype(float).T @ h[ps]
        b = (s.d[:, None] * b)[s.perm]
        b = la_solve(s.L, b)
        a = np.empty_like(b)
        a[s.perm] = b
        a *= s.d[:, None]
        x, h = np.zeros((s.n // 3, 3 * n)), np.zeros((s.H.shape[1], n))
        for J, X, ps, y, z in s.b:
            x[J] += X.astype(float) @ a[z].reshape(-1, 3 * n)
            h[ps] -= y.astype(float) @ a[z]
        x = x.reshape(-1, n) + s.H @ h
        return x - s.Q @ (s.Bm @ x)


def full(J, X, n):
    p = X.shape[1]
    r = (3 * J[:, None, None] + np.arange(3)[None, None, :]) + np.zeros((1, p, 1), int)
    c = np.broadcast_to(3 * np.arange(p)[None, :, None] + np.arange(3)[None, None, :], r.shape)
    return sp.csr_matrix((np.broadcast_to(X[:, :, None], r.shape).ravel(), (r.ravel(), c.ravel())), (n, 3 * p))


def supernodes(L, word):
    """columns of L that share their rows, kept as one dense block; a column joins its neighbour whenever the two together take no more bytes"""
    L.sort_indices()
    m, out, a = L.shape[0], [], 0
    w0 = np.dtype(word).itemsize
    row = lambda j: L.indices[L.indptr[j]:L.indptr[j + 1]]
    cost = lambda k, w: k * (w * w0 + 4) + 200                               # 200: what the interpreter keeps for a block
    while a < m:
        S, e = row(a), a + 1
        while e < m and len(S) > e - a and S[e - a] == e:
            T = np.union1d(S, row(e))
            if cost(len(T), e - a + 1) > cost(len(S), e - a) + cost(len(row(e)), 1):
                break
            S, e = T, e + 1
        out.append((a, e, S.astype(np.int32), np.asfortranarray(L[S][:, a:e].toarray(), word)))
        a = e
    return out


def la_solve(L, b):
    for a, e, S, B in L:
        B = B.astype(float)
        b[a:e] = la.solve_triangular(B[:e - a], b[a:e], lower=True, check_finite=False)
        b[S[e - a:]] -= B[e - a:] @ b[a:e]
    for a, e, S, B in reversed(L):
        B = B.astype(float)
        b[a:e] = la.solve_triangular(B[:e - a], b[a:e] - B[e - a:].T @ b[S[e - a:]], lower=True, trans='T', check_finite=False)
    return b


def around(S, P, b):
    """the coarse part before and after the unchanged cycle"""
    one = S.cycle

    def cycle(r):
        x = b(r)
        x += one(P.rest(r - S.KE(x)[0]))
        x += b(P.rest(r - S.KE(x)[0]))
        return x
    return cycle
