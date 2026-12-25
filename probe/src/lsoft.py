"""soft.Soft ('car') with little memory: kept are each region's scalar patterns, their fluxes a wet part, one carrier a part and one triangle of the small matrix. Moments are taken out by the leaves' own functions when used."""
import os
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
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
    def __init__(s, Y, P, E, theta=.1, rings=2, share=.1):
        s.st, s.Q, s.Bm, s.n = {}, Y.Q, Y.Bm.tocsr(), Y.n
        n, nl = Y.n, Y.nl
        s.H = H = carriers.make(Y, out=False).astype(WORD).astype(float)    # rounded to the kept length at once: fluxes and matrix belong to what is kept
        inc, F = Y.Inc.tocsr(), Y.F.tocsr()
        g = Regions(Y.roots, Y.slots, n // 3, rings)
        s.b, m = [], 0
        touch = [[] for _ in range(nl)]                                    # a leaf's regions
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
            for i in {i for j in np.unique(M.tocoo().row // 3).tolist() for i in g.of[j]}:
                touch[i].append(len(s.b))
            del M
            s.b.append((J.astype(np.int32), np.asfortranarray(X, WORD), ps.astype(np.int32), np.asfortranarray(y, WORD), slice(m, m + 3 * p)))
            m += 3 * p
        s.m = m
        if not m:
            s.H = None
            return
        del g
        # one region after the other: carriers used only
        used = np.unique(np.concatenate([b[2][abs(b[3]).max(1) > 0] for b in s.b]))
        at = np.full(H.shape[1], -1)
        at[used] = np.arange(len(used))
        s.H = H[:, used].tocsc().astype(WORD)
        for i, (J, X, ps, y, z) in enumerate(s.b):
            k = at[ps] >= 0
            s.b[i] = J, X, at[ps[k]].astype(np.int32), np.asfortranarray(y[k], WORD), z
        s.factor(Y, touch)

    def factor(s, Y, touch):
        """the small matrix, summed leaf by leaf from what is kept into the blocks of its own triangle, and factored in place"""
        R = len(s.b)
        size = np.array([b[4].stop - b[4].start for b in s.b])
        near = [set() for _ in range(R)]
        for t in touch:
            for a in t:
                near[a].update(t)
        # order: the region whose elimination makes the smallest block next
        seq, below, left = [], [None] * R, set(range(R))
        for a in range(R):
            near[a].discard(a)
        while left:
            a = min(left, key=lambda a: (size[a] + sum(size[c] for c in near[a]), a))
            left.remove(a)
            seq.append(a)
            below[a] = near[a]
            for c in near[a]:
                near[c] |= near[a]
                near[c] -= {a, c}
        at = np.empty(R, int)
        at[seq] = np.arange(R)
        off = np.concatenate([[0], np.cumsum(size[seq])])
        s.perm = np.concatenate([np.arange(s.b[a][4].start, s.b[a][4].stop) for a in seq]).astype(np.int32)
        span = lambda k: np.arange(off[k], off[k + 1])
        rows = [[k] + sorted(at[c] for c in below[seq[k]]) for k in range(R)]
        place = [dict(zip(q, np.concatenate([[0], np.cumsum(size[[seq[j] for j in q]])]))) for q in rows]
        B = [np.zeros((sum(size[seq[j]] for j in q), size[seq[q[0]]]), WORD, order='F') for q in rows]
        # where a function or a part stands in a region's lists
        fun, part = [[] for _ in range(s.n // 3)], [[] for _ in range(s.H.shape[1])]
        for a, (J, _, ps, _, _) in enumerate(s.b):
            for r, j in enumerate(J.tolist()):
                fun[j].append((a, r))
            for r, j in enumerate(ps.tolist()):
                part[j].append((a, r))
        H, Q = s.H.tocsr(), s.Q.tocsr()
        for i, t in enumerate(touch):
            if not t:
                continue
            t = sorted(t, key=lambda a: at[a])
            c = np.asarray(Y.slots[i])
            o = dict(zip(t, np.concatenate([[0], np.cumsum(size[t])])))
            Z = np.zeros((len(c), sum(size[t])))
            for r, j in enumerate(c.tolist()):
                j, d = divmod(j, 3)
                for a, q in fun[j]:
                    x = s.b[a][1][q]
                    Z[r, o[a] + d:o[a] + 3 * len(x):3] = x
            Hc = H[c]
            pp = np.unique(Hc.indices)
            if len(pp):
                y = np.zeros((len(pp), Z.shape[1]))
                for r, j in enumerate(pp.tolist()):
                    for a, q in part[j]:
                        y[r, o[a]:o[a] + size[a]] = s.b[a][3][q]
                Z -= Hc[:, pp] @ y
            z = slice(3 * i, 3 * i + 3)
            Z -= Q[c][:, z] @ (s.Bm[z][:, c] @ Z)
            Z = Y.roots[i].full() @ Z
            G = Z.T @ Z
            for a in t:
                k = at[a]
                w = slice(o[a], o[a] + size[a])
                for e in t:
                    if at[e] >= k:
                        r = place[k][at[e]]
                        B[k][r:r + size[e], :] += G[o[e]:o[e] + size[e], w].astype(WORD)
        del fun, part, H
        dg = np.concatenate([np.diag(b[:b.shape[1]]).astype(float) for b in B])
        d = 1 / np.sqrt(dg)
        s.d = np.empty(s.m)
        s.d[s.perm] = d
        S = [np.concatenate([span(j) for j in q]).astype(np.int32) for q in rows]
        fed, piv = [[] for _ in range(R)], np.inf
        for k in range(R):
            W = d[S[k]][:, None] * B[k].astype(float) * d[off[k]:off[k + 1]]
            for j in fed[k]:
                r = place[j][k]
                L = B[j][r:].astype(float)
                W[np.searchsorted(S[k], S[j][r:])] -= L @ L[:size[seq[k]]].T
            w = W.shape[1]
            T = np.linalg.cholesky((W[:w] + W[:w].T) / 2)
            piv = min(piv, float(np.diag(T).min())**2)
            B[k][:w] = T
            B[k][w:] = la.solve_triangular(T, W[w:].T, lower=True, check_finite=False).T
            for j in rows[k][1:]:
                fed[j].append(k)
        s.L = [(int(off[k]), int(off[k + 1]), S[k], B[k]) for k in range(R)]
        s.st['pivot'], s.st['fill'], s.st['m'] = piv, int(sum(b.size for b in B)), s.m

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
