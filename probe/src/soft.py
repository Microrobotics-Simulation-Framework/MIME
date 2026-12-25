"""Soft scalar patterns of the leaf functions, wider than a star, as a small coarse part of their own beside an unchanged cycle.
Region: a star (the leaves one function lives on) grown by RINGS rings; neighbours are leaves that share a function. All read from the leaves' lists of functions and energy roots."""
import os
import numpy as np
import scipy.linalg as la
from scipy.linalg.blas import dsyrk as syrk
import scipy.sparse as sp
import scipy.sparse.linalg as sl

SHARE = float(os.environ.get('SHARE', '.5'))
nr = lambda x: np.linalg.norm(x, axis=0)


def orth(M, tol=1e-9):
    c = nr(M)
    if not (c > 0).any():
        return np.zeros((len(M), 0))
    U, s, _ = np.linalg.svd(M[:, c > 0] / c[c > 0], full_matrices=False)
    return U[:, s > tol * s[0]]


def tria(A, n):
    """triangle of the QR of a list of blocks, which is emptied"""
    B, at = np.zeros((sum(map(len, A)), n), order='F'), 0
    while A:
        b = A.pop(0)
        B[at:at + len(b)] = b
        at += len(b)
    return np.array(la.qr(B, mode='r', overwrite_a=True, check_finite=False)[0][:n], order='F')


def scalar(R, cols):
    """a leaf's scalar functions and energy root: the three components' own blocks together make four times the scalar energy"""
    D = R.full()
    q = np.unique(cols // 3)
    at = np.searchsorted(q, cols // 3)
    M = np.zeros((3 * len(D), len(q)))
    for d in range(3):
        k = np.nonzero(cols % 3 == d)[0]
        M[d * len(D):(d + 1) * len(D), at[k]] = D[:, k] / 2
    return q, np.linalg.qr(M, mode='r')


class Regions:
    def __init__(s, roots, cols, nf, rings):
        s.sc = [scalar(R, np.asarray(c)) for R, c in zip(roots, cols)]
        s.nl = len(s.sc)
        s.of = [[] for _ in range(nf)]
        for i, (q, _) in enumerate(s.sc):
            for j in q.tolist():
                s.of[j].append(i)
        s.supp = [frozenset(a) for a in s.of]
        s.stars = []
        inl = [[] for _ in range(s.nl)]
        for q in sorted(set(s.supp), key=lambda a: (-len(a), sorted(a))):
            if not any(q <= s.stars[k] for k in inl[next(iter(q))]):
                for i in q:
                    inl[i].append(len(s.stars))
                s.stars.append(q)
        s.near = [set().union(*(s.stars[k] for k in inl[i])) for i in range(s.nl)]
        # centres: stars taken in turn until each star lies within one ring of a centre
        s.cent, done, dist = [], [False] * len(s.stars), np.full(s.nl, 99)
        s.own = np.full(s.nl, -1)
        for k in sorted(range(len(s.stars)), key=lambda k: sorted(s.stars[k])):
            if done[k]:
                continue
            L, c = set(s.stars[k]), len(s.cent)
            for r in range(rings + 1):
                for i in L:
                    if r < dist[i]:
                        dist[i], s.own[i] = r, c
                if r == 1:
                    for j in {j for i in L for j in inl[i]}:
                        done[j] = done[j] or s.stars[j] <= L
                if r < rings:
                    L = set().union(*(s.near[i] for i in L))
            s.cent.append(frozenset(L))

    def pick(s, E, theta, st, share=SHARE):
        """E: merged functions in the leaf functions, one matrix a merge. Yields (region, functions, patterns)"""
        Ec = [e.tocsc() for e in E]
        Er = [e.tocsr() for e in E]
        pos = np.full(len(s.of), -1)
        for c, L in enumerate(s.cent):
            lv = sorted(L)
            J = np.array(sorted({j for i in lv for j in s.sc[i][0].tolist() if s.supp[j] <= L}), int)
            if not len(J):
                continue
            pos[J] = np.arange(len(J))
            A, got = [], 0
            for i in lv:                                                    # triangle of the region's root, a few leaves at a time
                q, Z = s.sc[i]
                k = pos[q]
                B = np.zeros((len(Z), len(J)), order='F')
                B[:, k[k >= 0]] = Z[:, k >= 0]
                A.append(B)
                got += len(B)
                if got > .3 * len(J) and i != lv[-1]:
                    A = [tria(A, len(J))]
                    got = 0
            A = tria(A, len(J))
            cs = nr(A)
            A /= cs
            if len(A) == len(J) and abs(np.diag(A)).min() > 1e-12:         # frame orthonormal in energy: the triangle itself
                D, turn = A, lambda y, D=A: la.solve_triangular(D, y, check_finite=False)
            else:                                                           # dependent functions: singular directions, dead ones out
                sv, W = la.svd(A, check_finite=False)[1:]
                k = sv > 1e-12 * sv[0]
                W = W[:len(sv)][k]
                D, turn = sv[k][:, None] * W, lambda y, W=W, sv=sv[k]: W.T @ (y / sv)
                st['cut'] = st.get('cut', 0) + 1
                del sv, W
            del A
            G = np.zeros((len(D),) * 2, order='F')
            kept = []
            for q in sorted({s.supp[j] for j in J.tolist()}, key=len, reverse=True):
                if not any(q <= o for o in kept):
                    kept.append(q)
            for q in kept:
                B = orth(D[:, pos[[j for j in J.tolist() if s.supp[j] <= q]]])
                G = syrk(1., B, 1., G, lower=1, overwrite_c=1)
            for ec, er in zip(Ec, Er):
                X = []
                for q in np.unique(er[J].indices):
                    a, b = ec.indptr[q], ec.indptr[q + 1]
                    t = pos[ec.indices[a:b]]
                    if b - a > 1 and t.min() >= 0:                          # (one entry: a leaf function passed on, not a merged one)
                        x = np.zeros(len(J))
                        x[t] = ec.data[a:b]
                        X.append(x * cs)
                if X:
                    B = orth(D @ np.array(X).T)
                    G = syrk(1., B, 1., G, lower=1, overwrite_c=1)
            e, Q = la.eigh(G, lower=True, overwrite_a=True, subset_by_value=(-np.inf, theta), check_finite=False)
            del G
            st['regions'] = st.get('regions', 0) + 1
            st['most'] = max(st.get('most', 0), len(J))
            st['cubes'] = st.get('cubes', 0) + float(len(J))**3
            st['cand'] = st.get('cand', 0) + len(e)
            X = np.zeros((len(J), 0))
            if len(e):                                                      # the soft directions turned so that each lies as much as it can in the region's own leaves; those with over SHARE there stay
                X = turn(Q) / cs[:, None]
                M = np.zeros((len(e),) * 2)
                for i in lv:
                    if s.own[i] == c:
                        f, Z = s.sc[i]
                        z = pos[f]
                        Z = Z[:, z >= 0] @ X[z[z >= 0]]
                        M += Z.T @ Z
                sh, V = la.eigh(M)
                X = X @ V[:, sh > share]
            pos[J] = -1
            if X.shape[1]:
                st['picked'] = st.get('picked', 0) + X.shape[1]
                yield lv, J, X


class Soft:
    """how: opt (rows met by the region's least-energy field), car (by carriers of the faces), raw (not met; the caller's map does it)"""

    def __init__(s, Y, P, E, theta=.1, rings=2, how='car', share=SHARE):
        s.st, s.Y = {}, Y
        nl, n = Y.nl, Y.n
        g = Regions(Y.roots, Y.slots, n // 3, rings)
        A = sp.block_diag([R.full() for R in Y.roots], format='csr')
        A = (A @ sp.csr_matrix((np.ones(A.shape[1]), (np.arange(A.shape[1]), np.concatenate(Y.slots))), (A.shape[1], n))).tocsr()
        IF, Bm = (Y.Inc @ Y.F).tocsr(), Y.Bm.tocsr()
        if how == 'car':
            import carriers
            H = carriers.make(Y)                                          # one field a wet part, moments out
            GH = (A @ H).tocsr()
            GG = (GH.T @ GH).tocsr()
            inc = Y.Inc.tocsr()
        out, m = [], 0
        for lv, J, X in g.pick(E, theta, s.st, share):
            Jv = (3 * J[:, None] + np.arange(3)).ravel()
            Cv = np.kron(X, np.eye(3))
            full = sp.csr_matrix((Cv.ravel(), (np.repeat(Jv, Cv.shape[1]), np.tile(np.arange(Cv.shape[1]), len(Jv)))), (n, Cv.shape[1]))
            if how == 'opt':
                r3 = (3 * np.array(lv)[:, None] + np.arange(3)).ravel()
                B = np.concatenate([IF[lv][:, Jv].toarray(), Bm[r3][:, Jv].toarray()])
                D = A[:, Jv]
                D = D[np.unique(D.tocoo().row)].toarray()
                cs = nr(D)
                D, B = D / cs, B / cs
                R = np.linalg.qr(D, mode='r')
                u, sv, vt = np.linalg.svd(R)
                k = sv > 1e-12 * sv[0]
                T = (vt[k].T / sv[k])
                BT = B @ T
                y = np.linalg.lstsq(BT, B @ (Cv * cs[:, None]), rcond=1e-11)[0]
                Cv = Cv - T @ y / cs[:, None]
                full = sp.csr_matrix((Cv.ravel(), (np.repeat(Jv, Cv.shape[1]), np.tile(np.arange(Cv.shape[1]), len(Jv)))), (n, Cv.shape[1]))
            elif how == 'car':
                for _ in range(2):
                    full = full - Y.Q @ (Bm @ full)
                ps = np.nonzero(np.asarray(abs(inc[lv]).sum(0)).ravel() == 2)[0]
                Il, Gl = inc[lv][:, ps].toarray(), GG[ps][:, ps].toarray()
                c = 1 / np.sqrt(np.diag(Gl))
                L = np.linalg.cholesky(Gl * c * c[:, None])
                M = la.solve_triangular(L, (Il * c).T, lower=True)          # least flux energy y with I y = g: y = L^-T M (M'M)^+ g
                q = (IF[lv] @ full).toarray()
                y = c[:, None] * la.solve_triangular(L.T, np.linalg.lstsq(M.T, q, rcond=1e-11)[0])
                full = full - H[:, ps] @ sp.csr_matrix(y)
                s.st['flux'] = s.st.get('flux', 0) + y.size
            s.st['numbers'] = s.st.get('numbers', 0) + X.size
            out.append(full.tocsr())
            m += Cv.shape[1]
        s.m = m
        if not m:
            return
        C = sp.hstack(out, format='csr')
        d = 1 / np.sqrt(np.asarray((A @ C).multiply(A @ C).sum(0)).ravel())
        s.C = (C @ sp.diags(d)).tocsr()
        AC = (A @ s.C).tocsr()
        K = (AC.T @ AC).tocsc()
        s.st['full'], s.st['Knnz'] = int(s.C.nnz), int(K.nnz)
        s.st['left_sum'] = float(abs(IF @ s.C).max())
        if m < 2500:
            e, V = np.linalg.eigh(K.toarray())
            s.st['Klow'] = e[:3].tolist()
            k = e > 1e-10
            s.V = V[:, k] / np.sqrt(e[k])
            s.f = None
        s.f = sl.splu(K, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        s.st['fill'] = int(s.f.L.nnz)

    def __call__(s, r):
        b = s.C.T @ r
        return s.C @ (s.V @ (s.V.T @ b) if hasattr(s, 'V') else s.f.solve(b))
