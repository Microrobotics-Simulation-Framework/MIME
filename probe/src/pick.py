"""Scalar slow patterns found region by region. Region: the leaves within `reach` of a vertex of the merged lattice; functions: those alive only there.
In a frame orthonormal in energy: the sum of the projections on the leaf stars and on the merged functions inside the region. A direction this sum reaches with weight under theta is slow; it is kept if its centre of energy lies nearest to this vertex.
Each kept scalar gives three coarse functions (one a component)."""
import numpy as np
import scipy.sparse as sp

C8 = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def orth(M, tol=1e-9):
    c = np.linalg.norm(M, axis=0)
    if not (c > 0).any():
        return np.zeros((len(M), 0))
    U, s, _ = np.linalg.svd(M[:, c > 0] / c[c > 0], full_matrices=False)
    return U[:, s > tol * s[0]]


def pick(dc, fm, Et, H, theta, reach=1.):
    """Et: merged scalar functions in the leaf ones; H: spacing of the merged lattice"""
    S = fm.S
    Et = Et.tocsc()
    x0, h = np.array([l.x0 for l in dc.leaves]), np.array([l.h for l in dc.leaves])
    mid = x0 + h[:, None] / 2
    vs = sorted({tuple(v) for i in range(len(x0)) for v in (np.floor((x0[i] - S.org) / H + 1e-9).astype(int) + C8).tolist()})
    R, C, V, n, low, at_, sizes, work = [], [], [], 0, [], [], [], 0
    fsupp = {}
    for v in vs:
        p = S.org + np.array(v) * H
        lv = np.nonzero((abs(mid - p) < reach * H).all(1))[0].tolist()
        L = set(lv)
        js = sorted({g for i in lv for g in fm.incell[i] if fm.g[g].supp <= L})
        J = fm.cols(js)
        if not len(J):
            continue
        at = np.full(fm.n, -1)
        at[J] = np.arange(len(J))
        A, own = [], []
        for i in lv:
            q, Z, _ = dc.sq[i]
            k = at[q]
            B = np.zeros((len(Z), len(J)))
            B[:, k[k >= 0]] = Z[:, k >= 0]
            A.append(B), own.append(np.full(len(Z), i))
        A, own = np.concatenate(A), np.concatenate(own)
        c = np.linalg.norm(A, axis=0)
        U, s, W = np.linalg.svd(A / c, full_matrices=False)
        k = s > 1e-12 * s[0]
        D = s[k][:, None] * W[k]
        G = np.zeros((len(D), len(D)))
        cs = {tuple(t) for i in lv for t in (np.round((x0[i] - S.org) / h[i]).astype(int) + C8).tolist()}
        hs = h[lv[0]]
        for u in cs:                                                      # the stars of the leaf lattice, as far as they lie in the region (one leaf size)
            z = S.org + np.array(u) * hs
            st = {i for i in lv if (abs(mid[i] - z) < hs).all()}
            jj = [g for g in js if fm.g[g].supp <= st]
            if jj:
                B = orth(D[:, at[fm.cols(jj)]])
                G += B @ B.T
        cand = np.unique(Et[J].indices) if False else np.unique(Et.tocsr()[J].indices)
        ok = [q for q in cand if (at[Et.indices[Et.indptr[q]:Et.indptr[q + 1]]] >= 0).all()]
        if ok:
            B = orth(D @ (c[:, None] * Et[J][:, ok].toarray()))
            G += B @ B.T
        e, Q = np.linalg.eigh(G)
        sizes.append(len(J)), low.append(float(e[0]))
        for q in range(len(e)):
            if e[q] >= theta:
                break
            x = W[k].T @ (Q[:, q] / s[k]) / c
            en = ((A @ x)**2)
            ce = np.array([(en * mid[own][:, d]).sum() for d in range(3)]) / en.sum()
            if (np.floor((ce - S.org) / H + .5).astype(int) == np.array(v)).all():
                R.append(J), C.append(np.full(len(J), n)), V.append(x)
                at_.append(ce)
                n += 1
    if not n:
        return sp.csr_matrix((fm.n, 0)), low, sizes, at_
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (fm.n, n)), low, sizes, at_
