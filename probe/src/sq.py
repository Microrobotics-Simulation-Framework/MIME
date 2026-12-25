"""A second coarse space apart from the solver levels: for each lattice vertex of spacing H (and, with mid, each mid-edge, mid-face and centre) the leaf field nearest in energy to w * (w * tent), among the functions alive only within `reach` of it, for each component. Its matrix is formed once and factored."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

C8 = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def fits(dc, fm, H, reach, fields=1):
    S = fm.S
    x0 = np.array([l.x0 for l in dc.leaves])
    h = np.array([l.h for l in dc.leaves])
    mid = x0 + h[:, None] / 2
    vs = {tuple(v) for i in range(len(x0)) for v in (np.floor((x0[i] - S.org) / H + 1e-9).astype(int) + C8).tolist()}
    R, C, V, n, kept = [], [], [], 0, []
    fit, sizes = [], []
    for v in sorted(vs):
        p = S.org + np.array(v) * H
        lv = np.nonzero((abs(mid - p) < reach).all(1))[0].tolist()
        L = set(lv)
        js = sorted({g for i in lv for g in fm.incell[i] if fm.g[g].supp <= L})
        J = fm.cols(js)
        if not len(J):
            continue
        at = {int(c): k for k, c in enumerate(J)}
        A, b = [], []
        for i in lv:
            q, Z, T = dc.sq[i]
            k = np.array([at.get(int(c), -1) for c in q])
            ok = k >= 0
            B = np.zeros((len(Z), len(J)))
            B[:, k[ok]] = Z[:, ok]
            A.append(B)
            b.append(T[:, :8] @ np.prod(np.maximum(1 - abs((x0[i] + C8 * h[i] - p) / H), 0), 1))
        A, b = np.concatenate(A), np.concatenate(b)
        nb = np.linalg.norm(b)
        if not nb > 0:
            continue
        c = np.linalg.norm(A, axis=0)
        U, sv, W = np.linalg.svd(A / c, full_matrices=False)
        k = sv > 1e-12 * sv[0]
        x = W[k].T @ ((U[:, k].T @ b) / sv[k]) / c
        e = np.linalg.norm(A @ x)
        if not e > 0:
            continue
        fit.append(float(np.linalg.norm(A @ x - b) / nb)), sizes.append(len(J))
        R.append(J), C.append(np.full(len(J), n)), V.append(x / e)
        n += 1
        kept.append(v)
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (fm.n, n)), fit, sizes, np.array(kept)


class Square:
    def __init__(s, Y, H, reach):
        X, s.fit, s.sizes, _ = fits(Y, Y.sp, H, reach)
        s.E = sp.kron(X, sp.identity(3), format='csr')
        s.Et = s.E.T.tocsr()
        DE = (Y.sparse_root() @ s.E).toarray()
        U, sv, W = np.linalg.svd(DE, full_matrices=False)                 # a test: dense
        k = sv > 1e-10 * sv[0]
        s.W = W[k].T / sv[k]
        s.kept, s.C, s.fill, s.lumps = int(k.sum()), X, 0, float(sv[k][-1] / sv[0])

    def __call__(s, r):
        return s.E @ (s.W @ (s.W.T @ (s.Et @ r)))

    def bytes(s):
        return s.C.nnz * 12
