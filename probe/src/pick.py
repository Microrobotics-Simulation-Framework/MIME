"""Scalar slow patterns of the leaf functions, found region by region at the merge of the lattice level K.
Region: the leaves of level K or coarser that lie in the box of +- one merged cell round a vertex of the lattice K - 1. Functions: the scalar leaf functions alive only there.
In a frame orthonormal in energy: G = sum of the projections on the stars (functions alive inside one function's set of leaves) and on the merged functions that lie in the region.
A direction with G under theta is slow: the sweeps and the merged functions see little of it. The region nearest to its centre of energy keeps it. Three coarse functions each, one a component, on the first merged level only."""
import numpy as np
import scipy.sparse as sp

C8 = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def orth(M, tol=1e-9):
    c = np.linalg.norm(M, axis=0)
    if not (c > 0).any():
        return np.zeros((len(M), 0))
    U, s, _ = np.linalg.svd(M[:, c > 0] / c[c > 0], full_matrices=False)
    return U[:, s > tol * s[0]]


def pick(dc, fm, E1, now, K, theta, st):
    """fm: the leaf functions' space; E1: merged scalar functions in the present ones; now: leaf scalar function -> present number, -1 if gone.
    Returns the patterns in the present functions (a column each)."""
    S = fm.S
    H = S.h0 / 2.**(K - 1)
    Ec, Er = E1.tocsc(), E1.tocsr()
    x0, h = np.array([l.x0 for l in dc.leaves]), np.array([l.h for l in dc.leaves])
    lev = np.array([l.k for l in dc.leaves])
    mid = x0 + h[:, None] / 2
    vs = sorted({tuple(v) for i in np.nonzero(lev == K)[0] for v in (np.floor((x0[i] - S.org) / H + 1e-9).astype(int) + C8).tolist()})
    R, C, V, n = [], [], [], 0
    live = lev <= K
    for v in vs:
        p = S.org + np.array(v) * H
        lv = np.nonzero((abs(mid - p) + h[:, None] / 2 <= H * (1 + 1e-9)).all(1) & live)[0].tolist()
        L = set(lv)
        js = sorted({g for i in lv for g in fm.incell[i] if fm.g[g].supp <= L})
        J = fm.cols(js)
        js = [g for g in js if (now[np.arange(fm.off[g], fm.off[g + 1])] >= 0).all()]
        if len(J) != sum(fm.g[g].n for g in js):
            st['gone'] += 1
            J = fm.cols(js)
        if not len(J):
            continue
        at = np.full(fm.n, -1)
        at[J] = np.arange(len(J))
        A, own = [], []
        for i in lv:
            q, Z, _ = dc.sq[i]
            k = at[q]
            if not (k >= 0).any():
                continue
            B = np.zeros((len(Z), len(J)))
            B[:, k[k >= 0]] = Z[:, k >= 0]
            A.append(B), own.append(np.full(len(Z), i))
        A, own = np.concatenate(A), np.concatenate(own)
        c = np.linalg.norm(A, axis=0)
        s, W = np.linalg.svd(np.linalg.qr(A / c, mode='r'))[1:]
        k = s > 1e-12 * s[0]
        D = s[k][:, None] * W[:len(s)][k]
        G = np.zeros((len(D), len(D)))
        kept = []
        for q in sorted({fm.g[g].supp for g in js}, key=len, reverse=True):
            if not any(q <= o for o in kept):
                kept.append(q)
        for q in kept:
            B = orth(D[:, at[fm.cols([g for g in js if fm.g[g].supp <= q])]])
            st['star'] += B.shape[0] * B.shape[1]**2
            G += B @ B.T
        back = {int(now[j]): k_ for k_, j in enumerate(J)}
        ok, X = [], []
        for q in np.unique(Er[now[J]].indices):
            a, b = Ec.indptr[q], Ec.indptr[q + 1]
            t = [back.get(int(i), -1) for i in Ec.indices[a:b]]
            if min(t) >= 0:
                x = np.zeros(len(J))
                x[t] = Ec.data[a:b]
                X.append(x * c)
        if X:
            B = orth(D @ np.array(X).T)
            G += B @ B.T
        e, Q = np.linalg.eigh(G)
        st['regions'] += 1
        st['cubes'] += len(J)**3
        st['most'] = max(st['most'], len(J))
        st['low'].append(float(e[0]))
        for q in range(int((e < theta).sum())):
            x = W[:len(s)][k].T @ (Q[:, q] / s[k]) / c
            en = (A @ x)**2
            ce = np.array([(en * mid[own][:, d]).sum() for d in range(3)]) / en.sum()
            if (np.floor((ce - S.org) / H + .5).astype(int) == np.array(v)).all():
                R.append(now[J]), C.append(np.full(len(J), n)), V.append(x)
                n += 1
    st['picked'] += n
    st['numbers'] += sum(map(len, V))
    if not n:
        return sp.csr_matrix((E1.shape[0], 0))
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (E1.shape[0], n))
