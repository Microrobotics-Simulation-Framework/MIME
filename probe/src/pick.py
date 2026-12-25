"""Scalar slow patterns of the present functions, found region by region at the merge of the lattice level K; the same rule at every merge.
Region: the present cells that lie in the box of +- one merged cell round a vertex of the lattice K - 1. Functions: the scalar functions alive only there.
In a frame orthonormal in energy: G = sum of the projections on the stars (functions alive inside one function's set of cells) and on the merged functions that lie in the region.
A direction with G under theta is slow: the sweeps and the merged functions see little of it. The region nearest to its centre of energy keeps it. Three coarse functions each, one a component; they end at the next merge, where the next patterns take over."""
import os
import numpy as np
import scipy.sparse as sp

REACH = float(os.environ.get('REACH', '1'))                          # half width of a region in merged cells
C8 = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def orth(M, tol=1e-9):
    c = np.linalg.norm(M, axis=0)
    if not (c > 0).any():
        return np.zeros((len(M), 0))
    U, s, _ = np.linalg.svd(M[:, c > 0] / c[c > 0], full_matrices=False)
    return U[:, s > tol * s[0]]


def up(roots, ch, E):
    """scalar roots of the next level's cells: (functions, root) of the children taken to the merged functions"""
    E, out = E.tocsr(), []
    for c in ch:
        P = [(E[roots[i][0]].tocsc(), roots[i][1]) for i in c]
        J = np.unique(np.concatenate([np.nonzero(np.diff(p.indptr))[0] for p, _ in P]))
        M = np.concatenate([Z @ p[:, J].toarray() for p, Z in P])
        out.append((J, np.linalg.qr(M, mode='r') if len(M) > len(J) else M))
    return out


def pick(org, h0, cells, roots, E1, K, theta, st):
    """cells: (level, index) of the present cells; roots: a cell's (scalar functions, energy root); E1: merged scalar functions in the present ones"""
    H = h0 / 2.**(K - 1)
    nf = E1.shape[0]
    if K < int(os.environ.get('DOWN', '-99')):                         # DOWN: patterns at the merges of level DOWN and finer only (a test)
        st['by'].append(0)
        return sp.csr_matrix((nf, 0))
    Ec, Er = E1.tocsc(), E1.tocsr()
    lev = np.array([k for k, _ in cells])
    h = h0 / 2.**lev
    x0 = org + np.array([I for _, I in cells]) * h[:, None]
    mid = x0 + h[:, None] / 2
    supp = [[] for _ in range(nf)]
    for i, (q, Z) in enumerate(roots):
        for j in q:
            supp[j].append(i)
    supp = [frozenset(a) for a in supp]
    vs = sorted({tuple(v) for i in np.nonzero(lev == K)[0] for v in (np.floor((x0[i] - org) / H + 1e-9).astype(int) + C8).tolist()})
    R, C, V, n = [], [], [], 0
    for v in vs:
        p = org + np.array(v) * H
        lv = np.nonzero((abs(mid - p) + h[:, None] / 2 <= REACH * H * (1 + 1e-9)).all(1))[0].tolist()
        L = frozenset(lv)
        J = np.array(sorted({j for i in lv for j in roots[i][0].tolist() if supp[j] <= L}), int)
        if not len(J):
            continue
        at = np.full(nf, -1)
        at[J] = np.arange(len(J))
        A, own = [], []
        for i in lv:
            q, Z = roots[i]
            k = at[q]
            if not (k >= 0).any():
                continue
            B = np.zeros((len(Z), len(J)))
            B[:, k[k >= 0]] = Z[:, k >= 0]
            A.append(B), own.append(np.full(len(Z), i))
        A, own = np.concatenate(A), np.concatenate(own)
        c = np.linalg.norm(A, axis=0)
        c[c == 0] = 1
        s, W = np.linalg.svd(np.linalg.qr(A / c, mode='r'))[1:]
        k = s > 1e-12 * s[0]
        W = W[:len(s)][k]
        D = s[k][:, None] * W
        G = np.zeros((len(D), len(D)))
        kept = []
        for q in sorted({supp[j] for j in J}, key=len, reverse=True):
            if not any(q <= o for o in kept):
                kept.append(q)
        for q in kept:
            B = orth(D[:, at[[j for j in J if supp[j] <= q]]])
            G += B @ B.T
        X = []
        for q in np.unique(Er[J].indices):
            a, b = Ec.indptr[q], Ec.indptr[q + 1]
            t = at[Ec.indices[a:b]]
            if t.min() >= 0:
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
            x = W.T @ (Q[:, q] / s[k]) / c
            en = (A @ x)**2
            ce = np.array([(en * mid[own][:, d]).sum() for d in range(3)]) / en.sum()
            if (np.floor((ce - org) / H + .5).astype(int) == np.array(v)).all():
                R.append(J), C.append(np.full(len(J), n)), V.append(x)
                n += 1
    st['picked'] += n
    st['by'].append(n)
    st['numbers'] += sum(map(len, V))
    if not n:
        return sp.csr_matrix((nf, 0))
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (nf, n))
