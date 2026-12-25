"""One unit flux for each wet part of a face, and one pressure for each leaf: a coarse correction whose matrix is a graph Laplacian over the leaves.
Carrier of a part: least-diagonal-norm field of the shared functions that live on the part's two leaves (and as few others as possible), unit flux through the part, every other cut of those leaves zero;
its three moments a leaf are removed by the leaf's own functions (Q, Bm), which the by-face map stores already.
lump: the flux energy is replaced by its scaled Gershgorin bound R (diagonal, never under the true one); exact: the true flux matrix, by a sparse factor with the leaf sums as rows (test only)."""
import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from flowf import Forest

nr = lambda x: np.linalg.norm(x, axis=0)


class Film:
    def __init__(s, Y, fo, kind='lump', wide=os.environ.get('CAR', 'all')):
        s.Y, s.kind, F = Y, kind, Y.F.tocsr()
        Sp, cellof = Y.sp, Y.cell
        leafof = np.empty(Y.nl, np.int64)
        leafof[cellof] = np.arange(Y.nl)
        inc = [[] for _ in range(Y.nl)]
        for p, (i, j) in enumerate(Y.pi):
            inc[i].append(p), inc[j].append(p)
        r, c, v, s.big, s.bad = [], [], [], 0, 0
        for p, (i0, j0) in enumerate(Y.pi):
            i, j = cellof[i0], cellof[j0]
            js = [g for g in Sp.incell[i] if j in Sp.g[g].supp]
            if wide == 'min':
                m = min(len(Sp.g[g].supp) for g in js)
                js = [g for g in js if len(Sp.g[g].supp) == m]
            L = set().union(*(Sp.g[g].supp for g in js))
            if len(L) > 2:
                js = sorted({g for x in L for g in Sp.incell[x] if len(Sp.g[g].supp) > 1 and Sp.g[g].supp <= L})
            J = (3 * Sp.cols(js)[:, None] + np.arange(3)).ravel()
            lv = sorted(leafof[x] for x in L)
            at = {x: q for q, x in enumerate(lv)}
            ps = sorted({q for x in lv for q in inc[x] if Y.pi[q][0] in at and Y.pi[q][1] in at}, key=lambda q: (q != p, q))
            f2 = Forest(len(lv), np.array([[at[x] for x in Y.pi[q]] for q in ps]), Y.sg[np.array(ps)], -np.arange(len(ps)).astype(float))
            dc = 1 / np.sqrt(Y.kd[J])
            W = (f2.Z @ (F[ps][:, J] @ sp.diags(dc))).toarray().T
            cw = nr(W)
            q, R = np.linalg.qr(W / cw)
            e = np.zeros(len(cw))
            e[f2.pos[0]] = 1 / cw[f2.pos[0]]
            x = dc * (q @ np.linalg.solve(R.T, e))
            r.append(J), c.append(np.full(len(J), p)), v.append(x)
            s.big = max(s.big, len(J))
        np_ = len(Y.pi)
        s.C = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (Y.n, np_))
        s.C.eliminate_zeros()
        s.Ct = s.C.T.tocsr()
        A = Y.sparse_root() if Y.D[0] is not None else None
        H = (s.C - Y.Q @ (Y.Bm @ s.C)).tocsr()
        s.DH = (A @ H).tocsr()
        G = (s.DH.T @ s.DH).tocsr()
        d = G.diagonal()
        s.sd = 1 / np.sqrt(d)
        G = (sp.diags(s.sd) @ G @ sp.diags(s.sd)).tocsr()
        s.g = 1 / np.asarray(abs(G).sum(1)).ravel()                       # conductance of a part in the scaled fluxes
        s.lumps = float((1 / s.g).max())
        keep = np.nonzero(fo.par >= 0)[0]                                 # one leaf a closed region is the zero of pressure
        s.I = (Y.Inc @ sp.diags(s.sd)).tocsr()[keep]
        if kind == 'lump':
            S = (s.I @ sp.diags(s.g) @ s.I.T).tocsc()
            s.sp_ = 1 / np.sqrt(S.diagonal())
            S = sp.diags(s.sp_) @ S @ sp.diags(s.sp_)
            s.f = sl.splu(S.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
            s.fill = int(s.f.L.nnz)
        else:
            m = len(keep)
            q = sp.diags(1 / np.sqrt(np.asarray(s.I.multiply(s.I).sum(1)).ravel()))
            s.I = (q @ s.I).tocsr()
            s.f = sl.splu(sp.bmat([[G, s.I.T], [s.I, sp.csr_matrix((m, m))]]).tocsc())
            s.fill = int(s.f.L.nnz)
        s.np, s.keep = np_, keep
        s.Ft, s.Inct = F.T.tocsr(), Y.Inc.T.tocsr()

    def flux(s, b):
        """scaled fluxes, leaf sums zero, from the pull on each"""
        if s.kind != 'lump':
            return s.f.solve(np.concatenate([b, np.zeros((s.I.shape[0], b.shape[1]))]))[:s.np]
        y = s.g[:, None] * b
        for _ in range(2):                                                # the second pass takes out rounding of the leaf sums
            p = s.sp_[:, None] * s.f.solve(s.sp_[:, None] * (s.I @ y))
            y = y - s.g[:, None] * (s.I.T @ p)
        return y

    def __call__(s, r):
        Y = s.Y
        b = s.sd[:, None] * (s.Ct @ (r - Y.Bmt @ (Y.Qt @ r)))
        x = s.C @ (s.sd[:, None] * s.flux(b))
        return x - Y.Q @ (Y.Bm @ x)

    def bytes(s):
        """what the loop reads beyond the by-face map: carriers, two diagonals, the factor (one triangle)"""
        return int(s.C.nnz * 12 + 8 * 2 * s.np + 4 * 2 * s.np + s.fill * 12)
