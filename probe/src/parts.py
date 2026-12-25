"""The wet parts of the leaves' faces in the 3-D code: flux functional of each part from its finer (or first) leaf, and the volume rows as their signed sums."""
import numpy as np
import scipy.sparse as sp
from disc import lattice_eval


class Sys3:
    """what the maps read: ends, F, W, B0, Bm, own, di, cols, D, A"""
    nr = 4

    def __init__(s, dc, sv):
        r = dc.rig
        n, nl = dc.n, len(dc.leaves)
        s.n, s.nl, s.cols, s.D, s.diag, s.di = n, nl, dc.cols, dc.D, dc.diag, 1 / dc.diag
        kid = {k: i for i, k in enumerate(dc.keys)}
        I, J, X, ends, area = [], [], [], [], []
        for il, lf in enumerate(dc.leaves):
            cf = dc.cell(lf.k, lf.I)
            gsh, _ = dc.gather(lf.k, lf.I)
            for d in range(3):
                for sd in (0, 1):
                    nb = list(lf.I)
                    nb[d] += 2 * sd - 1
                    nb = tuple(nb)
                    if r.in_region(lf.k, nb):
                        if r.refined(lf.k, nb):
                            continue                                # the finer leaves carry it
                        if sd == 0:
                            continue                                # carried from the other side
                        j = dc.leafid.get((lf.k, nb))
                    else:
                        k, q, j = lf.k, nb, None
                        while k > 0 and j is None:
                            k, q = k - 1, tuple(i >> 1 for i in q)
                            j = dc.leafid.get((k, q))
                    if j is None:
                        continue
                    y = lf.x0.copy()
                    y[d] += sd * lf.h
                    P, W = r.face_quad(y, lf.h, d)[0]
                    if not len(W) or not W.sum() > 0:
                        continue
                    f = (W * r.fields(P)[0]) @ lattice_eval(lf.x0, lf.h, P)[:, cf.sh]
                    o = {}
                    for g, v in zip(gsh, f):
                        for kk, w in g:
                            if v * w:
                                o[3 * kid[kk] + d] = o.get(3 * kid[kk] + d, 0.0) + v * w
                    sg = 1.0 if sd else -1.0
                    e = len(ends)
                    ends.append((il, j)), area.append(W.sum())
                    I += [e] * len(o)
                    J += list(o)
                    X += [sg * v for v in o.values()]
        s.ends, s.area = np.array(ends), np.array(area)
        m = s.m = len(ends)
        s.F = sp.csr_matrix((X, (I, J)), (m, n))
        s.F.sort_indices()
        s.FT = s.F.T.tocsr()
        s.FT.sort_indices()
        s.W = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[s.ends[:, 0], s.ends[:, 1]], np.r_[np.arange(m), np.arange(m)])), (nl, m))
        s.B0 = (s.W @ s.F).tocsr()
        S = sv.lv[0].G
        q = 4 * np.arange(nl)
        s.differ = float(abs(sp.diags(1 / dc.m00) @ S[q] - s.B0).max() / abs(s.B0).max())
        s.rm = np.setdiff1d(np.arange(4 * nl), q)
        s.Bm = S[s.rm].tocsr()
        s.BmT = s.Bm.T.tocsr()
        s.own = np.zeros(n, bool)
        for lf, c in zip(dc.leaves, dc.cols):
            k = 3 * len(dc.cell(lf.k, lf.I).ow)
            s.own[c[len(c) - k:]] = True
        off = np.cumsum([0] + [len(D) for D in s.D])
        rows = np.concatenate([np.repeat(np.arange(len(D)) + o, D.shape[1]) for D, o in zip(s.D, off)])
        s.A = sp.csr_matrix((np.concatenate([D.ravel() for D in s.D]), (rows, np.concatenate([np.tile(c, len(D)) for D, c in zip(s.D, s.cols)]))), (off[-1], n))
        s.A.eliminate_zeros()
        s.AT = s.A.T.tocsr()
