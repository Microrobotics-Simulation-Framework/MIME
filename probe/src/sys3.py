"""A 3-D code's leaves as plain data: unknowns, energy square and rows of each leaf, unit diagonal."""
import numpy as np, scipy.sparse as sp
class Sys3:
    def __init__(q, dc):
        n = q.n = dc.n; sc = 1 / np.sqrt(dc.diag); q.lf = []; Lv = [[] for _ in range(n)]; r_, c_, v_, rb, cb, vb = [], [], [], [], [], []; org = dc.rig.org; h0 = dc.rig.h
        for i, (c, D, Bm, lf) in enumerate(zip(dc.cols, dc.D, dc.B, dc.leaves)):
            c = np.asarray(c); R = D * sc[c]; Ke = R.T @ R; q.lf.append(dict(R=R, dof=c, lv=int(lf.k), cen=tuple((np.asarray(lf.x0) + lf.h / 2 - org) / h0))); r_.append(np.repeat(c, len(c))); c_.append(np.tile(c, len(c))); v_.append(Ke.ravel())
            Bs = Bm * sc[c]; nr = Bs.shape[0]; rb.append(np.repeat(nr * i + np.arange(nr), len(c))); cb.append(np.tile(c, nr)); vb.append(Bs.ravel())
            for u in c: Lv[u].append(i)
        cat = np.concatenate; q.K = sp.csr_matrix((cat(v_), (cat(r_), cat(c_))), (n, n)); q.B = sp.csr_matrix((cat(vb), (cat(rb), cat(cb))), (nr * len(q.lf), n)); q.B.eliminate_zeros(); q.leaves_of = [tuple(z) for z in Lv]
