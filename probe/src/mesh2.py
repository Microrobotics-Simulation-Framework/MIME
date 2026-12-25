"""2-D lattice meshes for the merge levels: quadratic control functions keyed (level, I, J), and the exact transfer between two of them."""
import numpy as np
import scipy.sparse as sp
from bz import SUB


class Mesh:
    def __init__(s, dc, cells, keys=None):
        s.dc, s.cells, s.K = dc, cells, max(k for k, _ in cells)
        s.ex = {}
        s.idx = {} if keys is None else {k: i for i, k in enumerate(keys)}
        for k, I in cells:
            for a in range(3):
                for b in range(3):
                    for q in s.expr(k, 2 * I[0] + a, 2 * I[1] + b):
                        if keys is None:
                            s.idx.setdefault(q, len(s.idx))
                        else:
                            assert q in s.idx
        s.n = len(s.idx)

    def free(s, k, I, J):
        R = s.dc.reg[k]
        return all(0 <= i < R.shape[0] and 0 <= j < R.shape[1] and R[i, j] for i in ((I - 1) // 2, I // 2) for j in ((J - 1) // 2, J // 2))

    def expr(s, k, I, J):
        """control point (I, J) of level k in the functions of this mesh"""
        if k <= 0 or s.free(k, I, J):
            return {(k, I, J): 1.0}
        e = s.ex.get((k, I, J))
        if e is None:
            e = s.ex[k, I, J] = s.up(k, I, J)
        return e

    def up(s, k, I, J):
        """the same point by the control points of the cell of level k - 1 over it"""
        e = {}
        R = s.dc.reg[k - 1].shape if k > 0 else (1 << 30, 1 << 30)
        ci, cj = min(I // 4, R[0] - 1), min(J // 4, R[1] - 1)
        a, b = SUB[I - 4 * ci], SUB[J - 4 * cj]
        for i in range(3):
            for j in range(3):
                if a[i] * b[j]:
                    for q, v in s.expr(k - 1, 2 * ci + i, 2 * cj + j).items():
                        e[q] = e.get(q, 0.0) + a[i] * b[j] * v
        return e


def transfer(dc, fine, coarse, children, stats):
    r, c, v = [], [], []
    K = fine.K
    for q, i in fine.idx.items():
        for w, x in ({q: 1.0} if q[0] < K else coarse.up(*q)).items():
            if x:
                r.append(i), c.append(coarse.idx[w]), v.append(x)
    E = sp.csr_matrix((v, (r, c)), (fine.n, coarse.n))
    own = [(o, t) for k, o, t in dc.ownT if k == K]
    if own:                                                         # functions of one leaf, written in that leaf's box
        E = E.tolil()
        for o, t in own:
            E[o] = t @ E[o].toarray()
        E = E.tocsr()
        E.eliminate_zeros()
    return E
