"""The 2-D rig at any number of levels, as plain data: leaves (unknowns, energy square), rows, positions.
The lines that build the leaves, K and B are those of rigsys.RigSys.__init__ (its one-level kernel description is left out)."""
import numpy as np, scipy.sparse as sp, rigsys
class LevSys:
    def __init__(q, p):
        q.p = p; nc = p.nleaf; dK = p.K.diagonal().copy(); al = q.al = np.flatnonzero(dK > 0); loc = np.full(p.ns, -1); loc[al] = np.arange(len(al)); q.n = len(al); q.sc = 1 / np.sqrt(dK[al]); q.lf = []; Lv = [[] for _ in range(q.n)]; r_, c_, v_ = [], [], []
        for c, (dof, m, D, V, Cl, G) in enumerate(p.cells):
            d = loc[dof]; assert (d >= 0).all(); M = D.T @ D; Ke = M[:2 * m, :2 * m] * q.sc[d][:, None] * q.sc[d]; b = p.bx[c]
            q.lf.append(dict(R=D[:, :2 * m] * q.sc[d], ij=(int(p.li[c]), int(p.lj[c])), lv=int(p.lv[c]), dof=d, cen=((b[0] + b[1]) / 2 / p.h0 - p.i0[0], (b[2] + b[3]) / 2 / p.h0 - p.i0[1]))); r_.append(np.repeat(d, 2 * m)); c_.append(np.tile(d, 2 * m)); v_.append(Ke.ravel())
            for u in d: Lv[u].append(c)
        cat = np.concatenate; q.K = sp.csr_matrix((cat(v_), (cat(r_), cat(c_))), (q.n, q.n)); q.leaves_of = [tuple(z) for z in Lv]; B = p.C[:, al].tocsr(); q.B = (B @ sp.diags(q.sc)).tocsr()
        Kp = (sp.diags(q.sc) @ p.K[al][:, al] @ sp.diags(q.sc)); q.kerr = float(abs(Kp - q.K).max())     # the rig's own K against the sum of leaf squares
def make(cid, pose, L, reg='throat'):
    p = rigsys.make(cid, pose, int(L), 1e-4, 10, reg if L else 'none'); return LevSys(p)
