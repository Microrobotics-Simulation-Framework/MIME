"""bound2.py: the same bound as bound.py with one change: how the rim forces are found.
bound.py minimises |Q (a + cor(mu))|^2 over mu through the squared matrix A'A, A = Q cor F, where Q divides by each leaf's energy singular values s.
Here the same minimum is written with the leaf responses y as unknowns, so that s enters only as s^2 on a diagonal and is never divided by:
     [ s^2   -Ah ] [ y  ]   [ ah ]        Ah = s A (moments of the rim forces on each leaf's energy directions), ah = s Q a
     [ -Ah'   0  ] [ mu ] = [ 0  ]        s y = Q (a + cor(mu)) is then the stress; a leaf direction with s = 0 is the exact limit (a constraint), not a division by zero.
One sparse symmetric indefinite factor, pivoted. Validity is untouched: the loads still sum to the residual and eta is still |Q loads|.
NS (rim forces a leaf, a count) can be set: Bound2.make(ns)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from bound import Bound, System
class Bound2(Bound):
    @classmethod
    def make(cls, ns):
        class BN(cls): pass
        BN.NS = ns; return BN
    def __init__(b, S):
        Bound.__init__(b, S); sg, Vh = [], []
        for c, r in enumerate(S.R):
            U, s, V = np.linalg.svd(r @ b.Z[c], full_matrices=False); sg.append(s); Vh.append(V @ b.Z[c].T)
        b.s = np.concatenate(sg); b.Qh = sp.block_diag(Vh, 'csr')                                                    # Qh = s Q up to the sign of a row
        Ah = (b.Qh @ sp.csr_matrix(sp.diags(b.w1[:, 0]) @ b.F - sp.diags(b.w[:, 0]) @ (b.others @ b.F)))[:, b.mk].tocsr()
        nq, nm = Ah.shape; b.nq, b.nm = nq, nm; b.Ah = Ah; b.KKT = sp.bmat([[sp.diags(b.s ** 2), -Ah], [-Ah.T, None]]).tocsc(); b.lu = spl.splu(b.KKT); b.kkt_nnz = b.lu.L.nnz + b.lu.U.nnz
    def loads(b, g):
        S = b.S; p = -b.G(np.asarray(S.Bk @ np.asarray(g, float))); r = np.asarray(-g - S.BTX @ p, float); a = b.w * r[S.idx]; rhs = np.vstack([b.Qh @ a, np.zeros((b.nm, r.shape[1]))]); z = b.lu.solve(rhs)
        for _ in range(2): z = z + b.lu.solve(rhs - b.KKT @ z)
        mu = np.zeros((b.F.shape[1], r.shape[1])); mu[b.mk] = z[b.nq:]; b.last = (z[:b.nq], mu); return r, a + b.cor(mu), p
    def ghat(b, r):
        S = b.S; p = b.G(S.Bk @ r); r = r - S.Bk.T @ p; a = b.w * r[S.idx]; rhs = np.vstack([b.Qh @ a, np.zeros((b.nm, r.shape[1]))]); z = b.lu.solve(rhs)
        for _ in range(2): z = z + b.lu.solve(rhs - b.KKT @ z)
        mu = np.zeros((b.F.shape[1], r.shape[1])); mu[b.mk] = z[b.nq:]; z = b.scatter @ (b.w * (b.Q.T @ (b.Q @ (a + b.cor(mu))))); return z - S.Bk.T @ b.G(S.Bk @ z)
