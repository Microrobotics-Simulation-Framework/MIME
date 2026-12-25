"""bound3.py: the bound of bound.py with the rim forces found WITHOUT squaring and without any inverse besides the leaf's own.
Differences from bound.py (validity is untouched: the loads still sum to the residual and eta is |Q loads|):
  1. the minimum of |Q (a + cor(mu))|^2 is written with the leaf responses y as unknowns:
         [ s^2   -Ah ] [ y  ]   [ Qh a ]      Qh = s Q (orthonormal rows in the leaf's own scaling), Ah = Qh cor F
         [ -Ah'   0  ] [ mu ] = [  0   ]      s: the leaf's energy singular values, on a diagonal as s^2, never divided by here.
     One pivoted sparse factor of this symmetric indefinite matrix; a leaf direction with s -> 0 is a constraint in the limit.
  2. the rim forces of a leaf are F = (diagonal of K_c) x (its NS softest motions) as they are: no change of basis inside the leaf (bound.py inverts a small Gram matrix there).
  3. NS is a count that can be set: Bound3.make(ns).  bound.py: 3."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from bound import Bound, System, SPD
class Bound3(Bound):
    @classmethod
    def make(cls, ns):
        class BN(cls): pass
        BN.NS = ns; return BN
    def __init__(b, S):
        b.S = S; dg = np.concatenate([(r * r).sum(0) for r in S.R]); dK = np.bincount(S.idx, dg, S.n); b.w = (dg / dK[S.idx])[:, None]; nb = S.off[-1]
        b.gather = sp.csr_matrix((np.ones(nb), (np.arange(nb), S.idx)), (nb, S.n)); b.scatter = b.gather.T.tocsr(); O = (b.gather @ b.scatter).tocsr(); O.setdiag(0); O.eliminate_zeros(); b.others = O; b.w1 = O @ b.w
        b.G = SPD(S.Bk @ S.Bk.T); b.rootc = {int(q) // 3 for q in S.dropped}; one = np.bincount(S.region)[S.region] == 1; Q, F, Vh, s, b.sig, b.rowsv, b.Z, b.dims = [], [], [], [], [], [], [], []
        for c, r in enumerate(S.R):
            i = slice(S.off[c], S.off[c + 1]); z = 1 / np.sqrt(dg[i])[:, None]; Bl = b.leafrows(c) * z.T; Bl = Bl / np.sqrt((Bl * Bl).sum(1))[:, None]; _, sv, Vt = np.linalg.svd(Bl); Zh = Vt[len(Bl):].T; k = Zh.shape[1]; b.rowsv.append(sv[-1] / sv[0])
            _, sg, V = np.linalg.svd(r @ (z * Zh), full_matrices=False); assert len(sg) == k, 'leaf energy with zero motions'; b.sig.append((sg[-1] / sg[0], sg[-3] / sg[0], sg[-4] / sg[0]))
            with np.errstate(all='ignore'): q = (V / sg[:, None]) @ (z * Zh).T
            m = Zh @ V[k - b.NS:].T; Q.append(q); F.append(m / z); Vh.append(V @ (z * Zh).T); s.append(sg); b.Z.append(z * Zh); b.dims.append(k)
        b.sig = np.array(b.sig); b.Q = sp.block_diag(Q, 'csr'); b.F = sp.block_diag(F, 'csr'); b.kQ = sum(q.size for q in Q); b.kF = sum(q.size for q in F); b.s = np.concatenate(s); b.Qh = sp.block_diag(Vh, 'csr')
        b.mk = np.flatnonzero(np.repeat(~one, b.NS)); Ah = (b.Qh @ sp.csr_matrix(sp.diags(b.w1[:, 0]) @ b.F - sp.diags(b.w[:, 0]) @ (O @ b.F)))[:, b.mk].tocsc(); b.cn = np.sqrt(np.asarray(Ah.multiply(Ah).sum(0)).ravel()); Ah = (Ah @ sp.diags(1 / b.cn)).tocsr()
        b.nq, b.nm = Ah.shape; b.Ah = Ah; b.KKT = sp.bmat([[sp.diags(b.s ** 2), -Ah], [-Ah.T, None]]).tocsc(); b.lu = spl.splu(b.KKT); b.kkt_nnz = b.lu.L.nnz + b.lu.U.nnz; b.col_least = float(b.cn.min() / b.cn.max())
    def rim(b, a):
        rhs = np.vstack([b.Qh @ a, np.zeros((b.nm, a.shape[1]))]); z = b.lu.solve(rhs)
        for _ in range(2): z = z + b.lu.solve(rhs - b.KKT @ z)
        mu = np.zeros((b.F.shape[1], a.shape[1])); mu[b.mk] = z[b.nq:] / b.cn[:, None]; b.last = (z[:b.nq], mu); return a + b.cor(mu)
    def loads(b, g):
        S = b.S; p = -b.G(np.asarray(S.Bk @ np.asarray(g, float))); r = np.asarray(-g - S.BTX @ p, float); return r, b.rim(b.w * r[S.idx]), p
    def ghat(b, r):
        S = b.S; p = b.G(S.Bk @ r); r = r - S.Bk.T @ p; z = b.scatter @ (b.w * (b.Q.T @ (b.Q @ b.rim(b.w * r[S.idx])))); return z - S.Bk.T @ b.G(S.Bk @ z)
    def bytes(b):
        S = b.S; nb = S.off[-1]; f = 12 * b.kkt_nnz / 2 + 20 * (b.nq + b.nm); m = dict(row_gram_factor=b.G.bytes(), rim_factor_one_triangle=f, leaf_inverses=8 * b.kQ, soft_motions=8 * b.kF, shares=16 * nb, sharing_pattern=4 * (b.others.nnz + nb + 1)); t = sum(m.values()); return dict(m, total=t, K=S.Kbytes(), over_K=t / S.Kbytes(), n=S.n, leaves=S.N)
