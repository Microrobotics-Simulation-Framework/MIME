"""pairs.py: an attacker's variant of bound4.Bound3h for one question only: rim forces as PAIRS between two leaves.
A column is +psi on leaf c and -psi on leaf c' over the unknowns the two share (leaf pairs sharing more than 2 unknowns: a count). psi: the NP leading directions of the two leaves' own
soft-motion forces (diagonal of K_c times its 4 softest motions) restricted to the shared unknowns. Everything else is bound3/bound4 unchanged (mixed form, sum defect handed back)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from bound import SPD
import bound4
class Pair(bound4.Bound3h):
    NP = 2; NS = 4
    @classmethod
    def mk(cls, n):
        class P(cls): pass
        P.NP = n; return P
    def __init__(b, S):
        b.S = S; dg = np.concatenate([(r * r).sum(0) for r in S.R]); dK = np.bincount(S.idx, dg, S.n); b.w = (dg / dK[S.idx])[:, None]; nb = S.off[-1]
        b.gather = sp.csr_matrix((np.ones(nb), (np.arange(nb), S.idx)), (nb, S.n)); b.scatter = b.gather.T.tocsr(); O = (b.gather @ b.scatter).tocsr(); O.setdiag(0); O.eliminate_zeros(); b.others = O; b.w1 = O @ b.w
        b.G = SPD(S.Bk @ S.Bk.T); b.rootc = {int(q) // 3 for q in S.dropped}; Q, M, Vh, s, b.sig, b.rowsv, b.Z, b.dims = [], [], [], [], [], [], [], []
        for c, r in enumerate(S.R):
            i = slice(S.off[c], S.off[c + 1]); z = 1 / np.sqrt(dg[i])[:, None]; Bl = b.leafrows(c) * z.T; Bl = Bl / np.sqrt((Bl * Bl).sum(1))[:, None]; _, sv, Vt = np.linalg.svd(Bl); Zh = Vt[len(Bl):].T; k = Zh.shape[1]; b.rowsv.append(sv[-1] / sv[0])
            _, sg, V = np.linalg.svd(r @ (z * Zh), full_matrices=False); b.sig.append((sg[-1] / sg[0], sg[-3] / sg[0], sg[-4] / sg[0]))
            with np.errstate(all='ignore'): q = (V / sg[:, None]) @ (z * Zh).T
            Q.append(q); M.append((Zh @ V[k - b.NS:].T) / z); Vh.append(V @ (z * Zh).T); s.append(sg); b.Z.append(z * Zh); b.dims.append(k)
        b.sig = np.array(b.sig); b.Q = sp.block_diag(Q, 'csr'); b.kQ = sum(q.size for q in Q); b.s = np.concatenate(s); b.Qh = sp.block_diag(Vh, 'csr')
        I = sp.csr_matrix((np.ones(nb), (np.repeat(np.arange(S.N), np.diff(S.off)), S.idx)), (S.N, S.n)); A = sp.triu(I @ I.T, 1).tocoo(); fr, fc, fv = [], [], []; nf = 0
        for c, d, m in zip(A.row, A.col, A.data):
            if m <= 2: continue
            _, ic, id_ = np.intersect1d(S.dof[c], S.dof[d], return_indices=True); X = np.hstack([M[c][ic], M[d][id_]]); U, sv, _ = np.linalg.svd(X / np.abs(X).max(), full_matrices=False); k = min(b.NP, len(ic))
            for j in range(k): fr += [S.off[c] + ic, S.off[d] + id_]; fc += [np.full(len(ic), nf), np.full(len(ic), nf)]; fv += [U[:, j], -U[:, j]]; nf += 1
        b.F = sp.csr_matrix((np.concatenate(fv), (np.concatenate(fr), np.concatenate(fc))), (nb, nf)); b.kF = b.F.nnz; b.mk = np.arange(nf); b.per_leaf = nf / S.N
        Ah = (b.Qh @ sp.csr_matrix(sp.diags(b.w1[:, 0]) @ b.F - sp.diags(b.w[:, 0]) @ (O @ b.F))).tocsc(); b.cn = np.sqrt(np.asarray(Ah.multiply(Ah).sum(0)).ravel()); assert (b.cn > 0).all(), 'a pair force without effect'; Ah = (Ah @ sp.diags(1 / b.cn)).tocsr()
        b.nq, b.nm = Ah.shape; b.Ah = Ah; b.KKT = sp.bmat([[sp.diags(b.s ** 2), -Ah], [-Ah.T, None]]).tocsc(); b.lu = spl.splu(b.KKT); b.kkt_nnz = b.lu.L.nnz + b.lu.U.nnz; b.col_least = float(b.cn.min() / b.cn.max())
