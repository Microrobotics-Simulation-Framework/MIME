"""bound4.py: bound3.py with two more changes (validity untouched: the loads sum to the residual, eta = |Q loads|):
  1. the rim forces of a leaf live on its SHARED unknowns only (a force on an unknown no other leaf holds changes nothing), and are the NS directions there for which the leaf is most compliant:
     the leading right singular vectors of Q restricted to the shared unknowns (no squaring); orthonormal, so independent by construction; a leaf with fewer than NS shared unknowns uses them all (a count of the structure).
  2. after the rim solve the sum defect (loads summed over the leaves, less the residual) is handed back to the leaves by their shares, twice: the sum check is then met to rounding of the defect itself."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from bound import Bound, System, SPD
from bound3 import Bound3
class Bound4(Bound3):
    def __init__(b, S):
        b.S = S; dg = np.concatenate([(r * r).sum(0) for r in S.R]); dK = np.bincount(S.idx, dg, S.n); b.w = (dg / dK[S.idx])[:, None]; nb = S.off[-1]
        b.gather = sp.csr_matrix((np.ones(nb), (np.arange(nb), S.idx)), (nb, S.n)); b.scatter = b.gather.T.tocsr(); O = (b.gather @ b.scatter).tocsr(); O.setdiag(0); O.eliminate_zeros(); b.others = O; b.w1 = O @ b.w; held = np.asarray(O @ np.ones(nb)) > 0
        b.G = SPD(S.Bk @ S.Bk.T); b.rootc = {int(q) // 3 for q in S.dropped}; Q, Vh, s, b.sig, b.rowsv, b.Z, b.dims = [], [], [], [], [], [], []; fr, fc, fv = [], [], []; nf = 0; b.nrim = []
        for c, r in enumerate(S.R):
            i = slice(S.off[c], S.off[c + 1]); z = 1 / np.sqrt(dg[i])[:, None]; Bl = b.leafrows(c) * z.T; Bl = Bl / np.sqrt((Bl * Bl).sum(1))[:, None]; _, sv, Vt = np.linalg.svd(Bl); Zh = Vt[len(Bl):].T; k = Zh.shape[1]; b.rowsv.append(sv[-1] / sv[0])
            _, sg, V = np.linalg.svd(r @ (z * Zh), full_matrices=False); assert len(sg) == k, 'leaf energy with zero motions'; b.sig.append((sg[-1] / sg[0], sg[-3] / sg[0], sg[-4] / sg[0]))
            with np.errstate(all='ignore'): q = (V / sg[:, None]) @ (z * Zh).T
            Q.append(q); Vh.append(V @ (z * Zh).T); s.append(sg); b.Z.append(z * Zh); b.dims.append(k); sh = np.flatnonzero(held[i]); m = min(b.NS, len(sh))
            if m:
                g = np.linalg.svd((q / np.abs(q).max())[:, sh], full_matrices=False)[2][:m].T if len(sh) > m else np.eye(m)             # most compliant directions on the shared unknowns; all of them when there are no more than NS
                fr.append(np.repeat(S.off[c] + sh, m)); fc.append(np.tile(nf + np.arange(m), len(sh))); fv.append(g.ravel())
            nf += m; b.nrim.append(m)
        b.sig = np.array(b.sig); b.Q = sp.block_diag(Q, 'csr'); b.kQ = sum(q.size for q in Q); b.s = np.concatenate(s); b.Qh = sp.block_diag(Vh, 'csr'); b.F = sp.csr_matrix((np.concatenate(fv), (np.concatenate(fr), np.concatenate(fc))), (nb, nf)); b.kF = b.F.nnz; b.mk = np.arange(nf)
        Ah = (b.Qh @ sp.csr_matrix(sp.diags(b.w1[:, 0]) @ b.F - sp.diags(b.w[:, 0]) @ (O @ b.F))).tocsc(); b.cn = np.sqrt(np.asarray(Ah.multiply(Ah).sum(0)).ravel()); assert (b.cn > 0).all(), 'a rim force without effect'; Ah = (Ah @ sp.diags(1 / b.cn)).tocsr()
        b.nq, b.nm = Ah.shape; b.Ah = Ah; b.KKT = sp.bmat([[sp.diags(b.s ** 2), -Ah], [-Ah.T, None]]).tocsc(); b.lu = spl.splu(b.KKT); b.kkt_nnz = b.lu.L.nnz + b.lu.U.nnz; b.col_least = float(b.cn.min() / b.cn.max())
    def loads(b, g):
        S = b.S; p = -b.G(np.asarray(S.Bk @ np.asarray(g, float))); r = np.asarray(-g - S.BTX @ p, float); t = b.rim(b.w * r[S.idx])
        for _ in range(2): t = t - b.w * (b.scatter @ t - r)[S.idx]
        return r, t, p
    def ghat(b, r):
        S = b.S; p = b.G(S.Bk @ r); r = r - S.Bk.T @ p; t = b.rim(b.w * r[S.idx])
        for _ in range(2): t = t - b.w * (b.scatter @ t - r)[S.idx]
        z = b.scatter @ (b.w * (b.Q.T @ (b.Q @ t))); return z - S.Bk.T @ b.G(S.Bk @ z)
class Bound3h(Bound3):
    """bound3.py (rim forces = diagonal of K_c times the NS softest motions, mixed form) with the sum defect handed back by the shares, twice"""
    loads = Bound4.loads; ghat = Bound4.ghat
