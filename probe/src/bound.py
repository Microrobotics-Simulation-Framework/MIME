"""bound.py: a certified upper bound on the error of ANY iterate of  min x'Kx/2 + f'x  over  B x = c  (one dependent flux row a closed region dropped).
E(x)^2 = eta(x)^2 + |v|_K^2 >= |x - x*|_K^2:  eta from one small solve a leaf (free rims, inside the leaf's own rows), v a lift of the row defect.
Hypotheses (exact arithmetic): K = sum of leaf squares R_c'R_c; a leaf's rows touch only its unknowns; K_c positive on the kernel of the leaf's rows; the leaf loads sum to the residual.
The two sparse solves carry tightness only, never validity. Nothing here writes to its argument.
   S = System(n, dof, R, B, area, links, open_)   the stored system (S.load(f, c) sets a load; B is scaled to unit rows inside, c is given in the caller's scaling)
   b = Bound(S);  rec = b(x)   or   b(x, tol=1e-8, leaf='ld', drop_leaf=k)"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
LD = np.longdouble
class XM:
    """a sparse matrix whose products are accumulated in long double"""
    def __init__(s, A): A = sp.csr_matrix(A); A.sort_indices(); s.d = A.data.astype(LD)[:, None]; s.i = A.indices; s.ne = np.flatnonzero(np.diff(A.indptr)); s.st = A.indptr[s.ne]; s.m = A.shape[0]
    def __matmul__(s, x):
        x = np.asarray(x, LD); y = np.zeros((s.m, x.shape[1]), LD)
        if len(s.d): y[s.ne] = np.add.reduceat(s.d * x[s.i], s.st, axis=0)
        return y
class SPD:
    """one sparse factor L D L' of a positive matrix scaled to unit diagonal, no pivoting for size; only L would have to be stored"""
    def __init__(s, A):
        A = sp.csc_matrix(A); s.q = 1 / np.sqrt(A.diagonal()); D = sp.diags(s.q); s.f = spl.splu((D @ A @ D).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); s.n = A.shape[0]; s.nnzA = A.nnz; s.nnzL = s.f.L.nnz; s.nnzU = s.f.U.nnz; s.dmin = float(s.f.U.diagonal().min())
    def __call__(s, b): return s.q[:, None] * s.f.solve(s.q[:, None] * b)
    def bytes(s): return 12 * s.nnzL + 4 * (s.n + 1) + 16 * s.n                            # values 8, indices 4, pointers 4, permutation and scaling
class System:
    def __init__(S, n, dof, R, B, area, links, open_=()):
        """dof[c]: unknowns of leaf c; R[c]: its energy factor; B: 3 rows a leaf (row 0 = flux); links: pairs of leaves that share a wet face; open_: leaves on an open end"""
        S.n, S.N = n, len(dof); S.dof = [np.asarray(d) for d in dof]; S.R = [r[np.abs(r).max(1) > 0] for r in R]; S.area = np.asarray(area, float); B = sp.csr_matrix(B); nr = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel())
        # regions of leaves joined by wet faces; in each closed one the flux row of the leaf with the largest piece is left out (a count, no size test)
        G = sp.coo_matrix((np.ones(len(links)), np.array(links, int).reshape(-1, 2).T), (S.N, S.N)); S.nreg, lab = sp.csgraph.connected_components(G, directed=False); opn = set(lab[list(open_)].tolist()) if len(open_) else set(); S.region = lab
        S.dropped = np.array([3 * int(k[np.argmax(S.area[k])]) for r in range(S.nreg) if r not in opn for k in [np.flatnonzero(lab == r)]], int); S.keep = np.setdiff1d(np.arange(3 * S.N), S.dropped); assert (nr[S.keep] > 0).all(), 'a kept row is empty'
        S.nrm = np.where(nr > 0, nr, 1.); S.B = (sp.diags(1 / S.nrm) @ B).tocsr(); S.B.sort_indices(); S.Bk = S.B[S.keep]
        S.off = np.cumsum([0] + [len(d) for d in S.dof]); S.idx = np.concatenate(S.dof); o = 0; r_, c_ = [], []
        for d, r in zip(S.dof, S.R): r_.append(np.repeat(np.arange(len(r)) + o, len(d))); c_.append(np.tile(d, len(r))); o += len(r)
        S.Rb = sp.csr_matrix((np.concatenate([r.ravel() for r in S.R]), (np.concatenate(r_), np.concatenate(c_))), (o, n)); S.K = (S.Rb.T @ S.Rb).tocsr(); S.RX, S.RTX, S.BX, S.BTX = XM(S.Rb), XM(S.Rb.T), XM(S.B), XM(S.Bk.T)
        S.rows_local = all(set(S.B.indices[S.B.indptr[3 * c]:S.B.indptr[3 * c + 3]].tolist()) <= set(d.tolist()) for c, d in enumerate(S.dof)); assert S.rows_local, 'a row leaves its leaf'
    def load(S, f, c=None): S.f = np.array(f, float).reshape(S.n, -1); S.c = np.zeros((3 * S.N, S.f.shape[1])) if c is None else np.array(c, float).reshape(3 * S.N, -1) / S.nrm[:, None]; return S
    def Kbytes(S): return 12 * S.K.nnz + 4 * (S.n + 1)
class Bound:
    NS = 3                                                                                    # soft motions a leaf: 2 translations and a spin in 2-D; a count
    def __init__(b, S):
        b.S = S; dg = np.concatenate([(r * r).sum(0) for r in S.R]); dK = np.bincount(S.idx, dg, S.n); b.w = (dg / dK[S.idx])[:, None]; nb = S.off[-1]                                     # w: a leaf's part of the diagonal of K
        b.gather = sp.csr_matrix((np.ones(nb), (np.arange(nb), S.idx)), (nb, S.n)); b.scatter = b.gather.T.tocsr(); O = (b.gather @ b.scatter).tocsr(); O.setdiag(0); O.eliminate_zeros(); b.others = O; b.w1 = O @ b.w           # w1 = 1 - w, added up from the other leaves
        b.G = SPD(S.Bk @ S.Bk.T); b.rootc = {int(q) // 3 for q in S.dropped}; one = np.bincount(S.region)[S.region] == 1; Q, F, own, b.sig, b.rowsv, b.Z, b.dims = [], [], [], [], [], [], []
        for c, r in enumerate(S.R):
            i = slice(S.off[c], S.off[c + 1]); z = 1 / np.sqrt(dg[i])[:, None]; Bl = b.leafrows(c) * z.T; Bl = Bl / np.sqrt((Bl * Bl).sum(1))[:, None]; _, sv, Vt = np.linalg.svd(Bl); Zh = Vt[len(Bl):].T; k = Zh.shape[1]; b.rowsv.append(sv[-1] / sv[0])
            # Z = z Zh: kernel of the leaf's own rows, dimension by count, Zh orthonormal in the unknowns scaled to unit energy IN THE LEAF (in the global scaling a small piece holds numbers from 1 down to 1e-12)
            _, sg, V = np.linalg.svd(r @ (z * Zh), full_matrices=False); assert len(sg) == k, 'leaf energy with zero motions'; b.sig.append((sg[-1] / sg[0], sg[-3] / sg[0], sg[-4] / sg[0] if k > 3 else np.nan))
            q = (V / sg[:, None]) @ (z * Zh).T; m = Zh @ V[k - b.NS:].T; f = m / z                          # eta_c = |q load|; m: the 3 softest motions, f: the same numbers as forces (z z f = motion), so that m and f pair to 1
            P = np.eye(b.NS) if one[c] else np.linalg.inv((z * m).T @ (b.w1[i] * f)); f = f @ P             # another basis of the same span: motions paired with the load change on the leaf itself = 1
            u = q @ (b.w1[i] * f)
            if not one[c]: u[k - b.NS:] = np.diag(1 / sg[k - b.NS:])                                        # what that product is; as computed, a tip's 1e-16 / 1e-16 would be noise
            Q.append(q); F.append(f); own.append(u); b.Z.append(z * Zh); b.dims.append(k)
        b.sig = np.array(b.sig); b.Q = sp.block_diag(Q, 'csr'); b.F = sp.block_diag(F, 'csr'); b.kQ = sum(q.size for q in Q); b.kF = sum(q.size for q in F)
        # the moment solve: rim forces y = F mu change the loads by w1 y - w (sum of the others' y); least eta over mu. A region of one leaf has no rim: left out by count
        A = (sp.block_diag(own, 'csr') - b.Q @ (sp.diags(b.w[:, 0]) @ (O @ b.F))).tocsc(); b.mk = np.flatnonzero(np.repeat(~one, b.NS)); A = A[:, b.mk]; b.M = SPD(A.T @ A)
    def leafrows(b, c): return b.S.B[[3 * c + t for t in range(3) if not (t == 0 and c in b.rootc)]][:, b.S.dof[c]].toarray()                                                    # the root leaf of a region owns two rows: its flux row is the dropped one
    # y - w (sum of y over the leaves of each unknown) = (the others' share) y - w (sum of the OTHERS' y): the same number without subtracting a leaf from itself (a stiff leaf has w = 1 - 1e-6)
    def cor(b, mu): y = b.F @ mu; return b.w1 * y - b.w * (b.others @ y)
    def corT(b, z): return b.F.T @ (b.w1 * z - b.others @ (b.w * z))
    def residual(b, x):
        S = b.S; x = np.asarray(x); x = x.reshape(S.n, -1); return S.BX @ x - S.c, S.RTX @ (S.RX @ x) + S.f                                                                                        # (1) long double
    def loads(b, g):
        """(3), (4): r and the leaf loads (one long list, leaf after leaf)"""
        S = b.S; p = -b.G(np.asarray(S.Bk @ np.asarray(g, float))); r = np.asarray(-g - S.BTX @ p, float); a = b.w * r[S.idx]; mu = np.zeros((b.F.shape[1], r.shape[1]))
        for _ in range(3): mu[b.mk] -= b.M(b.corT(b.Q.T @ (b.Q @ (a + b.cor(mu))))[b.mk])                                                                                                          # the solve and two corrections with the same factor
        return r, a + b.cor(mu), p
    def eta2(b, t, leaf='double'):
        if leaf == 'double': q = b.Q @ t; return (q * q).sum(0)
        if not hasattr(b, 'Tl'): b.Tl = [ldleaf(b.leafrows(c), r, Z, 1 / np.sqrt((r * r).sum(0))) for c, (r, Z) in enumerate(zip(b.S.R, b.Z))]
        e = np.zeros(t.shape[1], LD)
        for c, (Z, T) in enumerate(b.Tl):
            y = Z.T @ t[b.S.off[c]:b.S.off[c + 1]].astype(LD)
            for i in range(len(T)): y[i] = (y[i] - T[:i, i] @ y[:i]) / T[i, i]
            e += (y * y).sum(0)
        return np.asarray(e, float)
    def lift(b, d):
        """(7)"""
        S = b.S; dk = np.asarray(d[S.keep], float); v = S.Bk.T @ b.G(dk); return v, np.abs(np.asarray(XM(S.Bk) @ v - d[S.keep], float)).max(0)
    def __call__(b, x, tol=1e-8, leaf='double', drop_leaf=None):
        """x: (n,) or (n, loads). -> record of arrays, one entry a load"""
        S = b.S; x = np.array(x, dtype=np.asarray(x).dtype, copy=True).reshape(S.n, -1); d, g = b.residual(x); ax = np.asarray(np.abs(x), float); q = lambda v: np.sqrt((np.asarray(S.RX @ v, LD) ** 2).sum(0)).astype(float)
        dm = np.abs(d); row = np.asarray(dm.max(0), float); size = np.maximum(ax.max(0), 1e-300); own = abs(S.B) @ ax + np.abs(S.c)                                                                  # (2) rows have unit length
        r, t, p = b.loads(g)
        if drop_leaf is not None: t[S.off[drop_leaf]:S.off[drop_leaf + 1]] = 0.
        l2 = lambda a: np.sqrt((a * a).sum(0)); df = l2(b.scatter @ t - r); rn = l2(r); void = ~(df <= 1e-12 * rn)                                                                                # (5)
        eta = np.sqrt(b.eta2(t, leaf)); v, rem = b.lift(d); vK = q(v); E = np.sqrt(eta ** 2 + vK ** 2); void |= ~np.isfinite(E); xK = q(x); floor = vK > E / 10                                          # (6) (7) (8)
        with np.errstate(all='ignore'): stop = ~void & (E <= tol * (xK - E))                                                                                                                       # (9)
        return dict(row=row, row_rel=row / size, row_own=np.asarray((dm / np.maximum(own, 1e-300)).max(0), float), row_dropped=np.asarray(dm[S.dropped].max(0), float) / size if len(S.dropped) else 0 * row, sum=df / np.maximum(rn, 1e-300),
                    eta=eta, lift=vK, lift_rem=rem, lift_rem_rel=rem / np.maximum(np.asarray(dm[S.keep].max(0), float), 1e-300), E=np.where(void, np.inf, E), E_raw=E, xK=xK, void=void, floor=floor, stop=stop, certified=stop & ~floor)
    def ghat(b, r):
        """the bound as a form: eta^2 = r' ghat(r); the values lie in the rows' kernel (used for the worst direction, not by the bound)"""
        S = b.S; p = b.G(S.Bk @ r); r = r - S.Bk.T @ p; a = b.w * r[S.idx]; mu = np.zeros((b.F.shape[1], r.shape[1]))
        for _ in range(3): mu[b.mk] -= b.M(b.corT(b.Q.T @ (b.Q @ (a + b.cor(mu))))[b.mk])
        z = b.scatter @ (b.w * (b.Q.T @ (b.Q @ (a + b.cor(mu))))); return z - S.Bk.T @ b.G(S.Bk @ z)
    def worst(b, steps=60, seed=0):
        """Lanczos in the energy product on the rows' kernel: (largest E over truth found over all directions, the direction, the least one found)"""
        S = b.S; w = np.random.default_rng(seed).standard_normal((S.n, 1)); w = b.ghat(w); V, KV, al, be = [], [], [], []; w = w / np.sqrt((w * (S.K @ w)).sum())
        for k in range(steps):
            Kw = S.K @ w; V.append(w); KV.append(Kw); z = b.ghat(Kw); al.append(float((z * Kw).sum())); A = np.hstack(V); KA = np.hstack(KV)
            for _ in range(2): z = z - A @ (KA.T @ z); z = z - S.Bk.T @ b.G(S.Bk @ z)
            q = float(np.sqrt((z * (S.K @ z)).sum()))
            if q < 1e-10 * al[0]: break
            be.append(q); w = z / q
        m = len(al); b.lz = (np.hstack(V), al, be); t, U = np.linalg.eigh(np.diag(al) + np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1)); return float(np.sqrt(t[-1])), (np.hstack(V) @ U[:, -1:]), float(np.sqrt(max(t[0], 0)))
    def least(b):
        """after worst(): the direction where E over truth is least"""
        V, al, be = b.lz; m = len(al); return V @ np.linalg.eigh(np.diag(al) + np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1))[1][:, :1]
    def bytes(b):
        """what an evaluation keeps between calls, counted as dense leaf blocks and one triangle a factor; work = its working vectors for one load"""
        S = b.S; nb = S.off[-1]; m = dict(row_gram_factor=b.G.bytes(), moment_factor=b.M.bytes(), leaf_inverses=8 * b.kQ, soft_motions=8 * b.kF, shares=16 * nb, sharing_pattern=4 * (b.others.nnz + nb + 1)); t = sum(m.values()); R = 8 * sum(r.size for r in S.R)
        return dict(m, total=t, K=S.Kbytes(), over_K=t / S.Kbytes(), over_K_as_held_here=(t + 12 * (b.G.nnzU + b.M.nnzU)) / S.Kbytes(), leaf_squares=R, over_K_with_leaf_squares=(t + R) / S.Kbytes(), work=8 * 4 * nb + 16 * 3 * S.n + 8 * 6 * S.N * 3, fill_rows=b.G.nnzL / ((b.G.nnzA + b.G.n) / 2), fill_moments=b.M.nnzL / ((b.M.nnzA + b.M.n) / 2), n=S.n, leaves=S.N)
def ldleaf(Bl, R, Z, z):
    """the leaf problem in long double: a basis of the kernel cleaned in long double, then a Householder triangle T with T'T = Z'R'RZ (no squaring)"""
    z = z.astype(LD); B = Bl.astype(LD) * z; Z = Z.astype(LD) / z[:, None]; k = len(B); B = B / np.sqrt((B * B).sum(1))[:, None]
    for _ in range(2):                                                                         # orthonormal rows, by projections done twice
        for i in range(k):
            for _ in range(2): B[i] = B[i] - (B[:i] @ B[i]) @ B[:i]
            B[i] = B[i] / np.sqrt(B[i] @ B[i])
    for _ in range(3): Z = Z - B.T @ (B @ Z)
    Z = Z * z[:, None]; A = R.astype(LD) @ Z; n = A.shape[1]
    for j in range(n):
        u = A[j:, j].copy(); s = np.sqrt(u @ u); u[0] += s if u[0] >= 0 else -s; uu = u @ u
        if uu > 0: A[j:, j:] = A[j:, j:] - np.outer(u, (2 / uu) * (u @ A[j:, j:]))
    return Z, np.triu(A[:n])
