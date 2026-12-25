"""own3.py: a direct solve of a stored system, refined with residuals and sums in 80-bit numbers"""
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
LD = np.longdouble
def mul(A, x):
    """csr times 80-bit block"""
    out = np.zeros((A.shape[0], x.shape[1]), LD); ne = np.flatnonzero(np.diff(A.indptr))
    if len(ne): out[ne] = np.add.reduceat(A.data.astype(LD)[:, None] * x[A.indices], A.indptr[ne], axis=0)
    return out
def basis(D, leaf, nested=True):
    """functions grouped by the set of leaves they live in; each group written in directions of unit energy, by a singular value decomposition of its scaled columns. With nested: less, before that, what the groups on fewer of the same leaves can do (twice)"""
    D = D.tocsc(); n = D.shape[1]; by = {}
    for j in range(n): by.setdefault(tuple(np.unique(leaf[D.indices[D.indptr[j]:D.indptr[j + 1]]]).tolist()), []).append(j)
    at = np.searchsorted(leaf, np.arange(leaf[-1] + 2)); Dr = D.tocsr(); r, c, v = [], [], []; k = 0; done = {}
    for key in sorted(by, key=len):
        J = np.array(by[key]); I = np.concatenate([np.arange(at[q], at[q + 1]) for q in key]) if key else np.zeros(0, int); M = Dr[I][:, J].toarray() if len(I) else np.zeros((0, len(J))); sc = np.linalg.norm(M, axis=0); sc = np.where(sc > 0, sc, 1.); M = M / sc; low = [q for q in key if (q,) in done and len(key) > 1 and nested]; P = np.zeros((0, len(J))); K = np.zeros(0, int)
        if low:                                                                # the cells' own functions first
            p0 = np.cumsum([0] + [at[q + 1] - at[q] for q in key]); C = []; K = []
            for q in low:
                e = key.index(q); Qq, Kq = done[(q,)]; C.append(np.zeros((Qq.shape[1], len(J)))); K.append(Kq); w = slice(p0[e], p0[e + 1])
                for _ in (0, 1): t = Qq.T @ M[w]; M[w] -= Qq @ t; C[-1] += t
            P = np.vstack(C); K = np.concatenate(K)
        U, S, Vt = np.linalg.svd(M, full_matrices=False) if M.size else (M, np.ones(len(J)), np.eye(len(J))); S = np.where(S > 0, S, 1.); T = Vt.T / S; m = T.shape[1]; new = np.arange(k, k + m); k += m
        if len(key) == 1: done[key] = (U, new)
        r.append(np.repeat(J, m)); c.append(np.tile(new, len(J))); v.append((T / sc[:, None]).ravel())
        if len(K): R = -P @ T; r.append(np.repeat(-1 - K, m)); c.append(np.tile(new, len(K))); v.append(R.ravel())      # negative: a row in the cells' new functions
    r, c, v = map(np.concatenate, (r, c, v)); u = r >= 0; T = sp.csr_matrix((v[u], (r[u], c[u])), (n, k)); X = sp.csr_matrix((v[~u], (-1 - r[~u], c[~u])), (k, k)); return (T + T @ X).tocsr()
def cuts(ends, w, nl):
    """a spanning tree over the leaves that keeps the parts with the largest w; one row a tree part: the signed sum of the flows of all parts that cross where the tree is cut. A thin part's flow then stands beside equals, never beside flows of whole faces"""
    from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
    m = len(ends); o = np.argsort(-w, kind='stable'); rank = np.empty(m); rank[o] = np.arange(1, m + 1); a, b = ends.min(1), ends.max(1); first = {}
    for j in o: first.setdefault((a[j], b[j]), j)
    k = np.array(list(first.values())); g = minimum_spanning_tree(sp.csr_matrix((rank[k], (a[k], b[k])), (nl, nl))); g = (g + g.T).tocsr(); up, dep, seen = np.full(nl, -1), np.zeros(nl, int), np.zeros(nl, bool)
    for r in range(nl):
        if seen[r]: continue
        q, pr = breadth_first_order(g, r, directed=False); seen[q] = True
        for i in q[1:]: up[i] = pr[i]; dep[i] = dep[pr[i]] + 1
    r, c, v = [], [], []; row = np.cumsum(up >= 0) - 1
    for j, (x, y) in enumerate(ends):                                  # up from both ends to where they meet
        while x != y:
            if dep[x] >= dep[y]: r.append(row[x]); c.append(j); v.append(1.); x = up[x]
            else: r.append(row[y]); c.append(j); v.append(-1.); y = up[y]
    return sp.csr_matrix((v, (r, c)), (int((up >= 0).sum()), m))
def solve(sy, K, F, psi, gm, D0, rounds=45):
    from pypardiso import PyPardisoSolver
    K, n, m, nl = K.tocsr(), sy.n, sy.m, sy.nl; leaf = sy.leaf; ne, lab = connected_components(sp.csr_matrix((np.ones(m), (sy.ends[:, 0], sy.ends[:, 1])), (nl, nl)), directed=False)
    W = cuts(sy.ends, np.asarray(sy.F.multiply(sy.F) @ sy.di).ravel(), nl); K.eliminate_zeros(); use = np.flatnonzero(np.diff(K.indptr)); K = K[use]; T = basis(K, leaf[use]); Tt = T.T.tocsr(); nz = T.shape[1]; Bm = sy.Bm.tocsr(); live = np.flatnonzero(np.diff(Bm.indptr)); Bm, gm = Bm[live], gm[live]; b, w = Bm.shape[0], W.shape[0]; Fl = sy.F.tocsr(); Kz, Fz, Bz = (K @ T).tocsr(), (Fl @ T).tocsr(), (Bm @ T).tocsr(); d = sp.diags; c = F.shape[1]
    dg = np.asarray(Kz.multiply(Kz).sum(0)).ravel(); su = 1 / np.sqrt(np.where(dg > 0, dg, 1.)); size = lambda M: np.sqrt(np.asarray(M.multiply(M) @ su**2).ravel()).clip(1e-300); sb = 1 / size(Bz)
    Vz = (W @ Fz).tocsr(); ww = 1 / size(Vz); s = np.concatenate([su, ww, sb]); A = sp.bmat([[Kz.T @ Kz, Vz.T, Bz.T], [Vz, None, None], [Bz, None, None]]).tocsr()
    As = (d(s) @ A @ d(s) + 0 * sp.identity(len(s))).tocsr(); As.sort_indices(); ps = PyPardisoSolver(mtype=11); ps.factorize(As); Kt, Ft, Bt, Wt = K.T.tocsr(), Fl.T.tocsr(), Bm.T.tocsr(), W.T.tocsr(); u, l, p = np.zeros((n, c), LD), np.zeros((w, c), LD), np.zeros((b, c), LD); h = []; f8 = lambda x: x.astype(float); S = s[:, None]
    for it in range(rounds):
        t = mul(Wt, l)
        ru = f8(mul(Tt, F - mul(Kt, mul(K, u)) - mul(Ft, t) - mul(Bt, p))); rp = f8(gm - mul(Bm, u)); fu = mul(Fl, u) - psi
        e = np.vstack([ru, f8(-mul(W, fu)), rp]); x = S * np.asarray(ps.solve(As, np.asfortranarray(S * e))).reshape(e.shape); du = mul(T, x[:nz].astype(LD)); u = u + du
        l, p = l + x[nz:nz + w], p + x[nz + w:]
        dV = mul(K, du); en = np.sqrt((mul(K, u)**2).sum(0)); h.append(float((np.sqrt((dV**2).sum(0)) / np.maximum(en, 1e-300)).max()))
        if not np.isfinite(h[-1]) or h[-1] < 1e-15 or it > 8 and h[-1] > .9 * min(h[-5:-1]): break
    ps.free_memory(everything=True); t = mul(Wt, l); V = mul(K, u); cc = F.astype(LD).T @ u; E = D0 - cc - cc.T + V.T @ V; rw = ww[:, None] * mul(W, mul(Fl, u) - psi); rb = sb[:, None] * (mul(Bm, u) - gm); g = su[:, None] * mul(Tt, F - mul(Kt, V) - mul(Ft, t) - mul(Bt, p)); z = lambda y: np.sqrt((y**2).sum(0))
    return V, u, f8((E + E.T) / 2), dict(last=h[-1], its=len(h), hist=h, last_each=f8((z(dV) / en)).tolist(), rows_each=f8(np.hypot(z(rw), z(rb)) / en).tolist(), ru_each=f8(z(g) / en).tolist(), rows=float((np.hypot(z(rw), z(rb)) / en).max()), ru=float((z(g) / en).max()), sets=int(ne), p=(t, live, p))


