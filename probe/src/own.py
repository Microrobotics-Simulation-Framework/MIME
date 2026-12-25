"""own.py: a second direct solve of a stored system: least |D u|^2 / 2 - f.u with B u = g, one row left out in every connected set.
One symmetric sparse matrix in u and the multiplier; the leaf rows change to directions of unit energy first. One LU, then refinement with residuals and sums in 80-bit numbers. Shares no line with the other reference. And more poses."""
import numpy as np, scipy.sparse as sp
LD = np.longdouble
def mul(A, x):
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
def solve(D, B, F, G, D0, drop, leaf=None, rounds=45):
    from pypardiso import PyPardisoSolver
    D = D.tocsr(); D.eliminate_zeros(); use = np.flatnonzero(np.diff(D.indptr)); D = D[use]; leaf = leaf[use]; B = B.tocsr(); keep = np.setdiff1d(np.flatnonzero(np.diff(B.indptr)), drop); B, G = B[keep], G[keep]; n, k, b = D.shape[1], D.shape[0], B.shape[0]; T = basis(D, leaf); Dz, Bz = (D @ T).tocsr(), (B @ T).tocsr(); Tt = T.T.tocsr(); nz = T.shape[1]
    dg = np.asarray(Dz.multiply(Dz).sum(0)).ravel(); su = 1 / np.sqrt(np.where(dg > 0, dg, 1.)); sb = 1 / np.sqrt(np.asarray(Bz.multiply(Bz) @ su**2).ravel()); s = np.concatenate([su, sb]); d = sp.diags(s); As = (d @ sp.bmat([[Dz.T @ Dz, Bz.T], [Bz, None]]).tocsr() @ d + 0 * sp.identity(len(s))).tocsr(); As.sort_indices()      # in directions of unit energy a square loses nothing that matters; only the corrections use it
    ps = PyPardisoSolver(mtype=11); ps.factorize(As); Dt, Bt = D.T.tocsr(), B.T.tocsr(); c = F.shape[1]; u, r, p = np.zeros((n, c), LD), np.zeros((k, c), LD), np.zeros((b, c), LD); h = []
    for it in range(rounds):
        V = mul(D, u); e = np.vstack([Tt @ (F - mul(Dt, V) - mul(Bt, p)).astype(float), (G - mul(B, u)).astype(float)]); x = s[:, None] * np.asarray(ps.solve(As, np.asfortranarray(s[:, None] * e))).reshape(e.shape); du = mul(T, x[:nz].astype(LD)); u = u + du; p = p + x[nz:]; dV = mul(D, du); en = np.sqrt((mul(D, u)**2).sum(0)); h.append(float((np.sqrt((dV**2).sum(0)) / np.maximum(en, 1e-300)).max()))
        if not np.isfinite(h[-1]) or h[-1] < 1e-15 or it > 8 and h[-1] > .9 * min(h[-5:-1]): break
    ps.free_memory(everything=True); V = mul(D, u); q = F.astype(LD).T @ u; E = D0 - q - q.T + V.T @ V; g = su[:, None] * mul(Tt, F - mul(Dt, V) - mul(Bt, p)); rb = sb[:, None] * (mul(B, u) - G)
    return u, V, ((E + E.T) / 2).astype(float), dict(last=h[-1], its=len(h), hist=h, rows=float((np.sqrt((rb**2).sum(0)) / en).max()), ru=float((np.sqrt((g**2).sum(0)) / en).max()), dropped=len(drop))
SEED = 361014
def radius(name):
    """y: body radius drawn; v: births at the usual one"""
    a = name.split(':'); return float((1., 2., 3., 4.5, 5.5, 6.3)[int(a[1]) % 6]) if a[0] == 'y' else 3.0
def rig(name):
    """y:I ordinary: radius by I mod 6, gap from 0.3 to 0.003, 3 to 6 levels, any place. v:I births: a wall passes a lattice vertex, edge or plane by 1e-2 to 1e-11"""
    import cases
    from geom import Rig
    a = name.split(':'); i = int(a[1]); r = np.random.default_rng((SEED, 5 if a[0] == 'y' else 6, i)); d = r.standard_normal(3); d /= np.linalg.norm(d)
    if a[0] == 'y':
        gap = 10.**(-.52 - 2 * r.random()); off = .98 * (r.random(3) - .5); return Rig(off, d, 7 - radius(name) - gap, 1.0, 3 + i // 6 % 4, 3.0)
    for t in range(200):
        off = r.random(3) - .5; q = cases.born(off, d, ('vo', 'vi', 'ed', 'po')[i % 4], 10.**-(2 + 9 * r.random()), gap=(.3, .03, .01)[i % 3])
        if cases.inside(q) > 1e-3: return q
    raise ValueError(name)
