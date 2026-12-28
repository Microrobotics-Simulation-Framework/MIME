"""Iterative solvers for a symmetric matrix given as cell matrices: overlapping patches + coarse functions (nested splines or
slow members found cell by cell), conjugate steps. All matrices scaled to unit diagonal."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sl, time

RIDGE = 1e-13


class Mat:
    def __init__(s, E, nf, B, ridge=RIDGE):
        d = np.zeros(nf)
        for i, a in E:
            d[i] += np.diag(a)
        s.use = np.flatnonzero(d > 1e-26 * d.max()); s.n = len(s.use); num = np.full(nf, -1); num[s.use] = np.arange(s.n); s.num = num
        s.s = 1 / np.sqrt(d[s.use]); s.ids, s.el = [], []
        A = None; I, J, V, k = [], [], [], 0
        for i, a in E:
            m = num[i] >= 0; j = num[i[m]]; a = a[np.ix_(m, m)] * s.s[j][:, None] * s.s[j]
            s.ids.append(j); s.el.append(a); I.append(np.repeat(j, len(j)).astype(np.int32)); J.append(np.tile(j, len(j)).astype(np.int32)); V.append(a.ravel()); k += a.size
            if k > 3e7: A, I, J, V, k = s.add(A, I, J, V)
        A = s.add(A, I, J, V)[0]
        s.A = (A + ridge * sp.eye(s.n)).tocsr(); s.A.sort_indices(); s.B = B[s.use] * s.s[:, None]

    def add(s, A, I, J, V):
        if I:
            N = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (s.n, s.n)); A = N if A is None else A + N
        return A, [], [], [], 0


class Direct:
    def __init__(s, A):
        import pypardiso
        s.p = pypardiso.PyPardisoSolver(mtype=2); s.U = sp.triu(A).tocsr(); s.U.sort_indices(); s.p.factorize(s.U); s.A = A
        s.nnz = int(s.p.get_iparm(18)); s.flop = float(s.p.get_iparm(19)) * 1e6
    def __call__(s, r, more=0):
        r = np.asfortranarray(r); y = s.p.solve(s.U, r).reshape(r.shape)
        for _ in range(more): y = y + s.p.solve(s.U, np.asfortranarray(r - s.A @ y)).reshape(r.shape)
        return y


class Patches:
    """sum over patches of the inverse of the patch's part of A"""
    def __init__(s, A, sets, weights=None, ridge=1e-12):
        s.sets = sets; s.inv = []; s.w = weights
        for q in sets:
            a = A[q][:, q].toarray(); a[np.diag_indices(len(q))] += ridge
            try: c = sl.cho_factor(a, lower=True)
            except np.linalg.LinAlgError: a[np.diag_indices(len(q))] += 1e-9; c = sl.cho_factor(a, lower=True)
            s.inv.append(sl.cho_solve(c, np.eye(len(q))))
        s.stored = sum(len(q) * (len(q) + 1) // 2 for q in sets); s.mult = sum(len(q) ** 2 for q in sets)
    def __call__(s, r):
        z = np.zeros_like(r)
        for q, i in zip(s.sets, s.inv):
            if s.w is None: z[q] += i @ r[q]
            else: w = s.w[q][:, None]; z[q] += w * (i @ (w * r[q]))
        return z


def spectral(M, tau, zero=1e-10, elem=None):
    """slow members cell by cell: cell energy p'E p against the energy of the cut-off D p, D = 1 / number of cells of a function"""
    cnt = np.zeros(M.n)
    for i in M.ids: cnt[i] += 1
    I, J, V, k, lam = [], [], [], 0, []
    for i, e in zip(M.ids, M.el):
        D = 1 / cnt[i]; b = M.A[i][:, i].toarray() * D[:, None] * D; t = e + b
        w, Q = sl.eigh(t); g = w > zero * w[-1]; W = Q[:, g] / np.sqrt(w[g]); m, P = sl.eigh(W.T @ b @ W); l = 1 / np.maximum(m, 1e-300) - 1; lam.append(np.sort(l))
        g = l < tau; Z = D[:, None] * (W @ P[:, g]); c = Z.shape[1]
        I.append(np.repeat(i, c)); J.append(np.tile(np.arange(k, k + c), len(i))); V.append(Z.ravel()); k += c
    Z = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (M.n, k)); return Z, lam


class Coarse:
    def __init__(s, A, Z, ridge=1e-12):
        s.Z = Z; s.T = Z.T.tocsr(); C = (s.T @ (A @ Z)).tocsr(); d = np.maximum(C.diagonal(), 1e-300); s.s = 1 / np.sqrt(d); C = sp.diags(s.s) @ C @ sp.diags(s.s) + ridge * sp.eye(len(d)); s.C = C.tocsr(); s.D = Direct(s.C); s.n = len(d)
    def __call__(s, r): return s.Z @ (s.s[:, None] * s.D(s.s[:, None] * (s.T @ r)))


REF = {1: np.array([1, 2, 1]) / 2, 2: np.array([1, 3, 3, 1]) / 4, 3: np.array([1, 4, 6, 4, 1]) / 8}


def splines(pr, num, scale, fine_g, fld, com, place, film):
    """twice as wide splines as sums of the fine ones; fld, com, place: description of the fine functions (alive ones, in order)"""
    cg = np.array([(g - 1) // 2 + 3 for g in fine_g]); key = {}
    I, J, V = [], [], []; n = len(fld)
    look = np.full((fld.max() + 1, 3, *fine_g), -1, int); look[fld, com, place[:, 0], place[:, 1], place[:, 2]] = np.arange(n)
    CF, CC, CP = [], [], []; k = 0
    for f in np.unique(fld):
        for c in range(1 if f == film else 3):
            deg = [3] * 3 if f == film else [1 if i == c else 2 for i in range(3)]
            w = [REF[p] for p in deg]
            for P in np.ndindex(*cg):
                # fine places 2 P - p + j
                q = [2 * P[i] - deg[i] + np.arange(deg[i] + 2) for i in range(3)]; m = [(a >= 0) & (a < fine_g[i]) for i, a in enumerate(q)]
                if not all(a.any() for a in m): continue
                L = look[f, c][np.ix_(*[a[b] for a, b in zip(q, m)])]; Wt = np.einsum('i,j,k->ijk', *[a[b] for a, b in zip(w, m)]); g = L >= 0
                if not g.any(): continue
                I.append(L[g]); V.append(Wt[g] / scale[L[g]]); J.append(np.full(g.sum(), k)); k += 1; CF.append(f); CC.append(c); CP.append(P)
    Z = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, k)); return Z, cg, np.array(CF), np.array(CC), np.array(CP)


def boxes(place, wide, step=1):
    """patches: all functions with places in a cube `wide` wide"""
    hi = place.max(0) + 1; order = np.lexsort(place.T[::-1]); out = []
    t = {}
    for i, p in enumerate(map(tuple, place)): t.setdefault(p, []).append(i)
    for P in np.ndindex(*[max(1, (h - wide + step - 1) // step + 1) for h in hi]):
        q = [i for d in np.ndindex(wide, wide, wide) for i in t.get(tuple(np.array(P) * step + d), ())]
        if q: out.append(np.array(q))
    return out


def top(A, S, n, it=25, seed=0):
    """largest value of S A"""
    x = np.random.default_rng(seed).normal(size=(n, 1)); l = 1.
    for _ in range(it):
        y = S(A @ x); l = float(np.sqrt((y * (A @ y)).sum() / (x * (A @ x)).sum())); x = y / np.linalg.norm(y)
    return l


class Level:
    """cycle: patches, the coarser levels, patches"""
    def __init__(s, A, S, coarse, cyc=True): s.A, s.S, s.c, s.cyc = A, S, coarse, cyc; s.om = 1 / (1.05 * top(A, S, A.shape[0])) if cyc else 1.
    def __call__(s, r):
        if not s.cyc: return s.S(r) + (s.c(r) if s.c else 0)
        z = s.om * s.S(r)
        if s.c: z = z + s.c(r - s.A @ z)
        return z + s.om * s.S(r - s.A @ z)


class Film:
    """solve the film scalar's part whole before and after"""
    def __init__(s, A, idx, inner): s.i = idx; s.A = A; s.c = A[idx].tocsr(); D = s.c[:, idx].toarray(); s.f = sl.cho_factor(D + 1e-12 * np.eye(len(idx))); s.M = inner; s.stored = len(idx) ** 2 // 2
    def ex(s, r): z = np.zeros_like(r); z[s.i] = sl.cho_solve(s.f, r[s.i]); return z
    def __call__(s, r): z = s.ex(r); y = s.M(r - s.A @ z); z = z + y; return z + s.ex(r - s.A @ z)


def cg(A, b, M, S0, xd, most=400, marks=(1e-6, 1e-9)):
    """conjugate steps, every column by itself; steps until each mark; force: 6 x 6 part from the first six columns"""
    dot = lambda a, b: np.einsum('ij,ij->j', a, b); Exd = dot(xd, b); x = np.zeros_like(b); r = b.copy(); z = M(r); p = z.copy(); rz = dot(r, z)
    F = np.diag(S0) - np.einsum('ij,ij->j', b[:, :6], xd[:, :6]); done = [np.full(b.shape[1], -1) for _ in marks]; df = np.full(6, -1); hist = []; al_, be_ = [], []
    for k in range(1, most + 1):
        q = A @ p; al = rz / np.maximum(dot(p, q), 1e-300); x += al * p; r -= al * q; e = xd - x; en = dot(e, A @ e); hist.append((en / Exd).max())
        for d, m in zip(done, marks): d[(d < 0) & (en <= m * Exd)] = k
        g = (df < 0) & (en[:6] <= 1e-3 * np.abs(F)); df[g] = k
        z = M(r); rn = dot(r, z); be = rn / np.maximum(rz, 1e-300); al_.append(al[0]); be_.append(be[0]); p = z + be * p; rz = rn
        if (done[-1] >= 0).all() and (df >= 0).all(): break
        if not np.isfinite(rz).all(): break
    T = np.diag([1 / al_[0]] + [1 / al_[i] + be_[i - 1] / al_[i - 1] for i in range(1, len(al_))]) + sum(np.diag(np.sqrt(np.maximum(be_[:-1], 0)) / al_[:-1], j) for j in (1, -1)) if len(al_) > 1 else np.eye(1)
    try: ev = np.linalg.eigvalsh(T)
    except Exception: ev = np.array([np.nan])
    wm = lambda d: int(d.max()) if (d >= 0).all() else -k
    return dict(steps6=wm(done[0]), steps9=wm(done[1]), force=wm(df), each6=done[0].tolist(), least=float(ev[0]), most=float(ev[-1]), end=float(hist[-1]))


def scalars(scale, fine_g, fld, com, place, film, only=None):
    """columns: the film scalar's functions, and for every edge field F the potentials F grad(phi), phi one quadratic spline"""
    n = len(fld); look = np.full((fld.max() + 1, 3, *fine_g), -1, int); look[fld, com, place[:, 0], place[:, 1], place[:, 2]] = np.arange(n)
    G = np.array(list(np.ndindex(*fine_g))); I, J, V = [], [], []; k = 0
    if film >= 0: i = np.flatnonzero(fld == film); I.append(i); J.append(np.arange(len(i))); V.append(np.ones(len(i))); k = len(i)
    for f in np.unique(fld):
        if f == film or (only is not None and f not in only): continue
        for c in range(3):
            for sh, sg in ((1, 1.), (0, -1.)):
                Q = G.copy(); Q[:, c] -= sh; ok = Q[:, c] >= 0; t = np.where(ok, look[f, c, Q[:, 0], Q[:, 1], np.maximum(Q[:, 2], 0)] if c == 2 else look[f, c, np.maximum(Q[:, 0], 0), np.maximum(Q[:, 1], 0), Q[:, 2]], -1); g = t >= 0
                I.append(t[g]); J.append(k + np.flatnonzero(g)); V.append(sg / scale[t[g]])
        k += len(G)
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, k))


class Family:
    """solve a whole subfamily (columns T) before and after"""
    def __init__(s, A, T, inner, low=1e-9):
        T = T.tocsc(); w = np.sqrt(np.asarray(T.multiply(T).sum(0)).ravel()); g = w > 0; T = T[:, g] @ sp.diags(1 / w[g]); C = (T.T @ (A @ T)).tocsr(); d = C.diagonal(); g = np.flatnonzero(d > low); s.T = (T[:, g] @ sp.diags(1 / np.sqrt(d[g]))).tocsr(); s.Tt = s.T.T.tocsr()
        C = (s.Tt @ (A @ s.T)).tocsr(); s.D = Direct((C + 1e-11 * sp.eye(len(g))).tocsr()); s.n = len(g); s.stored = s.D.nnz + s.T.nnz; s.A = A; s.M = inner
    def ex(s, r): return s.T @ s.D(s.Tt @ r)
    def __call__(s, r): z = s.ex(r); y = s.M(r - s.A @ z); z = z + y; return z + s.ex(r - s.A @ z)
