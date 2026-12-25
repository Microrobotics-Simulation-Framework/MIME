import numpy as np, scipy.sparse as sp, scipy.linalg as sla, time
from numba import njit, prange
import fd, lf, poses
from core import W0, W1, gauss
O3 = fd.O3
NB = 1 << 20
KCUT = 1e-10
HITS = []
PARTS = True
KEEP = True

def q1(c2):
    return np.eye(3) if c2 is None else np.array(W0) if c2 == 0 else np.array(W1)

class Mesh:

    def __init__(s, S, K):
        lv = np.array([k for k, x in S.leaf])
        X = np.array([x for k, x in S.leaf], np.int64)
        s.S, s.K = (S, K)
        s.F = S.L + 8
        L = S.L
        k = np.minimum(lv, K)
        I = X >> (lv - k)[:, None]
        w = getattr(S, 'want', None)
        key = np.column_stack([k + 64, I, np.zeros(len(k), np.int64) if w is None else np.where(lv <= K, w, 0)])
        u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        s.k = u[:, 0] - 64
        s.I = u[:, 1:4]
        s.of_leaf = inv
        s.nc = len(u)
        s.true = np.array([lv[first[c]] == s.k[c] for c in range(s.nc)])
        rows, cols, vals = ([], [], [])
        for kk in np.unique(s.k):
            q = np.flatnonzero(s.k == kk)
            A = (2 * s.I[q][:, None] + O3[None]).reshape(-1, 3)
            loc = np.repeat(q, 27) * 27 + np.tile(np.arange(27), len(q))
            hang = lf.hanging(S, kk, A)
            rows.append(loc[~hang])
            cols.append(s.key(kk, A[~hang]))
            vals.append(np.ones((~hang).sum()))
            for i in np.flatnonzero(hang):
                opt = []
                for c in A[i]:
                    if c % 2 == 0:
                        opt.append([(c // 2, 1.0)])
                    else:
                        b = c // 4
                        opt.append([(2 * b + j, lf.W1[c - 4 * b][j]) for j in range(3)])
                P = np.array([[x[0], y[0], z[0]] for x in opt[0] for y in opt[1] for z in opt[2]], np.int64)
                w = np.array([x[1] * y[1] * z[1] for x in opt[0] for y in opt[1] for z in opt[2]])
                for k_, P, w in lf.chain(S, int(kk) - 1, P, w):
                    rows.append(np.full(len(w), loc[i]))
                    cols.append(s.key(k_, P))
                    vals.append(w)
        rows, cols, vals = map(np.concatenate, (rows, cols, vals))
        s.pts, ci = np.unique(cols, return_inverse=True)
        s.G = sp.csr_matrix((vals, (rows, ci.ravel())), (27 * s.nc, len(s.pts)))

    def key(s, k, A):
        m = 2 ** (s.S.L - k)
        B = A * m
        return (B[:, 0] * NB + B[:, 1]) * NB + B[:, 2]

def interp(Mf, Mc):
    par = np.full(Mf.nc, -1)
    par[Mf.of_leaf] = Mc.of_leaf
    r, c, v = ([], [], [])
    W = {}
    for e in range(Mf.nc):
        p = par[e]
        dk = Mf.k[e] - Mc.k[p]
        if dk == 0:
            t = None
        else:
            t = tuple(Mf.I[e] - 2 * Mc.I[p])
        if t not in W:
            qs = [q1(None if t is None else t[j]) for j in range(3)]
            W[t] = np.kron(np.kron(qs[0], qs[1]), qs[2])
        i, j = np.nonzero(W[t])
        r.append(27 * e + i)
        c.append(27 * p + j)
        v.append(W[t][i, j])
    I = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (27 * Mf.nc, 27 * Mc.nc)) @ Mc.G
    g = Mf.G.tocoo()
    one = np.flatnonzero(np.diff(Mf.G.indptr) == 1)
    pick = np.full(len(Mf.pts), -1)
    pick[Mf.G.indices[Mf.G.indptr[one]]] = one
    I = I.tocsr()
    no = np.flatnonzero(pick < 0)
    if len(no):
        w = np.searchsorted(Mc.pts, Mf.pts[no])
        assert (Mc.pts[w] == Mf.pts[no]).all()
        I = sp.vstack([I, sp.csr_matrix((np.ones(len(no)), (np.arange(len(no)), w)), (len(no), len(Mc.pts)))]).tocsr()
        pick[no] = 27 * Mf.nc + np.arange(len(no))
    return (I[pick].tocsr(), par)

def local(D, G, cols, rows, Q, tol, want_T, ndup=0):
    n = len(cols)
    lo = D.indptr[cols]
    hi = D.indptr[cols + 1]
    ii = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])
    jj = np.repeat(np.arange(n), hi - lo)
    ru, rl = np.unique(D.indices[ii], return_inverse=True)
    A = np.zeros((max(len(ru), n), n))
    A[rl, jj] = D.data[ii]
    dc = 1 / np.linalg.norm(A, axis=0)
    Aq, A = np.linalg.qr(A * dc)
    g = np.zeros((len(rows), n))
    pos = {int(q): i for i, q in enumerate(rows)}
    for j, c in enumerate(cols):
        for q in range(G.indptr[c], G.indptr[c + 1]):
            i = pos.get(int(G.indices[q]))
            if i is not None:
                g[i, j] = G.data[q]
            elif G.data[q] != 0:
                raise ValueError('a row outside the patch')
    Ua, sa, Va = np.linalg.svd(A)
    kp = sa > KCUT * sa[0] if KCUT >= 0 else np.arange(len(sa)) < n - ndup
    HITS.append((int((sa < 1e-10 * sa[0]).sum()), ndup, float(sa[n - ndup - 1] / sa[0]), float(sa[n - ndup] / sa[0]) if ndup else 0.0))
    F = Va[kp].T / sa[kp]
    M = (g if Q is None else Q @ g) * dc @ F
    rn = np.linalg.norm(M, axis=1)
    sc = np.where(rn > 0, 1 / np.where(rn > 0, rn, 1), 0) if Q is None else np.ones(len(rn))
    M = M * sc[:, None]
    U, sv, Vt = np.linalg.svd(M, full_matrices=True)
    rk = int((sv > tol * max(sv[0], 1e-300)).sum()) if len(sv) else 0
    info = [float(sv[rk - 1] / sv[0]) if rk else 1.0, float(sv[rk] / sv[0]) if rk < len(sv) else 0.0, n, len(rows), rk, float(sa[kp].min() / sa[0]), int((~kp).sum()), float(sa[-1] / sa[0])]
    Ek = Aq @ Ua[:, kp]
    Y = F @ Vt[rk:].T
    E = (Ek @ Vt[rk:].T)[:len(ru)]
    T = TE = None
    if want_T:
        w = Vt[:rk].T @ (U[:, :rk].T * sc / sv[:rk, None])
        w = w if Q is None else w @ Q
        T = dc[:, None] * (F @ w)
        TE = (Ek @ w)[:len(ru)]
    return (dc[:, None] * Y, T, (ru, E, TE), info, sv / max(sv[0], 1e-300) if len(sv) else sv)

def wet(S):
    from bx import face_quad
    gx, gw = gauss(8)
    P = np.empty((60000, 3))
    W = np.empty(60000)
    at = {(k,) + tuple(map(int, x)): i for i, (k, x) in enumerate(S.leaf)}
    out = []
    for i, (k, x) in enumerate(S.leaf):
        hh = S.h0 / 2.0 ** k
        for a in range(3):
            for sd in (0, 1):
                y = np.array(x, np.int64)
                y[a] += 1 if sd else -1
                for q in range(k, -1, -1):
                    j = at.get((q,) + tuple((y >> k - q).tolist()))
                    if j is not None:
                        break
                if j is None or (q == k and (not sd)):
                    continue
                z = S.org + hh * np.array(x)
                pl = z[a] + (hh if sd else 0.0)
                n = face_quad(a, pl, z[(a + 1) % 3], z[(a + 2) % 3], hh, S.C, S.R, 0, gx, gw, P, W)
                if n and W[:n].sum() > 0:
                    out.append((i, j))
    return np.array(out, np.int64)

def _sub(G, rows, cols):
    return G[:, cols].tocsr()[rows].toarray()

class Level:
    pass

class MG:

    def __init__(s, S, Lf, tol=1e-10, depth=99, nmin=2, log=None, patch='star', every=False, null='keep', home=None, shift=0, extra=None, chains=None):
        """chains: see chain_patches. home: for each leaf the lattice index (its own level) of the cell it is counted with ('big'); shift: blocks shifted by one cell of each level ('two', second tree); extra: more sets of leaves that get a patch on the leaf level.
        The lattice's cells and functions (Mesh, interp, boxed) stay; only the blocks of rows, and so the functions inside a block, change."""
        s.home, s.shift, s.extra, s.chains = (home, shift, extra, chains)
        t0 = time.time()
        s.S, s.Lf = (S, Lf)
        s.patch = patch
        s.every = every
        s.null = null
        s.lev = []
        L = S.L
        M = Mesh(S, L)
        nl = M.nc
        lev = np.searchsorted(S.sz // 3, Lf.pts, side='right') - 1
        key = np.empty(Lf.npt, np.int64)
        for k in range(L + 1):
            q = np.flatnonzero(lev == k)
            if len(q):
                A = np.array(np.unravel_index(Lf.pts[q] - S.sz[k] // 3, S.sh[k])).T - 1 + 2 * S.o[k]
                key[q] = M.key(k, A)
        o = np.argsort(key)
        assert (key[o] == M.pts).all(), 'the leaf points differ'
        look = np.empty(Lf.npt, np.int64)
        look[o] = np.arange(Lf.npt)
        col = 3 * look[Lf.act // 3] + Lf.act % 3
        s.perm = np.argsort(col)
        act = col[s.perm]
        Dk = Lf.D[:Lf.nk].tocsc()[:, s.perm]
        B = Lf.B.tocsc()[:, s.perm]
        ro = np.argsort(M.of_leaf)
        s.box = hasattr(Lf, 'lat')
        vol = S.one[::4] ** 2 if s.box else S.piv[:, 0]
        leaf_of = np.empty(nl, np.int64)
        leaf_of[M.of_leaf] = np.arange(nl)
        rowc = (81 * leaf_of[:, None] + np.arange(81)).ravel()
        rowb = (4 * leaf_of[:, None] + np.arange(4)).ravel()
        s.rowb = rowb
        s.rowd = rowc
        l = Level()
        l.M = M
        l.act = act
        l.D = Dk[rowc].tocsc()
        l.drow = np.repeat(np.arange(nl), 81)
        l.G = B[rowb].tocsc()
        l.grow = np.repeat(np.arange(nl), 4)
        l.gmean = np.tile([True, False, False, False], nl)
        l.vol = np.repeat(vol[leaf_of], 4)
        l.nb = nl
        l.lb = M.of_leaf.copy()
        l.bk = M.k.copy()
        l.bI = M.I.copy()
        l.bt = np.zeros(nl, np.int64)
        s.leaf_of = leaf_of
        s.lev.append(l)
        s.splits = []
        l.adj = None
        if PARTS:
            l.edge = 4 * M.of_leaf[wet(S)]
            s.graph(l)
        if s.box:
            l.sets = s.colsets(M, act)
        del Dk, B, l
        s.info = {}
        s.moved = 0
        s.leafat = {(int(k),) + tuple(map(int, x)): i for i, (k, x) in enumerate(S.leaf)}
        while True:
            l = s.lev[-1]
            l.dup = l.dup if hasattr(l, 'dup') else np.zeros(l.nb, np.int64)
            l.D.eliminate_zeros()
            l.D.sort_indices()
            l.G.eliminate_zeros()
            l.n = l.D.shape[1]
            K = l.M.K
            c = l.D.tocoo()
            Sp = sp.csc_matrix((np.ones(len(c.data)), (l.drow[c.row], c.col)), (l.nb, l.n))
            Sp.sum_duplicates()
            l.Sp = Sp
            Sr = Sp.tocsr()
            l.Sr = Sr
            l.last = len(s.lev) > depth or K <= -20 or l.M.nc == 1 or (K <= 0 and 2 ** K * max(S.n[0]) <= nmin)
            l.byc = [np.flatnonzero(l.grow == e) for e in range(l.nb)]
            if l.last:
                s.last(l, tol)
                break
            s.stars(l, tol)
            s.merge(l, tol)
            if log:
                log('level', K, 'cells', l.M.nc, 'unknowns', l.n, 'stars', len(l.pl), '%.0f s' % (time.time() - t0))
        s.t = time.time() - t0

    def colsets(s, M, act):
        pos = np.full(3 * len(M.pts), -1, np.int64)
        pos[act] = np.arange(len(act))
        out = []
        for e in range(M.nc):
            c = s.Lf.lat[int(M.k[e])][tuple(M.I[e].tolist())]
            if len(c.own) == 0:
                continue
            q = M.key(int(M.k[e]), 2 * M.I[e][None] + O3[c.own])
            p = np.searchsorted(M.pts, q)
            assert (M.pts[p] == q).all()
            j = pos[(3 * p[:, None] + np.arange(3)).ravel()]
            assert (j >= 0).all()
            out.append((e, c, j))
        return out

    def boxed(s, l, E, Mc, kids):
        o = np.zeros(l.n, bool)
        R, C, V = ([], [], [])
        own = {}
        for e, c, j in l.sets:
            own[e] = (c, j)
            A = np.kron(c.conv(), np.eye(3))
            R.append(np.repeat(j, len(j)))
            C.append(np.tile(j, len(j)))
            V.append(A.ravel())
            o[j] = True
        q = np.flatnonzero(~o)
        Q = sp.csr_matrix((np.concatenate(V + [np.ones(len(q))]), (np.concatenate(R + [q]), np.concatenate(C + [q]))), (l.n, l.n))
        sets = s.colsets(Mc, np.arange(E.shape[1]))
        at = {id(c): e for e, c, j in sets}
        return s.Lf.recol((Q @ E).tocsr(), sets, lambda c: own.get(int(kids[at[id(c)]][0])) if len(kids[at[id(c)]]) == 1 else None)

    def inside(s, l, cells):
        w = np.zeros(l.nb)
        w[cells] = 1
        cand = np.unique(np.concatenate([l.Sr.indices[l.Sr.indptr[e]:l.Sr.indptr[e + 1]] for e in cells]))
        cnt = np.array([w[l.Sp.indices[l.Sp.indptr[j]:l.Sp.indptr[j + 1]]].all() for j in cand])
        return cand[cnt]

    def stars(s, l, tol):
        sets = {}
        fine = l.bk == l.M.K
        for j in range(l.n):
            t = tuple(l.Sp.indices[l.Sp.indptr[j]:l.Sp.indptr[j + 1]])
            t = tuple(sorted(t))
            sets[t] = 1
        given = set()
        if s.extra and len(s.lev) == 1:
            for t in s.extra:
                given.add(tuple(sorted(int(l.M.of_leaf[e]) for e in t)))
            for t in given:
                sets[t] = 1
        by = {}
        ss = sorted(sets, key=len, reverse=True)
        kept = []
        where = [[] for _ in range(l.nb)]
        for t in ss:
            f = set(t)
            if any((f <= kept[i][1] for i in where[t[0]])):
                continue
            for e in t:
                where[e].append(len(kept))
            kept.append((t, f))
        l.pl = []
        l.Y = []
        l.E = []
        inf = []
        l.starcells = []
        eps = []
        l.nstar_all = len(kept)
        for t, f in sorted(kept):
            t = np.array(t)
            if l.M.K > 0 and (not fine[t].any()) and (not s.every) and tuple(t) not in given:
                continue
            if s.patch == 'star':
                cols = s.inside(l, t)
                rows = np.concatenate([l.byc[e] for e in t])
            else:
                cols = np.unique(np.concatenate([l.Sr.indices[l.Sr.indptr[e]:l.Sr.indptr[e + 1]] for e in t]))
                rows = np.concatenate([l.byc[e] for e in np.unique(np.concatenate([l.Sp.indices[l.Sp.indptr[j]:l.Sp.indptr[j + 1]] for j in cols]))])
            tq = s.means(l, rows)
            Y, _, X, i, sv = local(l.D, l.G, cols, rows, np.linalg.svd(tq)[2][len(tq):] if s.null == 'drop' else None, tol, False, int(l.dup[t].sum()))
            inf.append(i)
            eps.append(float(np.linalg.norm(tq @ _sub(l.G, rows, cols) @ Y)) if s.null == 'drop' and Y.shape[1] else i[0])
            if Y.shape[1]:
                l.pl.append(cols)
                l.Y.append(Y)
                l.E.append(X if KEEP else (np.zeros(0, np.int64), np.zeros((0, Y.shape[1])), None))
                l.starcells.append(t)
        s.info['star%d' % l.M.K] = np.array(inf)
        if s.chains:
            s.chain_patches(l, tol)
        l.eps = np.array(eps)
        l.npl = len(l.pl)
        l.pack = pack(l.pl, l.Y, l.E)
        if not KEEP:
            l.Y = []

    def chain_patches(s, l, tol):
        """chains of small functions, on every level of the tree by the same rule, with that level's functions, cells and rows.
        For the middle node of an edge (direction c) of the level's lattice that touches a cell holding a cut leaf, and a component b across the edge: the node's function, plus the two face-centre functions of the faces normal to b beside the edge, so that no net
        flux crosses either face, plus, in a leaf that still has its four rows, the leaf's own functions (one fixed map a leaf, as in the graph start) so that the other three rows are met. Consecutive edges along a (a, b, c all different) form a chain; neighbours overlap
        in one station, so the chain's energy matrix is tridiagonal; one exact solve a chain. No height, no length, no home cell, no change of level enters."""
        if any(q in s.chains for q in 'EVX'):
            return s.wide_chains(l) if len(s.lev) == 1 else None
        S, M = (s.S, l.M)
        K = int(M.K)
        pos = np.full(3 * len(M.pts), -1, np.int64)
        pos[l.act] = np.arange(len(l.act))
        cut = np.zeros(l.nb, bool)
        for i, (k, x) in enumerate(S.leaf):
            cut[l.lb[i]] |= 'all' in s.chains or S.piv[i, 0] < (S.h0 / 2.0 ** k) ** 3 * (1 - 1e-12)
        own = [np.zeros(0, np.int64)] * l.nb
        for e, _, j in l.sets:
            own[e] = np.sort(j)
        mine = np.zeros(l.n, bool)
        for j in own:
            mine[j] = True
        size = np.sqrt(np.asarray(l.D.multiply(l.D).sum(0)).ravel())
        Gr = l.G.tocsr()
        Dr = l.D.tocsr()
        dro = [np.flatnonzero(l.drow == e) for e in range(l.nb)]
        Q = [None] * l.nb

        def qmap(e):
            if Q[e] is None:
                u, r = own[e], l.byc[e][1:]
                A = Dr[dro[e]][:, u].toarray()
                sc = 1 / np.linalg.norm(A, axis=0)
                Rt = np.linalg.qr(A * sc, mode='r')
                W = sla.solve_triangular(Rt, (Gr[r][:, u].toarray() * sc).T, trans='T')
                cw = np.linalg.norm(W, axis=0)
                Qw, Rw = np.linalg.qr(W / cw)
                Q[e] = sc[:, None] * sla.solve_triangular(Rt, Qw @ sla.solve_triangular(Rw, np.diag(1 / cw), trans='T'))
            return Q[e]

        def at(A):
            q = M.key(K, np.asarray(A)[None])[0] if K >= 0 else int((lambda B: (B[0] * NB + B[1]) * NB + B[2])(np.asarray(A) * 2 ** (S.L - K)))
            w = min(np.searchsorted(M.pts, q), len(M.pts) - 1)
            return w if M.pts[w] == q else -1
        F = {}
        O = np.eye(3, dtype=np.int64)
        info = dict(level=K, functions=0, numbers=0, chains=0, longest=0, offband=0.0, rows=0.0, left=0, weakest=1.0)
        s.chinfo = getattr(s, 'chinfo', []) + [info]
        sup = lambda j: l.Sp.indices[l.Sp.indptr[j]:l.Sp.indptr[j + 1]]
        X = M.I[M.k == K].reshape(-1, 3)
        P3 = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.int64)

        def small(A, b, dirs):
            """the function round the node A (half steps of the level's lattice), component b; dirs: the axes along which it is a vertex. Lattice weights: 1 at the node, -1/4 a half step away (the ratio of the two lattice functions' integrals); then the face-centre
            values are changed so that no net flux crosses a face, and the leaves' own functions meet their other rows"""
            f, face = ({}, [])
            for g in np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], np.int64):
                if any(g[q] != 0 and q not in dirs for q in range(3)):
                    continue
                p = at(A + g)
                m = pos[3 * p + b] if p >= 0 else -1
                nz = int(abs(g).sum())
                if m < 0 or mine[m]:
                    if nz == 0:
                        return None
                    continue
                f[int(m)] = (-0.25) ** nz
                if nz == len(dirs):
                    face.append(int(m))
            cols = np.array(list(f))
            y = np.array(list(f.values()))
            t = np.unique(np.concatenate([sup(q) for q in cols]))
            if not cut[t].any():
                return None
            r = np.concatenate([l.byc[e][l.gmean[l.byc[e]]] for e in t])
            if len(face):
                g = Gr[r][:, face].toarray() / size[face]
                z = np.linalg.lstsq(g, -(Gr[r][:, cols] @ y), rcond=1e-10)[0] / size[face]
                for m, x in zip(face, z):
                    y[list(f).index(m)] += x
            C, Yv = ([cols], [y])
            for e in t:
                if len(own[e]) and len(l.byc[e]) == 4 and l.gmean[l.byc[e]].sum() == 1:
                    C.append(own[e])
                    Yv.append(-qmap(e) @ (Gr[l.byc[e][1:]][:, cols] @ y))
            cols, y = np.concatenate(C), np.concatenate(Yv)
            o = np.argsort(cols)
            cols, y = cols[o], y[o]
            nm = np.linalg.norm(l.D[:, cols] @ y)
            if len(np.unique(cols)) < len(cols) or not nm > 0:
                info['left'] += 1
                return None
            y = y / nm
            r = float(abs(Gr[np.concatenate([l.byc[e] for e in t])][:, cols] @ y).max())
            if r > 1e-9:
                info['left'] += 1
                info.setdefault('dropped', []).append([b, len(dirs)] + np.asarray(A).tolist() + [r])
                return None
            info['rows'] = max(info['rows'], r)
            return cols, y
        nv = 0
        for c in range(3) if len(X) else ():
            a_, b_ = [q for q in range(3) if q != c]
            V = np.unique(np.concatenate([X + i * O[a_] + j * O[b_] for i in (0, 1) for j in (0, 1)]), axis=0)
            for v in V:
                for b in (a_, b_):
                    q = small(2 * v + O[c], b, [3 - b - c])
                    if q is not None:
                        F[(3 - b - c, b) + tuple((2 * v + O[c]).tolist())] = q
        if len(X) and ('v' in s.chains or ('w' in s.chains and len(s.lev) > 1)):
            for v in np.unique(np.concatenate([X + q for q in P3]), axis=0):
                for b in range(3):
                    d = [q for q in range(3) if q != b]
                    q = small(2 * v, b, d)
                    if q is not None:
                        nv += 1
                        info['numbers'] -= len(q[0])
                        for a in d:
                            F[(a, b) + tuple((2 * v).tolist())] = q
        info.update(functions=len(F) - nv, numbers=info['numbers'] + int(sum(len(f[0]) for f in F.values())))
        for (a, b, *v) in list(F):
            st = lambda t: (a, b) + tuple((np.array(v) + 2 * t * O[a]).tolist())
            if st(-1) in F:
                continue
            q = []
            while st(len(q)) in F:
                q.append(F[st(len(q))])
            n = len(q)
            if n < 2:
                continue
            cols = np.unique(np.concatenate([f[0] for f in q]))
            A = np.zeros((len(cols), n))
            for i, f in enumerate(q):
                A[np.searchsorted(cols, f[0]), i] = f[1]
            R = np.linalg.qr((l.D[:, cols] @ A), mode='r')
            info['offband'] = max(info['offband'], float(abs(np.triu(R, 2)).max()) if n > 2 else 0.0)
            info['chains'] += 1
            info['longest'] = max(info['longest'], n)
            info['weakest'] = min(info['weakest'], float(abs(np.diag(R)).min()))
            l.pl.append(cols)
            l.Y.append(sla.solve_triangular(R, A.T, trans='T').T)
            l.E.append((np.zeros(0, np.int64), np.zeros((0, n)), None))
            l.starcells.append(np.zeros(0, np.int64))

    def wide_chains(s, l):
        """chains on the leaf level only, along lattice lines of every level that has leaves, through changes of level. Line: level k, axis a, component b normal to a plane of the lattice of level k, width across: one cell of level k (E: bubble 4u(1-u)) or two cells
        round a lattice vertex (V: (1-u)(1-3u) on both sides). Stations along the line: in each cell of level k the longest intervals that no leaf touching the plane there overruns (so the coarsest leaf across sets them). Station function: (1-t)(1-3t) on the interval on
        each side: 1 at the station, -1/4 half way, no net flux through any face; then face-centre values take out what a curved wall leaves of the net flux, and the leaves' own functions meet their other three rows. A line needs a leaf of level k; a function needs a cut leaf."""
        S, M = (s.S, l.M)
        L = S.L
        pos = np.full(3 * len(M.pts), -1, np.int64)
        pos[l.act] = np.arange(len(l.act))
        lev = np.array([k for k, _ in S.leaf])
        XI = np.array([x for _, x in S.leaf], np.int64)
        cutl = np.array([S.piv[i, 0] < (S.h0 / 2.0 ** k) ** 3 * (1 - 1e-12) for i, (k, x) in enumerate(S.leaf)])
        inv = np.empty(l.nb, np.int64)
        inv[M.of_leaf] = np.arange(len(S.leaf))
        own = [np.zeros(0, np.int64)] * l.nb
        for e, _, j in l.sets:
            own[e] = np.sort(j)
        mine = np.zeros(l.n, bool)
        for j in own:
            mine[j] = True
        size = np.sqrt(np.asarray(l.D.multiply(l.D).sum(0)).ravel())
        Gr = l.G.tocsr()
        Dr = l.D.tocsr()
        o = np.argsort(l.drow, kind='stable')
        dro = np.split(o, np.cumsum(np.bincount(l.drow, minlength=l.nb))[:-1])
        Q = [None] * l.nb
        sup = lambda j: l.Sp.indices[l.Sp.indptr[j]:l.Sp.indptr[j + 1]]

        def qmap(e):
            if Q[e] is None:
                u, r = own[e], l.byc[e][1:]
                A = Dr[dro[e]][:, u].toarray()
                sc = 1 / np.linalg.norm(A, axis=0)
                Rt = np.linalg.qr(A * sc, mode='r')
                W = sla.solve_triangular(Rt, (Gr[r][:, u].toarray() * sc).T, trans='T')
                cw = np.linalg.norm(W, axis=0)
                Qw, Rw = np.linalg.qr(W / cw)
                Q[e] = sc[:, None] * sla.solve_triangular(Rt, Qw @ sla.solve_triangular(Rw, np.diag(1 / cw), trans='T'))
            return Q[e]
        info = dict(level=int(M.K), functions=0, numbers=0, trace=0, chains=0, longest=0, offband=0.0, rows=0.0, left=0, weakest=1.0, lines={})
        s.chinfo = getattr(s, 'chinfo', []) + [info]
        at, kids = {}, {}
        for i in range(len(S.leaf)):
            for q in range(lev[i] + 1):
                kids.setdefault((q,) + tuple((XI[i] >> (lev[i] - q)).tolist()), []).append(i)
        shape = lambda t: (1 - t) * (1 - 3 * t)

        def station(k, a, b, c, z, w, kind, x0, xm, x1):
            """all in half steps of the finest lattice; w: first c coordinate of the line; x0, xm, x1: the station and its neighbours (None at an end)"""
            H = 2 ** (L - k + 1)
            xs = np.arange(xm if x0 is None else x0, (xm if x1 is None else x1) + 1)
            fx = np.array([shape((xm - x) / (xm - x0)) if x < xm else shape((x - xm) / (x1 - xm)) if x > xm else 1.0 for x in xs])
            ys = np.arange(w, w + (H if kind == 'E' else 2 * H) + 1)
            u = (ys - w) / H
            fy = 4 * u * (1 - u) if kind == 'E' else shape(abs(u - 1))
            xs, fx, ys, fy = xs[fx != 0], fx[fx != 0], ys[fy != 0], fy[fy != 0]
            B = np.zeros((len(xs) * len(ys), 3), np.int64)
            B[:, a] = np.repeat(xs, len(ys))
            B[:, c] = np.tile(ys, len(xs))
            B[:, b] = z
            y = np.outer(fx, fy).ravel()
            q = (B[:, 0] * NB + B[:, 1]) * NB + B[:, 2]
            p = np.minimum(np.searchsorted(M.pts, q), len(M.pts) - 1)
            ok = M.pts[p] == q
            m = np.where(ok, pos[3 * p + b], -1)
            ok = m >= 0
            ok[ok] = ~mine[m[ok]]
            cols, y = m[ok], y[ok]
            if not (abs(y) > 0.99).any():
                return None
            t = np.unique(np.concatenate([sup(j) for j in cols]))
            if not cutl[inv[t]].any():
                return None
            v = inv[t]
            hh = 2 ** (L - lev[v] + 1)
            C = XI[v] * hh[:, None] + (hh // 2)[:, None]
            C[:, b] = z
            q = (C[:, 0] * NB + C[:, 1]) * NB + C[:, 2]
            p = np.minimum(np.searchsorted(M.pts, q), len(M.pts) - 1)
            fc = np.unique(pos[3 * p[M.pts[p] == q] + b])
            face = np.flatnonzero(np.isin(cols, fc))
            r = np.concatenate([l.byc[e][l.gmean[l.byc[e]]] for e in t])
            if len(face):
                g = Gr[r][:, cols[face]].toarray() / size[cols[face]]
                y = y.copy()
                y[face] += np.linalg.lstsq(g, -(Gr[r][:, cols] @ y), rcond=1e-10)[0] / size[cols[face]]
            nt = len(cols)
            Cc, Yv = [cols], [y]
            for e in t:
                if len(own[e]) and len(l.byc[e]) == 4:
                    Cc.append(own[e])
                    Yv.append(-qmap(e) @ (Gr[l.byc[e][1:]][:, cols] @ y))
            cols, y = np.concatenate(Cc), np.concatenate(Yv)
            o = np.argsort(cols)
            cols, y = cols[o], y[o]
            nm = np.linalg.norm(l.D[:, cols] @ y)
            if len(np.unique(cols)) < len(cols) or not nm > 0:
                info['left'] += 1
                return None
            y = y / nm
            r = float(abs(Gr[np.concatenate([l.byc[e] for e in t])][:, cols] @ y).max())
            if r > 1e-9:
                info['left'] += 1
                if len(info.setdefault('dropped', [])) < 9999:
                    info['dropped'].append([k, a, b, z, w, kind, x0, xm, x1, r])
                return None
            info['rows'] = max(info['rows'], r)
            info['trace'] += nt
            return cols, y

        def close(q, tag):
            n = len(q)
            if n < 2:
                return
            info['functions'] += n
            info['numbers'] += sum(len(f[0]) for f in q)
            info['lines'][tag] = info['lines'].get(tag, 0) + n
            cols = np.unique(np.concatenate([f[0] for f in q]))
            A = np.zeros((len(cols), n))
            for i, f in enumerate(q):
                A[np.searchsorted(cols, f[0]), i] = f[1]
            R = np.linalg.qr((l.D[:, cols] @ A), mode='r')
            info['offband'] = max(info['offband'], float(abs(np.triu(R, 2)).max()) if n > 2 else 0.0)
            info['chains'] += 1
            info['longest'] = max(info['longest'], n)
            info['weakest'] = min(info['weakest'], float(abs(np.diag(R)).min()))
            l.pl.append(cols)
            l.Y.append(sla.solve_triangular(R, A.T, trans='T').T)
            l.E.append((np.zeros(0, np.int64), np.zeros((0, n)), None))
            l.starcells.append(np.zeros(0, np.int64))
        for k in range(L + 1):
            H = 2 ** (L - k + 1)
            cells = sorted({kk[1:] for kk, v in kids.items() if kk[0] == k and cutl[v].any()})
            for a in range(3):
                for b in range(3):
                    if a == b:
                        continue
                    c = 3 - a - b
                    lines = {}
                    for x in cells:
                        for dz in (0, 1):
                            lines.setdefault(('E', x[b] + dz, x[c]), set()).add(x[a])
                            if any(q in s.chains for q in 'VX'):
                                for dc in (0, 1):
                                    lines.setdefault(('V', x[b] + dz, x[c] + dc), set()).add(x[a])
                    for (kind, zc, wc), A in lines.items():
                        A = sorted(A | {q - 1 for q in A} | {q + 1 for q in A})
                        cross = [(zc - i, wc - j) for i in (0, 1) for j in ((0,) if kind == 'E' else (0, 1))]
                        for run in np.split(np.array(A), np.flatnonzero(np.diff(A) > 1) + 1):
                            iv, has, split = [], False, False
                            for u in run.tolist():
                                v = []
                                for zz, ww in cross:
                                    y = [0, 0, 0]
                                    y[a], y[b], y[c] = u, zz, ww
                                    for i in kids.get((k,) + tuple(y), []):
                                        h = 2 ** (L - lev[i] + 1)
                                        if zc * H in (XI[i, b] * h, (XI[i, b] + 1) * h):
                                            v.append(i)
                                if not v:
                                    iv.append(None)
                                    continue
                                has |= bool((lev[v] == k).any())
                                todo = [(k, u)]
                                while todo:
                                    j, n = todo.pop(0)
                                    g = [i for i in v if XI[i, a] >> (lev[i] - j) == n]
                                    if g and min(lev[g]) > j:
                                        todo = [(j + 1, 2 * n), (j + 1, 2 * n + 1)] + todo
                                        split = True
                                    else:
                                        h = 2 ** (L - j + 1)
                                        iv.append((n * h, (n + 1) * h) if g else None)
                            if not has or (kind == 'V' and 'X' in s.chains and not split):
                                continue
                            q = []
                            iv = [None] + iv + [None]
                            for p, n in zip(iv[:-1], iv[1:]):
                                f = None
                                if p or n:
                                    f = station(k, a, b, c, zc * H, (wc if kind == 'E' else wc - 1) * H, kind, p and p[0], p[1] if p else n[0], n and n[1])
                                if f is None:
                                    close(q, kind + str(k))
                                    q = []
                                else:
                                    q.append(f)
                            close(q, kind + str(k))

    def graph(s, l):
        l.adj = [[] for _ in range(l.G.shape[0])]
        for i, j in l.edge:
            l.adj[i].append(int(j))
            l.adj[j].append(int(i))

    def means(s, l, rows, glue=False):
        w = np.where(l.gmean[rows], np.sqrt(l.vol[rows]), 0.0)
        m = np.flatnonzero(l.gmean[rows])
        if l.adj is None:
            g = np.zeros(len(m), np.int64)
        else:
            at = {int(rows[i]): a for a, i in enumerate(m)}
            g = np.full(len(m), -1)
            n = 0
            cell = l.grow[rows[m]]
            for a in range(len(m)):
                if g[a] >= 0:
                    continue
                g[a] = n
                st = [a]
                while st:
                    b = st.pop()
                    nb = [at[j] for j in l.adj[int(rows[m[b]])] if j in at] + (np.flatnonzero(cell == cell[b]).tolist() if glue else [])
                    for c in nb:
                        if g[c] < 0:
                            g[c] = n
                            st.append(c)
                n += 1
        t = np.zeros((g.max() + 1, len(rows)))
        t[g, m] = w[m]
        return t / np.linalg.norm(t, axis=1)[:, None]

    def cons(s, l, cells):
        rows = np.concatenate([l.byc[e] for e in cells])
        t = s.means(l, rows)
        return (rows, t, np.linalg.svd(t)[2][len(t):])

    def blocks(s, l, Mc, par, kids):
        """the blocks of the next coarser level: (number, level, index, tag, blocks of this level in each)"""
        K = l.M.K
        if s.shift:
            go = l.bk == K
            key = np.column_stack([l.bk + 64, l.bI, l.bt])
            key[go] = np.column_stack([np.full(go.sum(), K - 1 + 64), (l.bI[go] + 1) >> 1, np.ones(go.sum(), np.int64)])
            u, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.ravel()
            o = np.argsort(inv, kind='stable')
            return (len(u), u[:, 0] - 64, u[:, 1:4], u[:, 4], np.split(o, np.cumsum(np.bincount(inv, minlength=len(u)))[:-1]))
        if s.home is not None:
            par = par.copy()
            at = {(int(k),) + tuple(x): i for i, (k, x) in enumerate(zip(Mc.k, Mc.I.tolist()))}
            for i in np.flatnonzero((l.M.k == K) & l.M.true):
                f = s.leafat.get((K,) + tuple(l.M.I[i].tolist()))
                if f is None or s.home[f] is None:
                    continue
                H = np.array(s.home[f])
                j = None
                for q in range(K - 1, min(K - 2, -1), -1):
                    j = at.get((q,) + tuple((H >> (K - q)).tolist()))
                    if j is not None:
                        break
                assert j is not None
                s.moved += int(j != par[i])
                par[i] = j
            kids = [np.flatnonzero(par == c) for c in range(Mc.nc)]
        return (Mc.nc, Mc.k, Mc.I, np.zeros(Mc.nc, np.int64), kids)

    def merge(s, l, tol):
        Mc = Mesh(s.S, l.M.K - 1)
        E, par = interp(l.M, Mc)
        E = sp.kron(E, sp.identity(3)).tocsr()[l.act]
        kids = [np.flatnonzero(par == c) for c in range(Mc.nc)]
        if s.box:
            E = s.boxed(l, E, Mc, kids)
        nb, bk, bI, bt, kids = s.blocks(l, Mc, par, kids)
        merged = np.array([not (len(k) == 1 and l.bk[k[0]] == bk[c]) for c, k in enumerate(kids)])
        r, c, v = ([], [], [])
        inf = []
        l.badT = []
        l.svT = []
        l.Tcells = []
        r, c, v, r2, c2, v2 = ([np.zeros(0, t)] for t in (int, int, float, int, int, float))
        l.kids = kids
        g_r, g_c, g_v = ([], [], [])
        grow, gmean = ([], [])
        ng = 0
        vol = []
        new = np.full(l.G.shape[0], -1)
        ownc = np.zeros(nb, np.int64)
        dup = np.zeros(nb, np.int64)
        setsc = s.colsets(Mc, np.arange(3 * len(Mc.pts))) if s.box and s.home is None and not s.shift else []
        for e, c_, j_ in setsc:
            ownc[e] = len(j_)
        for e in range(nb):
            if sum(len(l.byc[k]) for k in kids[e]) == 0:
                continue
            if not merged[e]:
                dup[e] = l.dup[kids[e][0]]
                rows = l.byc[kids[e][0]]
                new[rows] = np.arange(ng, ng + len(rows))
                vol += list(l.vol[rows])
                g_r += list(range(ng, ng + len(rows)))
                g_c += list(rows)
                g_v += [1.0] * len(rows)
                grow += [e] * len(rows)
                gmean += list(l.gmean[rows])
                ng += len(rows)
                continue
            rows, t, Q = s.cons(l, kids[e])
            nt = len(t)
            ij = np.argwhere(t)
            g_r += list(ng + ij[:, 0])
            g_c += list(rows[ij[:, 1]])
            g_v += list(t[ij[:, 0], ij[:, 1]])
            new[rows[ij[:, 1]]] = ng + ij[:, 0]
            vol += [l.vol[rows[x > 0]].sum() for x in t]
            grow += [e] * nt
            gmean += [True] * nt
            ng += nt
            if nt > 1:
                s.splits.append([int(l.M.K), nt - 1, len(s.means(l, rows, True)) - 1, len(kids[e])])
            if ownc[e]:
                dup[e] = max(0, ownc[e] - (len(s.inside(l, kids[e])) - int(l.dup[kids[e]].sum()) - len(rows) + nt))
            if len(rows) == nt:
                continue
            cols = s.inside(l, kids[e])
            if len(cols) == 0:
                inf.append([0, 0, 0, len(rows), 0, 1, 0, 1])
                l.badT.append((e, len(rows) - nt, 0))
                continue
            _, T, X, i, sv = local(l.D, l.G, cols, rows, Q, tol, True, int(l.dup[kids[e]].sum()))
            inf.append(i)
            l.svT.append(sv)
            l.Tcells.append(e)
            if i[4] < len(rows) - nt:
                l.badT.append((e, len(rows) - nt, i[4]))
            a, b = np.meshgrid(cols, rows, indexing='ij')
            r.append(a.ravel())
            c.append(b.ravel())
            v.append(T.ravel())
            a, b = np.meshgrid(X[0], rows, indexing='ij')
            r2.append(a.ravel())
            c2.append(b.ravel())
            v2.append(X[2].ravel())
        l.Tt = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (l.n, l.G.shape[0]))
        l.TE = sp.csr_matrix((np.concatenate(v2), (np.concatenate(r2), np.concatenate(c2))), (l.D.shape[0], l.G.shape[0]))
        l.R = sp.csr_matrix((g_v, (g_r, g_c)), (ng, l.G.shape[0]))
        s.info['T%d' % l.M.K] = np.array(inf)
        GE = l.G.tocsr() @ E
        P = (E - l.Tt @ GE).tocsc()
        Gc = (l.R @ (l.G @ P)).tocsc()
        DP = (l.D @ E - l.TE @ GE).tocsr()
        z = np.flatnonzero(np.asarray(abs(DP).sum(0)).ravel() > 0)
        P = P[:, z]
        Gc = Gc[:, z]
        DP = DP[:, z].tocsr()
        n = Level()
        n.M = Mc
        n.act = z
        n.nb, n.bk, n.bI, n.bt = (nb, bk, bI, bt)
        up = np.full(l.nb, -1, np.int64)
        for e_, k_ in enumerate(kids):
            up[k_] = e_
        n.lb = up[l.lb]
        n.dup = dup
        n.sets = s.colsets(Mc, z) if s.box else None
        l.P = P.tocsr()
        l.Pt = P.T.tocsr()
        dr, dc, dv, drow = ([], [], [], [])
        nr = 0
        q_r, q_c, q_v = ([], [], [])
        rows_of = [np.flatnonzero(l.drow == e) for e in range(l.nb)]
        for e in range(nb):
            if len(kids[e]) == 0:
                continue
            rr = np.concatenate([rows_of[k] for k in kids[e]])
            X = DP[rr]
            q = np.unique(X.indices)
            if len(q) == 0:
                continue
            X = X[:, q].toarray()
            Qc, X = np.linalg.qr(X) if X.shape[0] > len(q) else (np.eye(X.shape[0]), X)
            if KEEP:
                a, b = np.nonzero(Qc)
                q_r.append(rr[a])
                q_c.append(nr + b)
                q_v.append(Qc[a, b])
            a, b = np.nonzero(X)
            dr.append(nr + a)
            dc.append(q[b])
            dv.append(X[a, b])
            drow.append(np.full(X.shape[0], e))
            nr += X.shape[0]
        n.D = sp.csc_matrix((np.concatenate(dv), (np.concatenate(dr), np.concatenate(dc))), (nr, len(z)))
        l.C = sp.csr_matrix((np.concatenate(q_v), (np.concatenate(q_r), np.concatenate(q_c))), (l.D.shape[0], nr)) if KEEP else sp.csr_matrix((l.D.shape[0], nr))
        l.Ct = l.C.T.tocsr()
        n.drow = np.concatenate(drow)
        n.G = Gc
        n.grow = np.array(grow)
        n.gmean = np.array(gmean)
        n.vol = np.array(vol)
        n.adj = None
        s.lev.append(n)
        if l.adj is not None:
            q = new[l.edge]
            assert (q >= 0).all()
            q = np.unique(np.sort(q[q[:, 0] != q[:, 1]], 1), axis=0)
            n.edge = q
            s.graph(n)
        l.TE = l.TE if KEEP else l.TE[:0]

    def last(s, l, tol):
        rows, t, Q = s.cons(l, np.arange(l.nb))
        Y, T, X, i, sv = local(l.D, l.G, np.arange(l.n), rows, Q, tol, True, int(l.dup.sum()))
        l.pl = [np.arange(l.n)]
        l.Y = [Y]
        l.T0 = T[:, np.argsort(rows)]
        l.TE0 = np.zeros((l.D.shape[0], len(rows)))
        l.TE0[X[0]] = X[2][:, np.argsort(rows)]
        l.t0 = t
        l.sv = sv
        s.info['last%d' % l.M.K] = np.array([i])
        l.E = [X if KEEP else (np.zeros(0, np.int64), np.zeros((0, Y.shape[1])), None)]
        l.pack = pack(l.pl, l.Y, l.E)
        s.nlast = len(t)
        l.badT = [] if i[4] == len(rows) - len(t) else [(0, len(rows) - len(t), i[4])]
        l.rows0 = rows

    def out(s, x):
        u = np.empty_like(x)
        u[s.perm] = x
        return u

    def tree(s, g, skip=None, y=True):
        r = np.asarray(g, float)[s.rowb]
        w = []
        for i, l in enumerate(s.lev[:-1]):
            rr = r
            if skip and skip[0] == i:
                rr = r.copy()
                rr[np.isin(l.grow, l.kids[l.Tcells[skip[1]]])] = 0
            x = l.Tt @ rr
            w.append((x, l.TE @ rr if y else 0.0))
            r = l.R @ (r - l.G @ x)
        x = s.lev[-1].T0 @ r
        z = s.lev[-1].TE0 @ r if y else None
        for l, (a, b) in zip(s.lev[:-1][::-1], w[::-1]):
            x = l.P @ x + a
            z = l.C @ z + b if y else None
        return (s.out(x), s.outD(z) if y else None)

    def outD(s, y):
        z = np.empty_like(y)
        z[s.rowd] = y
        return z

    def treeT(s, f):
        x = np.asarray(f, float)[s.perm]
        rs = []
        for l in s.lev[:-1]:
            rs.append(l.Tt.T @ x)
            x = l.Pt @ x
        p = s.lev[-1].T0.T @ x
        for l, y in zip(s.lev[:-1][::-1], rs[::-1]):
            p = l.R.T @ p
            p = p - l.Tt.T @ (l.G.T @ p) + y
        q = np.empty_like(p)
        q[s.rowb] = p
        return q

    def cycle(s, b, coarse=True, want_x=True):
        one = b.ndim == 1
        x, y = s._c(np.ascontiguousarray((b[:, None] if one else b)[s.rowd], float), 0, coarse, want_x)
        y = s.outD(y)
        x = s.out(x) if want_x else x
        return (x[:, 0] if want_x else None, y[:, 0]) if one else (x, y)

    def _c(s, b, i, coarse, wx):
        l = s.lev[i]
        x = np.zeros((l.n if wx else 0, b.shape[1]))
        y = np.zeros_like(b)
        sweep(*l.pack, b, x, y, False, wx)
        if i == len(s.lev) - 1:
            return (x, y)
        if coarse:
            xc, yc = s._c(np.ascontiguousarray(l.Ct @ (b - y)), i + 1, True, wx)
            y = np.ascontiguousarray(y + l.C @ yc)
            if wx:
                x = np.ascontiguousarray(x + l.P @ xc)
        sweep(*l.pack, b, x, y, True, wx)
        return (x, y)

    def half(s, e, coarse=True):
        l0 = s.lev
        e = np.ascontiguousarray(e[s.rowd])
        keep = []
        for i, l in enumerate(l0 if coarse else l0[:1]):
            y = np.zeros_like(e)
            sweep(*l.pack, e, np.zeros((0, e.shape[1])), y, False, False)
            e = e - y
            if i < len(l0) - 1 and coarse:
                c = np.ascontiguousarray(l.Ct @ e)
                keep.append(e - l.C @ c)
                e = c
        for l, k in zip(l0[:-1][::-1], keep[::-1]):
            e = k + l.C @ e
        return s.outD(e)

    def stored(s):
        return dict(patch=int(sum((l.pack[3].size for l in s.lev))), rowblock=int(sum((sum((X[1].size for X in l.E)) for l in s.lev))), P=int(sum((l.P.nnz for l in s.lev[:-1]))), tree=int(sum((l.Tt.nnz for l in s.lev[:-1]))))

def pack(pl, Ys, Es):
    pp = np.cumsum([0] + [len(p) for p in pl]).astype(np.int64)
    rp = np.cumsum([0] + [len(X[0]) for X in Es]).astype(np.int64)
    q = np.array([Y.shape[1] for Y in Ys], np.int64)
    cat = lambda L: np.concatenate([np.ascontiguousarray(a).ravel() for a in L])
    return (pp, cat(pl).astype(np.int64), np.cumsum([0] + [Y.size for Y in Ys]).astype(np.int64), cat(Ys), rp, cat([X[0] for X in Es]).astype(np.int64), np.cumsum([0] + [X[1].size for X in Es]).astype(np.int64), cat([X[1] for X in Es]), q)

@njit(cache=False, fastmath=True)
def sweep(pp, pi, yp, yv, rp, ri, ep, ev, qq, b, x, y, rev, wx):
    m = b.shape[1]
    npat = len(qq)
    for a in range(npat):
        p = npat - 1 - a if rev else a
        q = qq[p]
        nr = rp[p + 1] - rp[p]
        n = pp[p + 1] - pp[p]
        E = ev[ep[p]:ep[p + 1]].reshape(nr, q)
        d = np.empty((nr, m))
        for i in range(nr):
            j = ri[rp[p] + i]
            for t in range(m):
                d[i, t] = b[j, t] - y[j, t]
        c = E.T @ d
        d = E @ c
        for i in range(nr):
            j = ri[rp[p] + i]
            for t in range(m):
                y[j, t] += d[i, t]
        if wx:
            z = yv[yp[p]:yp[p + 1]].reshape(n, q) @ c
            for i in range(n):
                j = pi[pp[p] + i]
                for t in range(m):
                    x[j, t] += z[i, t]

@njit(cache=False)
def sweepc(ip, ix, dv, pp, pi, yp, yv, qq, b, x, y, rev):
    m = b.shape[1]
    npat = len(qq)
    for a in range(npat):
        p = npat - 1 - a if rev else a
        q = qq[p]
        n = pp[p + 1] - pp[p]
        r = np.empty((n, m))
        Y = yv[yp[p]:yp[p + 1]].reshape(n, q)
        for i in range(n):
            j = pi[pp[p] + i]
            for t in range(m):
                r[i, t] = b[j, t]
            for k in range(ip[j], ip[j + 1]):
                d = dv[k]
                row = ix[k]
                for t in range(m):
                    r[i, t] -= d * y[row, t]
        z = Y @ (Y.T @ r)
        for i in range(n):
            j = pi[pp[p] + i]
            for t in range(m):
                x[j, t] += z[i, t]
            for k in range(ip[j], ip[j + 1]):
                d = dv[k]
                row = ix[k]
                for t in range(m):
                    y[row, t] += d * z[i, t]

def _cc(M, b, i):
    l = M.lev[i]
    x = np.zeros_like(b)
    y = np.zeros((l.D.shape[0], b.shape[1]))
    k = l.pack
    if not hasattr(l, 'ix'):
        l.D.sort_indices()
        l.ix = (l.D.indptr.astype(np.int64), l.D.indices.astype(np.int64), l.D.data)
        l.Dt = l.D.T
    sweepc(*l.ix, k[0], k[1], k[2], k[3], k[8], b, x, y, False)
    if i == len(M.lev) - 1:
        return x
    x += l.P @ _cc(M, np.ascontiguousarray(l.Pt @ (b - l.Dt @ y)), i + 1)
    y = np.ascontiguousarray(l.D @ x)
    sweepc(*l.ix, k[0], k[1], k[2], k[3], k[8], b, x, y, True)
    return x

def cyclec(M, r):
    one = r.ndim == 1
    x = M.out(_cc(M, np.ascontiguousarray((r[:, None] if one else r)[M.perm], float), 0))
    return x[:, 0] if one else x

def homes(S):
    """for each leaf the lattice index (own level) of the cell across its largest wet face, None for a whole leaf. Equal areas: the face with more of the wall's weight."""
    from bx import face_quad
    from fd import phis
    gx, gw = gauss(8)
    P, W = np.empty((60000, 3)), np.empty(60000)
    e1, e2 = np.empty(3), np.empty(3)
    at = {(k,) + tuple(map(int, x)): i for i, (k, x) in enumerate(S.leaf)}
    fine = set()
    for k, x in S.leaf:
        for q in range(k):
            fine.add((q,) + tuple(int(c) >> k - q for c in x))
    out = []
    for i, (k, x) in enumerate(S.leaf):
        hh = S.h0 / 2.0 ** k
        if S.piv[i, 0] > hh ** 3 * (1 - 1e-12):
            out.append(None)
            continue
        best = None
        z = S.org + hh * np.array(x)
        for a in range(3):
            for sd in (0, 1):
                y = np.array(x, np.int64)
                y[a] += 1 if sd else -1
                if not ((k,) + tuple(y.tolist()) in fine or any((q,) + tuple((y >> k - q).tolist()) in at for q in range(k, -1, -1))):
                    continue
                n = face_quad(a, z[a] + (hh if sd else 0.0), z[(a + 1) % 3], z[(a + 2) % 3], hh, S.C, S.R, 0, gx, gw, P, W)
                if n <= 0 or W[:n].sum() <= 0:
                    continue
                w = 0.0
                for j in range(n):
                    p1, _, p2, _ = phis(P[j], S.C, S.R, 0, e1, e2)
                    w += W[j] / (1 + S.lk[0] * (p1 + p2))
                t = (round(W[:n].sum() / hh ** 2, 9), w, tuple(y.tolist()))
                if best is None or t[:2] > best[:2]:
                    best = t
        out.append(best[2] if best else None)
    return out

def _prep(l):
    if not hasattr(l, 'ix'):
        l.D.sort_indices()
        l.ix = (l.D.indptr.astype(np.int64), l.D.indices.astype(np.int64), l.D.data)
        l.Dt = l.D.T

def cycle2(M, N, r):
    """two trees in turn (M's coarse part, N's, M's again) between one pair of leaf sweeps; symmetric"""
    l = M.lev[0]
    b = np.ascontiguousarray(r[M.perm], float)
    _prep(l)
    x = np.zeros_like(b)
    y = np.zeros((l.D.shape[0], b.shape[1]))
    k = l.pack
    sweepc(*l.ix, k[0], k[1], k[2], k[3], k[8], b, x, y, False)
    for T in (M, N, M):
        t = T.lev[0]
        x += t.P @ _cc(T, np.ascontiguousarray(t.Pt @ (b - l.Dt @ y)), 1)
        y = np.ascontiguousarray(l.D @ x)
    sweepc(*l.ix, k[0], k[1], k[2], k[3], k[8], b, x, y, True)
    return M.out(x)
