"""Maps T: (flows of the wet parts, moment data) -> unknowns, with rows met, and their exact transposes. Dimension free.
A part's flow runs from leaf ends[e, 0] to leaf ends[e, 1]; W its signed incidence; the volume rows are W (F u - psi) = 0."""
import heapq
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as sl


class Failed(Exception):
    pass


def forest(ends, cap, nl):
    """spanning forest of largest capacity (a sort only). parent leaf, part to the parent, depth, set"""
    adj = [[] for _ in range(nl)]
    up = list(range(nl))

    def root(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    for e in np.argsort(-cap, kind='stable'):
        a, b = ends[e]
        ra, rb = root(a), root(b)
        if ra != rb:
            up[ra] = rb
            adj[a].append((b, e)), adj[b].append((a, e))
    pa, pe, dep, st = -np.ones(nl, int), -np.ones(nl, int), np.zeros(nl, int), -np.ones(nl, int)
    for r in range(nl):
        if st[r] >= 0:
            continue
        st[r], q = r, [r]
        for i in q:
            for j, e in adj[i]:
                if st[j] < 0:
                    st[j], pa[j], pe[j], dep[j] = r, i, e, dep[i] + 1
                    q.append(j)
    return pa, pe, dep, st


def cuts(ends, cap, nl):
    """Z: a row a forest part t: which parts cross the cut of t and in which sense (1 for t itself). Also the set of each leaf"""
    pa, pe, dep, st = forest(ends, cap, nl)
    r, c, v = [], [], []
    for e, (a, b) in enumerate(ends):
        i, j = a, b                                                 # the flow a -> b runs along the forest: up from a, down to b
        while i != j:
            if dep[i] >= dep[j]:
                t = pe[i]
                r.append(t), c.append(e), v.append(1.0 if ends[t, 0] == i else -1.0)
                i = pa[i]
            else:
                t = pe[j]
                r.append(t), c.append(e), v.append(1.0 if ends[t, 1] == j else -1.0)
                j = pa[j]
    m = len(ends)
    Z = sp.csr_matrix((v, (r, c)), (m, m))
    tr = np.sort(pe[pe >= 0])
    return Z, tr, st


def carriers(F, FT, di):
    """one carrier a part: least sum of c^2 / di with flux 1 through its part and 0 through every other part it touches"""
    m = F.shape[0]
    I, J, X = [], [], []
    for e in range(m):
        ne = F.indices[F.indptr[e]:F.indptr[e + 1]]
        ps = np.unique(np.concatenate([FT.indices[FT.indptr[k]:FT.indptr[k + 1]] for k in ne]))
        cand = np.unique(np.concatenate([F.indices[F.indptr[p]:F.indptr[p + 1]] for p in ps]))
        inps = set(ps.tolist())
        cand = np.array([k for k in cand if inps.issuperset(FT.indices[FT.indptr[k]:FT.indptr[k + 1]].tolist())])
        A = F[ps][:, cand].toarray() * np.sqrt(di[cand])
        s = np.linalg.norm(A, axis=1)
        Q, R = np.linalg.qr((A / s[:, None]).T)
        d = np.zeros(len(ps))
        w = int(np.nonzero(ps == e)[0][0])
        d[w] = 1 / s[w]
        if len(cand) < len(ps) or not abs(np.diag(R)).min() > 0:
            raise Failed('no carrier of its own for part %d' % e)
        x = np.sqrt(di[cand]) * (Q @ sla.solve_triangular(R, d, trans='T'))
        I.append(cand), J.append(np.full(len(cand), e)), X.append(x)
    return sp.csr_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(J))), (F.shape[1], m))


def local_carriers(sy, w, cap, tr):
    """one carrier a forest part t: least sum of c^2 / w over the functions that live in the leaves met by the functions of t, with net flows of a unit
    through t in every leaf. Rows taken a cut of the small forest, so a weak part beside t keeps its digits. No size chosen."""
    F, FT, m, nl = sy.F, sy.FT, sy.m, sy.nl
    r = np.repeat(np.arange(nl), [len(c) for c in sy.cols])
    c = np.concatenate(sy.cols)
    on = w[c] > 0
    S = sp.csr_matrix((np.ones(on.sum(), np.int32), (r[on], c[on])), (nl, sy.n))
    ST = S.T.tocsr()
    ST.sort_indices()
    nsup = np.diff(ST.indptr)
    lab = -np.ones(nl, int)
    I, J, X = [], [], []
    for q, t in enumerate(tr):
        ne = F.indices[F.indptr[t]:F.indptr[t + 1]]
        lv = np.unique(np.concatenate([ST.indices[ST.indptr[k]:ST.indptr[k + 1]] for k in ne]))
        u, k = np.unique(np.concatenate([S.indices[S.indptr[l]:S.indptr[l + 1]] for l in lv]), return_counts=True)
        cand = u[k == nsup[u]]
        cand = cand[np.diff(FT.indptr)[cand] > 0]
        ps = np.unique(np.concatenate([FT.indices[FT.indptr[k]:FT.indptr[k + 1]] for k in cand]))
        lab[lv] = np.arange(len(lv))
        e = lab[sy.ends[ps]]
        lab[lv] = -1
        Z, tl, _ = cuts(e, cap[ps], len(lv))
        Z = Z[tl]
        A = (Z @ F[ps][:, cand]).toarray() * np.sqrt(w[cand])
        s = np.linalg.norm(A, axis=1)
        Q, R = np.linalg.qr((A / s[:, None]).T)
        d = Z[:, [int(np.nonzero(ps == t)[0][0])]].toarray().ravel() / s
        if len(cand) < len(tl) or not abs(np.diag(R)).min() > 0:
            raise Failed('no carrier for part %d' % t)
        I.append(cand), J.append(np.full(len(cand), t)), X.append(np.sqrt(w[cand]) * (Q @ sla.solve_triangular(R, d, trans='T')))
    return sp.csr_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(J))), (sy.n, m))


class Elim:
    """weighted graph, node by node, every number a sum, product or quotient of positive ones"""

    def __init__(s, ends, w, nl, st):
        nb = [dict() for _ in range(nl)]
        for (a, b), x in zip(ends, w):
            nb[a][b] = nb[a].get(b, 0.0) + x
            nb[b][a] = nb[a][b]
        s.nl, s.steps = nl, []
        h = [(len(q), i) for i, q in enumerate(nb)]
        heapq.heapify(h)
        gone = np.zeros(nl, bool)
        s.fill = 0
        while h:
            d, k = heapq.heappop(h)
            if gone[k] or d != len(nb[k]):
                continue
            gone[k] = True
            if not nb[k]:
                continue                                            # last of its set
            js = list(nb[k])
            x = np.array([nb[k][j] for j in js])
            t = x.sum()
            s.steps.append((k, np.array(js), x / t, t))
            s.fill += len(js) + 1
            for q, j in enumerate(js):
                o = nb[j]
                del o[k]
                y = x[q] / t * x
                for i, z in zip(js, y):
                    if i != j:
                        o[i] = o.get(i, 0.0) + z
            for j in js:
                for i in js:                                        # the two copies are the same number
                    if i < j:
                        nb[i][j] = nb[j][i]
                heapq.heappush(h, (len(nb[j]), j))

    def solve(s, g):
        g, lam = g.copy(), np.zeros_like(g)
        for k, js, f, t in s.steps:
            g[js] += np.multiply.outer(f, g[k])
        for k, js, f, t in reversed(s.steps):
            lam[k] = g[k] / t + f @ lam[js]
        return lam


def own_part(sy):
    """least-energy combination of a leaf's own functions for its moment rows"""
    I, J, X = [], [], []
    nm = sy.nr - 1
    for i, (c, D) in enumerate(zip(sy.cols, sy.D)):
        q = np.nonzero(sy.own[c])[0]
        co = c[q]
        A = D[:, q]
        k = 1 / np.linalg.norm(A, axis=0)
        U, sv, Vt = np.linalg.svd(A * k, full_matrices=False)
        R = sy.Bm[nm * i:nm * i + nm][:, co].toarray()
        Y = (Vt @ (R * k).T) / sv[:, None]
        n = np.linalg.norm(Y, axis=0)
        a, b = np.linalg.qr(Y / n)
        Q = (Vt.T @ (a @ sla.solve_triangular(b, np.diag(1 / n), trans='T') / sv[:, None])) * k[:, None]
        I.append(np.repeat(co, nm)), J.append(np.tile(np.arange(nm * i, nm * i + nm), len(co))), X.append(Q.ravel())
    return sp.csr_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(J))), (sy.n, nm * sy.nl))


class Map:
    """kind: cell, cut, tree (local carriers), iso (a carrier of its own for each part), flow, flowp"""

    def __init__(s, sy, kind, Q=None):
        s.sy, s.kind = sy, kind
        s.Q = own_part(sy) if Q is None else Q
        s.QT = s.Q.T.tocsr()
        s.w = np.where(sy.own, 0.0, sy.di)
        Fw = (sy.F @ sp.diags(s.w)).tocsr()
        s.cap = np.asarray(Fw.multiply(sy.F).sum(1)).ravel()
        s.info = {}
        nl = sy.nl
        if kind == 'cell':
            B0 = sy.B0
            S = (B0 @ sp.diags(s.w) @ B0.T).tocsr()
            _, s.set = sp.csgraph.connected_components(sp.csr_matrix((np.ones(sy.m), (sy.ends[:, 0], sy.ends[:, 1])), (nl, nl)), directed=False)
            dg = S.diagonal()
            an = [np.nonzero(s.set == k)[0][np.argmax(dg[s.set == k])] for k in range(s.set.max() + 1)]
            s.keep = np.setdiff1d(np.arange(nl), an)
            s.q = 1 / np.sqrt(dg[s.keep])
            s._chol(sp.diags(s.q) @ S[s.keep][:, s.keep] @ sp.diags(s.q))
            s.B0T = B0.T.tocsr()
        elif kind == 'cut':
            Z, tr, st = cuts(sy.ends, s.cap, nl)
            s.Z = Z[tr]
            ZF = (s.Z @ sy.F).tocsr()
            S = (ZF @ sp.diags(s.w) @ ZF.T).tocsr()
            s.q = 1 / np.sqrt(S.diagonal())
            s._chol(sp.diags(s.q) @ S @ sp.diags(s.q))
            s.ZT = s.Z.T.tocsr()
        elif kind == 'tree':
            Z, tr, st = cuts(sy.ends, s.cap, nl)
            s.C = local_carriers(sy, s.w, s.cap, tr)
            s.CT = s.C.T.tocsr()
            s.Z, s.ZT = Z, Z.T.tocsr()
            s.info.update(path=float(Z.nnz / sy.m), zbytes=int(5 * Z.nnz), cbytes=int(12 * s.C.nnz))
        else:
            s.C = carriers(sy.F, sy.FT, s.w)
            s.CT = s.C.T.tocsr()
            s.cw = 1 / np.asarray(s.C.multiply(s.C).multiply(1 / np.where(sy.di > 0, sy.di, 1)[:, None]).sum(0)).ravel()
            Z, tr, st = cuts(sy.ends, s.cw, nl)
            s.Z, s.ZT = Z, Z.T.tocsr()
            s.info.update(path=float(Z.nnz / sy.m), zbytes=int(5 * Z.nnz), cbytes=int(12 * s.C.nnz))
            if kind != 'iso':
                s.el = Elim(sy.ends, s.cw, nl, st)
                s.info.update(fill=s.el.fill, elbytes=12 * s.el.fill)

    def _chol(s, S):
        S = S.tocsc()
        if S.shape[0] < 3000:
            try:
                L = np.linalg.cholesky(S.toarray())
            except np.linalg.LinAlgError as x:
                raise Failed(str(x))
            s.sol = lambda g: sla.cho_solve((L, True), g)
            s.info.update(pivot=float(np.diag(L).min()**2), fill=int((abs(L) > 0).sum()))
        else:
            lu = sl.splu(S, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
            if not (lu.U.diagonal() > 0).all():
                raise Failed('pivot')
            s.sol = lu.solve
            s.info.update(pivot=float(lu.U.diagonal().min()), fill=int(lu.L.nnz))

    @staticmethod
    def capacity(sy):
        w = np.where(sy.own, 0.0, sy.di)
        return np.asarray((sy.F @ sp.diags(w)).multiply(sy.F).sum(1)).ravel()

    # flows -> functions with these net flows
    def v(s, psi):
        sy = s.sy
        if s.kind == 'cell':
            lam = np.zeros((sy.nl, psi.shape[1]))
            lam[s.keep] = s.q[:, None] * s.sol(s.q[:, None] * psi[s.keep])
            return s.w[:, None] * (s.B0T @ lam)
        if s.kind == 'cut':
            return s.w[:, None] * (sy.FT @ (s.ZT @ (s.q[:, None] * s.sol(s.q[:, None] * (s.Z @ psi)))))
        y = np.zeros_like(psi)
        if s.kind not in ('tree', 'iso'):
            lam = s.el.solve(sy.W @ psi)
            y = s.cw[:, None] * (lam[sy.ends[:, 0]] - lam[sy.ends[:, 1]])
        if s.kind == 'flowp':
            return s.C @ y
        return s.C @ (y + s.Z @ (psi - y))

    # its transpose: functional -> one jump a part (for cell: one number a leaf)
    def vt(s, f):
        sy = s.sy
        if s.kind == 'cell':
            p = np.zeros((sy.nl, f.shape[1]))
            p[s.keep] = s.q[:, None] * s.sol(s.q[:, None] * (sy.B0 @ (s.w[:, None] * f))[s.keep])
            return p
        if s.kind == 'cut':
            return s.ZT @ (s.q[:, None] * s.sol(s.q[:, None] * (s.Z @ (sy.F @ (s.w[:, None] * f)))))
        c = s.CT @ f
        t = np.zeros_like(c)
        if s.kind != 'flowp':
            t = s.ZT @ c
            c = c - t
        if s.kind not in ('tree', 'iso'):
            lam = s.el.solve(sy.W @ (s.cw[:, None] * c))
            t = t + lam[sy.ends[:, 0]] - lam[sy.ends[:, 1]]
        return t

    def data(s, psi):
        return s.sy.W @ psi if s.kind == 'cell' else psi

    def seen(s, u):
        return s.sy.B0 @ u if s.kind == 'cell' else s.sy.F @ u

    def seenT(s, t):
        return s.B0T @ t if s.kind == 'cell' else s.sy.FT @ t

    def T(s, g, gm):
        u = s.v(g)
        return u + s.Q @ (gm - s.sy.Bm @ u)

    def meet(s, g, gm, passes=2):
        u = s.T(g, gm)
        for _ in range(passes - 1):
            u = u + s.T(g - s.seen(u), gm - s.sy.Bm @ u)
        return u

    def back(s, z, passes=1):
        for _ in range(passes):
            z = z - s.T(s.seen(z), s.sy.Bm @ z)
        return z

    def rest(s, r, passes=2):
        """r less its part in the rows"""
        for _ in range(passes):
            pm = s.QT @ r
            r1 = r - s.sy.BmT @ pm
            r = r1 - s.seenT(s.vt(r1))
        return r


def cg(sy, sv, mp, f, psi, gm, limit=60, stop=1e-9, ref=None, backs=1, more=0):
    """one load at a time; f, psi, gm with one column. more: steps taken beyond the stop"""
    nr = np.linalg.norm
    g = mp.data(psi)
    U = mp.meet(g, gm)
    q = dq = None
    H = []
    end = None
    for k in range(limit + 1):
        DU = sy.A @ U
        rr = mp.rest(f - sy.AT @ DU)
        e = max(float(nr(DU)), 1e-300)
        d = mp.T(g - mp.seen(U), gm - sy.Bm @ U)
        Z = mp.back(sv.cycle(rr), backs)
        h = dict(neg=bool((rr * Z).sum() < 0), res=float(nr(np.sqrt(sy.di)[:, None] * rr)) / e, est=float(np.sqrt(max((rr * Z).sum(), 0.0))) / e, rows=float(nr(sy.A @ d)) / e, energy=e)
        if ref is not None:
            h['err'] = float(nr(DU - ref) / nr(ref))
        H.append(h)
        if np.isnan(h['est']):
            break
        if end is None and h['est'] < stop:
            end = k
        if k == limit or end is not None and k >= end + more:
            break
        DZ = sy.A @ Z
        if q is not None:
            for _ in range(2):
                a = float((dq * DZ).sum())
                Z, DZ = Z - q * a, DZ - dq * a
        n = nr(DZ)
        q, dq = Z / n, DZ / n
        U = U + q * float((q * rr).sum())
    return U, H, end


def asym(sy, sv, mp, seed=4, backs=1):
    """difference of <a, M b> and <M a, b>, M with the rows taken out on both sides, over the root of <a, M a><b, M b>"""
    r = np.random.default_rng(seed).standard_normal((sy.n, 4)) * np.sqrt(sy.diag)[:, None]
    P = mp.rest(r)
    M = mp.back(sv.cycle(P), backs)
    G = P.T @ M
    d = np.sqrt(np.abs(np.diag(G)))
    return float((abs(G - G.T) / d[:, None] / d).max())
