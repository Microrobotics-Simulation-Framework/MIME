"""thin.py: LSlots (lean.py) with two additions at each merge, for walls just off a plane of the lattice.
1. extra coarse functions, chosen by one small eigenproblem at every entity (vertex, edge, face) between merged cells (Pick);
2. every coarse function that reaches into two or more merged cells, less its energy projection on the fields inside one merged cell.
What is new against the earlier form of this idea: no coarse function is ever ASSUMED to carry no net flux. All of them, chosen ones too, go through the merge's own restoring of the rows, twice, and their rows on the coarser level are computed; the net fluxes that steer the choice are sums of volume rows over the connected parts of a star, counted on the graph, without a rank.
A wrong choice can therefore cost steps, never a row."""
import numpy as np
import scipy.sparse as sp
from levels import complement, KCUT
from lean import LSlots, WLevel, Lazy, again
import wslots

CUT = 1e-10
BROKEN = 1e-2                                                       # a combination of functions of unit energy is rounding, not a field, if mending the finer rows it was built to hold would take more energy than this
LOG = []


class TLevel(WLevel):
    """WLevel that knows, for each cell, what its functions still carry of the finer rows they were made to hold (miss: zero but for rounding).
    Functions can be exactly dependent on a thin or cut cell; the energy of such a combination is rounding only and grows like 1 over the thickness. A cut at a fixed part of the largest energy (1e-12) keeps it once it is over that, and
    scales it to unit energy: a field that breaks rows by order one. Here such a combination is known by the energy it would take to mend the rows it breaks (miss: rows broken over the strength they were met with)"""

    def basis(s, C, cs):
        A, parts = s.root(C, cs)
        n = len(C)
        if len(A) < n:
            A = np.concatenate([A, np.zeros((n - len(A), n))])
        c = np.linalg.norm(A, axis=0)
        c = np.where(c > 0, 1 / np.where(c > 0, c, 1), 0)
        _, sa, Vt = np.linalg.svd(np.linalg.qr(A * c, mode='r'))
        k = sa > 1e-14 * sa[0]
        F, cut, smin = c[:, None] * (Vt[k].T / sa[k]), int((~k).sum()), float(sa[k][-1] / sa[0])
        N = []
        for i, lc, pc in parts:
            if len(s.miss[i]): z = np.zeros((len(s.miss[i]), n)); z[:, pc] = s.miss[i][:, lc]; N.append(z)
        if N:
            _, t, W = np.linalg.svd(np.concatenate(N) @ F)
            j = np.zeros(F.shape[1], bool)
            j[:len(t)] = t > BROKEN
            LOG.extend((s.K, float(x)) for x in t if x > 1e-6)
            if j.any(): F, cut = F @ W[~j].T, cut + int(j.sum())
        return F, parts, dict(n=n, cut=cut, smin=smin, sdrop=float(sa[~k][0] / sa[0]) if (~k).any() else 0.0)

    def local(s, C, cs, rows, Q, restore=False):
        assert not restore
        g = np.zeros((len(rows), len(C)))
        s.pos[C] = np.arange(len(C))
        for i, r in enumerate(rows):
            a, b = s.G.indptr[r], s.G.indptr[r + 1]
            p = s.pos[s.G.indices[a:b]]
            ok = p >= 0
            g[i, p[ok]] = s.G.data[a:b][ok]
        s.pos[C] = -1
        F, parts, info = s.basis(C, cs)
        info['rk'] = 0
        if len(Q) == 0:
            return F, None, parts, info
        _, sv, Vm = np.linalg.svd((Q @ g) @ F)
        rk = int((sv > wslots.CARRY * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0
        info.update(rk=rk, svmin=float(sv[rk - 1] / sv[0]) if rk else 0.0)
        return F @ Vm[rk:].T, None, parts, info


def svd(A, full=False):
    return np.linalg.svd(A, full_matrices=full)


def basis(D, N):
    """energy-orthonormal combinations of the columns of D (those without energy left out) and their images"""
    if D.shape[1] == 0: return np.zeros((0, 0)), np.zeros((D.shape[0], 0))
    c = np.linalg.norm(D, axis=0); c = np.where(c > 0, 1 / np.where(c > 0, c, 1), 0)
    U, s, V = svd(D * c); k = s > 1e-14 * s[0]
    F, U = c[:, None] * (V[k].T / s[k]), U[:, k]
    if len(N):                                           # rounding, not fields: as TLevel.basis
        _, t, W = svd(N @ F, True); j = np.zeros(F.shape[1], bool); j[:len(t)] = t > BROKEN
        if j.any(): K = W[~j].T; F, U = F @ K, U @ K
    return F, U


def comps(n, edges):
    p = list(range(n))
    def find(i):
        while p[i] != i: i = p[i]
        return i
    for i, j in edges: p[find(i)] = find(j)
    return np.array([find(i) for i in range(n)], int)


class Pick:
    """z: v on a class, less what earlier classes put there; c: the coarse functions first met there, net fluxes first, then least energy; T y: the least-energy field in the star, in its rows, that equals y = z - E c on the class.
    Directions with energy of T y over tau times v's energy on the star, v in the star's rows: T y is taken."""

    def __init__(s, l, E, up, merged, stars, tau):
        s.l, s.E, s.tau, s.cache = l, E.tocsr(), tau, {}; Ec = E.tocsc(); n = l.n
        Sc = l.S.tocsc(); Sc.sort_indices(); s.Sc, s.Sr = Sc, l.S.tocsr(); s.pat = [Sc.indices[Sc.indptr[j]:Sc.indptr[j + 1]] for j in range(n)]
        cl = {}
        for j in range(n):
            t = tuple(np.unique(up[s.pat[j]]).tolist())
            if len(t) > 1: cl.setdefault(t, []).append(j)
        at = {}
        for i, q in enumerate(stars):
            for e in q: at.setdefault(int(e), []).append(i)
        s.done, s.used, s.into, s.maps = np.zeros(n, bool), np.zeros(E.shape[1], bool), [[] for _ in range(n)], []
        s.out, s.info, s.edge = [], [], {}
        for i, j in l.edges: s.edge.setdefault(int(l_row(l, i)), set()).add(int(l_row(l, j))), s.edge.setdefault(int(l_row(l, j)), set()).add(int(l_row(l, i)))
        for t in sorted(cl, key=lambda t: (-len(t), t)):
            J = np.array(cl[t])
            if not merged[list(t)].any():
                s.done[J] = True; s.used[np.unique(s.E[J].indices)] = True; continue
            U = np.unique(np.concatenate([s.pat[j] for j in J])); c = [i for i in at.get(int(U[0]), []) if np.isin(U, stars[i]).all()]
            s.one(t, J, np.array(stars[min(c, key=lambda i: len(stars[i]))]) if c else U, Ec)

    def root(s, c):
        if c not in s.cache:
            if len(s.cache) > 24: s.cache.pop(next(iter(s.cache)))
            s.cache[c] = s.l.D[c]
        return s.cache[c]

    def one(s, t, J, w, Ec):
        l = s.l; T = np.unique(np.concatenate([l.cols[c] for c in w])); ws = set(w.tolist())
        cnt = np.zeros(len(T), int); blk = []
        for c in w:
            p = np.searchsorted(T, l.cols[c]); cnt[p] += 1; A = np.zeros((len(s.root(int(c))), len(T))); A[:, p] = s.root(int(c)); blk.append(A)
        NT = [np.zeros((len(l.miss[c]), len(T))) for c in w]
        for z, c in zip(NT, w): z[:, np.searchsorted(T, l.cols[c])] = l.miss[c]
        NT = np.concatenate(NT)
        DT = np.concatenate(blk); del blk
        DT = np.linalg.qr(DT, mode='r') if len(DT) > len(T) else DT
        rows = [r for c in w for r in l.crow[c]]; GT = np.zeros((len(rows), len(T)))
        for i, r in enumerate(rows): a, b = l.G.indptr[r], l.G.indptr[r + 1]; GT[i, np.searchsorted(T, l.G.indices[a:b])] = l.G.data[a:b]
        F = T[cnt == l.nsup[T]]; low = F[~s.done[F] & ~np.isin(F, J)]; iJ, il = np.searchsorted(T, J), np.searchsorted(T, low)
        # net fluxes: parts of the star joined by the lower functions; the class adds a flux only where it joins two of them
        num = {int(c): i for i, c in enumerate(w)}
        def joined(fs):
            o = set()
            for f in fs:
                p = [int(c) for c in s.pat[f]]
                for a in p:
                    for b in s.edge.get(a, ()):
                        if b > a and b in p: o.add((num[a], num[b]))
            return o
        el = joined(low); k1 = comps(len(w), el); k2 = comps(len(w), el | joined(J)); cell = [i for i, c in enumerate(w) for _ in l.crow[c]]; tc = []; keep = []
        for g in np.unique(k2):
            q = np.unique(k1[k2 == g])
            for m, h in enumerate(q):
                v = np.array([np.sqrt(l.wt[r]) if l.mean[r] and k1[cell[i]] == h else 0. for i, r in enumerate(rows)]); z = np.linalg.norm(v)
                if z > 0: tc.append(v / z); keep.append(m < len(q) - 1)
        tc = np.array(tc).reshape(len(tc), len(rows)); Fz = tc[np.array(keep, bool)] @ GT[:, iJ] if len(tc) else np.zeros((0, len(J)))
        DJ = DT[:, iJ]; dJ = np.linalg.norm(DJ, axis=0); dJ = 1 / np.where(dJ > 0, dJ, 1); Fz = Fz * 1.; z = np.linalg.norm(Fz * dJ, axis=1); Fz = Fz[z > 0] / z[z > 0][:, None]
        # least-energy completion on the lower functions, in the star's other rows
        Qc = complement(tc) if len(tc) else np.eye(len(rows)); B, U = basis(DT[:, il], NT[:, il]); M = Qc @ GT[:, il] @ B; gJ = Qc @ GT[:, iJ]
        if M.size:
            a, sv, W = svd(M, True); r = int((sv > CUT * sv[0]).sum()) if sv[0] > 0 else 0
        else: a, sv, W, r = np.eye(len(M)), np.zeros(0), np.eye(B.shape[1]), 0
        X0 = -(W[:r].T / sv[:r]) @ (a[:, :r].T @ gJ) if r else np.zeros((B.shape[1], len(J)))
        H = DJ + U @ X0; K = W[r:].T
        if K.shape[1]:
            UK = U @ K
            for _ in range(2): x = UK.T @ H; H = H - UK @ x; X0 = X0 - K @ x
        Tm = np.vstack([np.eye(len(J)), B @ X0]); Fo = np.concatenate([J, low])
        # coarse functions first met here
        Cs = np.unique(s.E[J].indices); Cs = Cs[~s.used[Cs]]; s.used[Cs] = True; Es = s.E[J][:, Cs].toarray(); nx = 0
        if len(Fz):
            FE = Fz @ Es; big = max(np.linalg.norm(abs(Fz) @ abs(Es)), 1e-300); u, q, _ = svd(FE); u = u[:, q > 1e-8 * big]
            _, q, b = svd((Fz - u @ (u.T @ Fz)) * dJ); nx = int((q > 1e-8).sum())
            if nx: Ex = dJ[:, None] * b[:nx].T; Es = np.hstack([Es, Ex]); s.out.append((J, Ex))
        Mc = np.zeros((Es.shape[1], len(J)))
        if Es.shape[1]:
            N = np.eye(Es.shape[1])
            if len(Fz): FE = Fz @ Es; big = max(np.linalg.norm(abs(Fz) @ abs(Es)), 1e-300); u, q, v = svd(FE, True); k = int((q > 1e-8 * big).sum()); Mc = (v[:k].T / q[:k]) @ (u[:, :k].T @ Fz); N = v[k:].T
            if N.shape[1]: HE = H @ Es @ N; Mc = Mc + N @ np.linalg.lstsq(HE, H - H @ (Es @ Mc), rcond=1e-12)[0]
        # z as a map of v on the star's functions
        Z = np.zeros((len(J), len(T))); Z[np.arange(len(J)), iJ] = 1
        for a in sorted(set(a for j in J for a in s.into[j])):
            m = s.maps[a]; q = np.searchsorted(T, m['T']); q[q == len(T)] = 0; ok = T[q] == m['T']; q = q[ok]; pos = {int(f): i for i, f in enumerate(m['F'])}
            Z[:, q] -= s.E[J][:, m['C']].toarray() @ m['c'][:, ok]; ii = [i for i, j in enumerate(J) if int(j) in pos]
            if ii: Z[np.ix_(ii, q)] -= m['P'][[pos[int(J[i])] for i in ii]] @ m['y'][:, ok]
        c = Mc @ Z; Y = Z - Es @ c
        B2, _ = basis(DT, NT); M = GT @ B2; rn = np.linalg.norm(M, axis=1); _, sv, W = svd(M / np.where(rn > 0, rn, 1)[:, None], True); r = int((sv > CUT * sv[0]).sum()); YK = Y @ (B2 @ W[r:].T)
        _, sg, v = svd(np.linalg.qr(H, mode='r') @ YK); k = int((sg**2 > s.tau).sum()) if s.tau is not None else 0
        nz = np.abs(np.vstack([c[:len(Cs)], Y])).max(0) > 0; s.maps.append(dict(T=T[nz], C=Cs, c=c[:len(Cs)][:, nz], y=Y[:, nz], P=Tm, F=Fo)); s.done[J] = True
        for f in set(Fo.tolist()) | set(Ec[:, Cs].indices.tolist() if len(Cs) else []):
            if not s.done[f]: s.into[f].append(len(s.maps) - 1)
        if k: X = Tm @ (YK @ (v[:k].T / sg[:k])); s.out.append((Fo, X))
        s.info.append((len(t), len(J), len(T), k, nx, float(sg[0]**2) if len(sg) else 0.))

    def columns(s):
        m, r, c, v = 0, [], [], []
        for F, X in s.out: k = X.shape[1]; r.append(np.repeat(F, k)); c.append(np.tile(np.arange(m, m + k), len(F))); v.append(X.ravel()); m += k
        return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (s.l.n, m)) if m else None


def l_row(l, r):
    if getattr(l, 'cell_of', None) is None: l.cell_of = {q: c for c, rows in enumerate(l.crow) for q in rows}
    return l.cell_of[r]


class TSlots(LSlots):
    """tau None: no choice; proj: the projection. Both off: LSlots"""

    def __init__(s, dc, tau=4., proj=True, **k):
        s.tau, s.proj, s.picks = tau, proj, []
        super().__init__(dc, **k)

    def patches(s, l, v):
        if not hasattr(l, 'miss'):
            l.__class__, l.miss = TLevel, [np.zeros((0, len(c))) for c in l.cols]
        super().patches(l, v)
        num = {i: c for c, i in enumerate(l.ids)}; s.stars = [tuple(num[i] for i in cs.tolist()) for _, cs, _ in v.patches]

    def wider(s, f, ch, cells, E3):
        """the transfer of the coarse functions with the chosen ones behind; what each merged cell projects"""
        if f.n > E3.shape[0]: E3 = sp.vstack([E3, sp.csr_matrix((f.n - E3.shape[0], E3.shape[1]))]).tocsr()
        up = np.empty(len(f.cells), int); merged = np.array([f.cells[c[0]] != cells[e] for e, c in enumerate(ch)])
        for e, c in enumerate(ch): up[c] = e
        if s.tau is not None:
            p = Pick(f, E3, up, merged, s.stars, s.tau); X = p.columns(); s.picks.append(dict(K=f.K, n=f.n, nc=E3.shape[1], new=0 if X is None else X.shape[1], flux=sum(i[4] for i in p.info), top=max([i[5] for i in p.info] + [0]), work=sum(i[2]**3 for i in p.info)))
            if X is not None: E3 = sp.hstack([E3, X]).tocsr()
        E3.sort_indices(); s.many = None
        if s.proj:
            a = sp.csr_matrix((np.ones(len(up)), (up, np.arange(len(up)))), (len(ch), len(up))) @ f.S; b = E3.copy(); b.data[:] = 1; s.many = np.asarray(((a @ b) > 0).sum(0)).ravel() > 1
        return E3

    # LSlots.merge (lean.py) with the lines marked by wider, Yk and many
    def merge(s, f, plan, v):
        """wslots.Slots.merge, one coarse cell at a time: the transfer's rows of a cell's inside functions, its root and its rows are made, stored and let go. What the loop does not use (tree blocks, row blocks) is not made"""
        K, Kc, (cells, ch, E) = f.K, f.K - 1, plan
        st = dict(K=K, to=Kc, merged=0, closing=0, short=0, case_b=0, case_c1=0, least_row_sv=1.0)
        E3 = sp.kron(E, sp.identity(3), format='csr')
        E = plan = None
        E3 = s.wider(f, ch, cells, E3)
        # functions passed on: the fine function's row is a single 1, and no merged cell keeps it inside. They keep their slot.
        tree = {e: f.inside(c) for e, c in enumerate(ch) if f.cells[c[0]] != cells[e]}
        nr, mean, wt, crow, rowof, rslot, inner = 0, [], [], [], np.full(f.G.shape[0], -1), [], np.zeros(f.n, bool)
        close = {}
        for e, C in tree.items():
            close[e] = f.closing([r for i in ch[e] for r in f.crow[i]])
            if len(C) and close[e][0].shape[1] > len(close[e][0]):
                inner[C] = True
            else:
                tree[e] = None
        one = np.nonzero((np.diff(E3.indptr) == 1) & ~inner)[0]
        one = one[E3.data[E3.indptr[one]] == 1.0]
        cj, first = np.unique(E3.indices[E3.indptr[one]], return_index=True)
        fj = one[first]
        to = np.full(f.n, -1)
        to[fj] = cj
        # every column becomes a function of the coarser level (checked below); the slots are known before the cells
        slot = np.full(E3.shape[1], -1)
        slot[cj] = f.slot[fj]
        newc = np.nonzero(slot < 0)[0]
        slot[newc] = np.arange(s.ns, s.ns + len(newc))
        v.N = np.array([s.ns, s.ns + len(newc)], np.int32)
        s.ns += len(newc)
        cols, used, pos = [], np.zeros(E3.shape[1], bool), np.full(f.n, -1)
        miss = []
        ids, v.M, seen, live, new_rows = [], [], np.zeros(f.n, bool), s.live, []
        for e, c in enumerate(ch):
            rows = [r for i in c for r in f.crow[i]]
            C = T = Yk = None
            if e not in tree:                                       # not merged: its rows go on as they are
                crow.append(list(range(nr, nr + len(rows))))
                for r in rows:
                    rowof[r] = nr
                    mean.append(f.mean[r]), wt.append(f.wt[r]), rslot.append(f.rslot[r])
                    nr += 1
                R = sp.identity(len(rows), format='csr')
                q = to[f.cols[c[0]]]
                if (q >= 0).all() or s.stale:                       # (stale: a control only)
                    for i in np.nonzero(q < 0)[0]:                  # the control: taken for the coarse function it most resembles
                        x = E3[f.cols[c[0]][i]]
                        q[i] = x.indices[abs(x.data).argmax()]
                        s.changed += 1
                    cols.append(q), ids.append(f.ids[c[0]]), miss.append(f.miss[c[0]])
                    used[q] = True
                    Ge = f.G[rows]
                    if s.stale:                                     # (its rows in the same wrong names)
                        pos[f.cols[c[0]]] = q
                        new_rows.append(sp.csr_matrix((Ge.data, pos[Ge.indices], Ge.indptr), (len(rows), E3.shape[1])))
                        assert (new_rows[-1].indices >= 0).all()
                        pos[f.cols[c[0]]] = -1
                        continue
                    new_rows.append(R @ Ge @ E3)
                    continue
                s.changed += 1                                      # its shared functions have a wider box on the coarser mesh: the cell is stored again
            else:
                C, (t, sets) = tree[e], close.pop(e)
                nt, m = len(t), len(rows)
                st['merged'] += 1
                st['closing'] += nt
                left, rk = np.zeros((0, m)), 0
                if m > nt:
                    left = Q = complement(t)
                    if C is not None:
                        T, left, Yk, mend, info = meet(f, C, c, rows, Q)
                        rk = info['rk']
                        s.gap(info, 'merge %d' % f.K)
                        st['least_row_sv'] = min(st['least_row_sv'], info.get('svmin', 1))
                    st['short'] += rk < m - nt
                new = np.arange(s.nr, s.nr + nt, dtype=np.int32)
                s.nr += nt
                crow.append(list(range(nr, nr + nt)))
                RI, RJ, RV = [], [], []
                for i in range(nt):
                    for j, r in enumerate(rows):
                        if t[i, j]:
                            RI.append(i), RJ.append(j), RV.append(t[i, j])
                            rowof[r] = nr
                    mean.append(True), wt.append(sum(f.wt[r] for r in sets[i])), rslot.append(new[i])
                    nr += 1
                n1 = nt
                for x in (left if not s.lose else ()):              # rows handed on
                    crow[-1].append(nr)
                    for j in range(m):
                        if x[j]:
                            RI.append(n1), RJ.append(j), RV.append(x[j])
                    mean.append(False), wt.append(0.0), rslot.append(s.nr)
                    s.nr += 1
                    s.handed += 1
                    nr += 1
                    n1 += 1
                R = sp.csr_matrix((RV, (RI, RJ)), (n1, m))
            # the transfer's rows of all functions of the cell
            fn = np.unique(np.concatenate([f.cols[i] for i in c]))
            Ge = f.G[rows]
            P = E3[fn]
            if T is not None:
                X = np.zeros((len(fn), len(rows)))
                X[np.searchsorted(fn, C)] = T
                P = (P - sp.csr_matrix(X) @ (Ge @ E3)).tocsr()
                P.eliminate_zeros()
                if s.many is not None and Yk.shape[1]:              # less the projection on the merged cell's own fields; then the rows once more
                    q = np.unique(P.indices)
                    q = q[s.many[q]]
                    at, Pq = np.searchsorted(fn, C), P[:, q].toarray()
                    A, DY = [], []
                    for i in c:
                        D, k = f.D[i], np.searchsorted(fn, f.cols[i])
                        A.append(D @ Pq[k])
                        Z = np.zeros((len(fn), Yk.shape[1]))
                        Z[at] = Yk
                        DY.append(D @ Z[k])
                    A, DY = np.concatenate(A), np.concatenate(DY)
                    x = DY.T @ A
                    x += DY.T @ (A - DY @ x)
                    X[:] = 0
                    dP = np.zeros_like(Pq)
                    dP[at] = -Yk @ x
                    Gl = sp.csr_matrix((Ge.data, np.searchsorted(fn, Ge.indices), Ge.indptr), (len(rows), len(fn)))
                    dP[at] -= T @ (Gl @ (Pq + dP))
                    dP = sp.csr_matrix(dP)
                    P = (P + sp.csr_matrix((dP.data, q[dP.indices], dP.indptr), P.shape)).tocsr()
                    del A, DY, Pq, dP, Z
                del X
            pos[fn] = np.arange(len(fn))
            sub = [P[pos[f.cols[i]]] for i in c]
            q = np.unique(np.concatenate([x.indices for x in sub]))
            A = np.concatenate([f.D[i] @ x[:, q].toarray() for i, x in zip(c, sub)])
            N = [f.miss[i] @ x[:, q].toarray() for i, x in zip(c, sub) if len(f.miss[i])]
            if T is not None:                                       # the rows met here, as the finished coarse functions still carry them
                N.append(mend @ np.asarray((sp.csr_matrix((Ge.data, pos[Ge.indices], Ge.indptr), (len(rows), len(fn))) @ P[:, q]).todense()))
            N = np.concatenate(N) if N else np.zeros((0, len(q)))
            N = np.linalg.qr(N, mode='r') if len(N) > len(q) else N
            del sub, T
            if e in tree and len(A) > len(q):
                A = np.linalg.qr(A, mode='r')
            ok = np.abs(A).max(0) > 0
            q = q[ok]
            o = s.put(A[:, ok], slot[q])
            del A
            cols.append(q[o]), ids.append(len(s.roots) - 1), miss.append(N[:, ok][:, o])
            used[q] = True
            assert s.stale or (pos[Ge.indices] >= 0).all(), 'a row reaches out of its cell'
            Ge = sp.csr_matrix((Ge.data, pos[Ge.indices], Ge.indptr), (len(rows), len(fn)))
            new_rows.append(R @ Ge @ P)
            if C is not None:
                seen[C] = True
                v.M.append((ids[-1], s.store(f.slot[C].astype(np.int32)), s.store(np.asfortranarray(P[pos[C]][:, cols[e]].toarray()))))
            pos[fn] = -1
            for i in c:                                             # read again only where a patch touches the cell
                if f.ids[i] >= s.nl and f.ids[i] not in live:
                    s.roots[f.ids[i]] = None
        st['dropped'] = int((~used).sum())
        assert used.all() or s.stale, 'a function lost on the way'
        nc = E3.shape[1]
        G = sp.vstack(new_rows, format='csr')
        del new_rows
        rest = np.nonzero((to < 0) & ~seen)[0]
        p = E3[rest]
        del E3
        q = np.unique(p.indices)
        v.A2, v.J2, v.P2 = f.slot[rest].astype(np.int32), slot[q].astype(np.int32), p[:, q].tocsr()
        F = [s.cols[i] for i in v.T] + [v.A2] + [m[1] for m in v.M]
        v.F = np.unique(np.concatenate(F)).astype(np.int32)
        edges = {(min(rowof[i], rowof[j]), max(rowof[i], rowof[j])) for i, j in f.edges}
        edges = sorted((int(i), int(j)) for i, j in edges if i != j)
        l = TLevel(Kc, cells, cols, Lazy(s.roots, ids), crow, G, np.array(mean), np.array(wt), edges, nc)
        l.ids, l.slot, l.rslot = ids, slot.astype(np.int32), np.array(rslot, np.int32)
        l.miss = miss
        st.update(n_fine=f.n, n_coarse=l.n, new_slots=len(newc), cells=len(cells))
        s.stats.append(st)
        return l


def meet(l, C, cs, rows, Q):
    """WLevel.meet, with the fields that carry none of the rows met (energy-orthonormal)"""
    g = np.zeros((len(rows), len(C)))
    l.pos[C] = np.arange(len(C))
    for i, r in enumerate(rows):
        a, b = l.G.indptr[r], l.G.indptr[r + 1]
        p = l.pos[l.G.indices[a:b]]
        ok = p >= 0
        g[i, p[ok]] = l.G.data[a:b][ok]
    l.pos[C] = -1
    F, _, info = l.basis(C, cs)
    U, sv, Vm = np.linalg.svd((Q @ g) @ F)
    rk = int((sv > wslots.CARRY * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0
    info['rk'], info['svmin'] = rk, float(sv[rk - 1] / sv[0]) if rk else 0.0
    return F @ (Vm[:rk].T / sv[:rk]) @ (U[:, :rk].T @ Q), U[:, rk:].T @ Q, F @ Vm[rk:].T, U[:, :rk].T @ Q / sv[:rk, None], info
