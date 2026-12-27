"""The same solver with every function, cell, root, row block and transfer stored once.
A cell keeps one packed root and one list of function slots; a level keeps only its patches, the cells they touch and its merged cells.
Built level by level beside the unchanged files (disc.py, levels.py), which are imported and not altered."""
import numpy as np
import scipy.sparse as sp
from scipy.linalg.lapack import dtpttr, dtrttp
from levels import Level, Mesh, transfer, complement, leaf_level


class Trap:
    """upper trapezoid m x n (m <= n): packed triangle, then the rectangle, one array."""
    __slots__ = ('m', 'n', 'a')

    def __init__(s, R):
        s.m, s.n = R.shape
        tri = dtrttp(np.asfortranarray(R[:, :s.m]), uplo='U')[0] if s.m else np.zeros(0)
        s.a = np.concatenate([tri, R[:, s.m:].ravel(order='F')])

    def full(s):
        k = s.m * (s.m + 1) // 2
        out = np.zeros((s.m, s.n), order='F')
        if s.m:
            out[:, :s.m] = np.triu(dtpttr(s.m, s.a[:k], uplo='U')[0])
        if s.n > s.m:
            out[:, s.m:] = s.a[k:].reshape(s.m, s.n - s.m, order='F')
        return out


class Full:
    """the kernel functions as the unchanged code keeps them (dense)."""
    __slots__ = ('a',)

    def __init__(s, Y):
        s.a = Y.copy()

    def apply(s, r):
        return s.a @ (s.a.T @ r)


class Prod:
    """the symmetric product Y Y', packed."""
    __slots__ = ('n', 'a')

    def __init__(s, Y):
        s.n = len(Y)
        s.a = dtrttp(np.asfortranarray(Y @ Y.T), uplo='U')[0]

    def apply(s, r):
        W = np.triu(dtpttr(s.n, s.a, uplo='U')[0])
        return W @ r + W.T @ r - W.diagonal()[:, None] * r


class Echelon(Trap):
    """Y turned by an orthogonal matrix into a lower trapezoid: Y Y' = R'R, R upper trapezoid of the QR of Y'."""
    __slots__ = ()

    def __init__(s, Y):
        super().__init__(np.linalg.qr(Y.T, mode='r'))

    def apply(s, r):
        R = s.full()
        return R.T @ (R @ r)


class EchelonLong(Echelon):
    """the same factor, its QR (Householder) done in long doubles and rounded once at the end."""
    __slots__ = ()

    def __init__(s, Y):
        A = np.array(Y.T, np.longdouble, order='F')
        m = len(A)
        for k in range(m):
            v = A[k:, k].copy()
            a = np.sqrt((v * v).sum())
            if a == 0:
                continue
            a = -a if v[0] > 0 else a
            v[0] -= a
            b = (v * v).sum()
            if b > 0:
                A[k:, k + 1:] -= np.multiply.outer(v * (2 / b), (v[:, None] * A[k:, k + 1:]).sum(0))
            A[k, k], A[k + 1:, k] = a, 0
        Trap.__init__(s, A.astype(float))


FORM = dict(echelon=Echelon, product=Prod, full=Full, long=EchelonLong)


def pack(D, same=False):
    """root -> (packed root, order of its columns, was it refactored). No number changes if the columns can be ordered to a triangle."""
    m, n = D.shape
    if m <= n:
        nz = D != 0
        last = np.where(nz.any(0), m - 1 - nz[::-1].argmax(0), -1)
        o = np.argsort(last, kind='stable')
        if (last[o] <= np.arange(n)).all():
            return Trap(D[:, o]), o, 0
    if same:
        return Dense(D), np.arange(n), 1
    return Trap(np.linalg.qr(D, mode='r')), np.arange(n), 1


class Dense:
    """a root kept as it is (only for the check in long doubles, where no stored number may change)."""
    __slots__ = ('m', 'n', 'a')

    def __init__(s, D):
        s.m, s.n, s.a = D.shape[0], D.shape[1], D.copy()

    def full(s):
        return s.a


class Lazy:
    """the roots of a level's cells, unpacked when asked for."""

    def __init__(s, cells, ids):
        s.cells, s.ids = cells, ids

    def __getitem__(s, i):
        return s.cells[s.ids[i]].full()


class SetLevel(Level):
    """levels.Level during the set-up, its roots read from the one store."""

    def __init__(s, K, cells, cols, D, crow, G, mean, wt, edges, n):
        s.K, s.cells, s.cols, s.D, s.crow, s.G, s.mean, s.wt, s.n, s.edges = K, cells, cols, D, crow, G, mean, wt, n, edges
        s.adj = {}
        for i, j in edges:
            s.adj.setdefault(i, set()).add(j)
            s.adj.setdefault(j, set()).add(i)
        r = np.repeat(np.arange(len(cells)), [len(c) for c in cols])
        s.S = sp.csr_matrix((np.ones(len(r), np.int32), (r, np.concatenate(cols))), (len(cells), n))
        s.nsup = np.asarray(s.S.sum(0)).ravel()
        s.pos = np.full(n, -1)


class Visit:
    """what one level keeps: touched cells T, the slots F of their functions, patches (slots, cells, kernel functions), new slots N,
    merged cells M: (cell id, fine slots C, block P[C, functions of the cell], restoring block, fine rows, closing sums, new rows), the few other rows of P."""
    __slots__ = ('K', 'T', 'F', 'patches', 'N', 'M', 'A2', 'J2', 'P2')


class Slots:
    def __init__(s, dc, form='echelon', log=lambda *a: None, same=False):
        s.same, s.maps = same, []
        s.form, s.stats, s.keep_dc = FORM[form], [], dc
        s.refactored = s.merged_cells = 0
        l = leaf_level(dc)
        s.n, s.nl = l.n, len(l.cells)
        s.D0, s.F, s.G, s.one = dc.D0, dc.F, dc.G, dc.one
        s.roots, s.cols, s.rowid, s.rowblk = [], [], [], []
        cols = []
        for i in range(s.nl):
            o = s.put(dc.D[i], dc.cols[i])
            cols.append(dc.cols[i][o])
            s.rowid.append(np.arange(4 * i, 4 * i + 4, dtype=np.int32))
            s.rowblk.append(np.asfortranarray(dc.B[i][:, o]))
            dc.D[i] = dc.B[i] = None
        ids = list(range(s.nl))
        l = SetLevel(l.K, l.cells, cols, Lazy(s.roots, ids), l.crow, l.G, l.mean, l.wt, l.edges, l.n)
        l.ids, l.slot, l.rslot = ids, np.arange(l.n, dtype=np.int32), np.arange(4 * s.nl, dtype=np.int32)
        s.ns, s.nr = l.n, 4 * s.nl
        s.lv = []
        mesh = Mesh(dc, l.cells, dc.keys)
        dc.keys = None
        if same:
            s.maps.append((l.slot, l.ids))
        while l.K > dc.kmin:
            v = Visit()
            v.K = l.K
            s.patches(l, v)
            l, mesh = s.merge(l, mesh, v)
            s.lv.append(v)
            log(s.stats[-2], s.stats[-1])
        t, sets = l.closing(range(l.G.shape[0]))
        Y, T0, _, info = l.local(np.arange(l.n), range(len(l.cells)), list(range(l.G.shape[0])), complement(t), True)
        s.last_slots, s.last_rows, s.last, s.T0 = l.slot, l.rslot, s.form(Y), T0
        info.update(sets=len(sets), nk=Y.shape[1])
        s.last_info = info
        for i in l.ids:                                            # the last level is solved whole: its roots are not read again
            s.roots[i] = s.rowblk[i] = None
        dc.cf = dc.boxes = dc.wet = dc.leafid = dc.cols = dc.D = dc.B = dc.edges = None
        s.keep_dc = None
        s.pos, s.mark = np.full(s.ns, -1, np.int32), np.full(s.ns, -1, np.int32)
        s.leaf_off = np.cumsum([0] + [s.roots[i].m for i in range(s.nl)])
        s.skip = None

    # ---- set-up ----
    def put(s, D, slots):
        R, o, new = pack(D, s.same)
        s.refactored += new
        s.roots.append(R)
        s.cols.append(np.asarray(slots)[o].astype(np.int32))
        return o

    def patches(s, l, v):
        Sc = l.S.tocsc()
        Sc.sort_indices()
        sup = {tuple(Sc.indices[Sc.indptr[j]:Sc.indptr[j + 1]].tolist()) for j in range(l.n)}
        kept, by = [], {}
        for q in sorted(sup, key=lambda t: (-len(t), t)):
            fs = frozenset(q)
            if any(fs <= o for o in by.get(q[0], ())):
                continue
            kept.append(q)
            for c in q:
                by.setdefault(c, []).append(fs)
        if l.K > 0:
            kept = [q for q in kept if any(l.cells[c][0] == l.K for c in q)]
        v.patches, st = [], dict(K=l.K, cells=len(l.cells), n=l.n, empty=0, biggest=0, cutmax=0, smallest_kept=1.0, Y_numbers=0)
        touched = set()
        for q in sorted(kept):
            C = l.inside(q)
            rows = [r for c in q for r in l.crow[c]]
            Y, _, _, info = l.local(C, q, rows, complement(l.closing(rows)[0]))
            st['cutmax'], st['smallest_kept'], st['biggest'] = max(st['cutmax'], info['cut']), min(st['smallest_kept'], info['smin']), max(st['biggest'], len(C))
            if Y.shape[1] == 0:
                st['empty'] += 1
                continue
            touched.update(q)
            st['Y_numbers'] += Y.size
            v.patches.append((l.slot[C], np.array([l.ids[c] for c in q], np.int32), s.form(Y)))
        st['patches'], st['touched'] = len(v.patches), len(touched)
        tl = sorted(touched)
        v.T = np.array([l.ids[c] for c in tl], np.int32)
        s.stats.append(st)

    def merge(s, f, fm, v):
        """levels.Solver.merge, with unmerged cells passed on by reference."""
        dc, K, Kc = s.keep_dc, f.K, f.K - 1
        par = {}
        for i, (k, I) in enumerate(f.cells):
            q = (k, I) if k <= Kc else (Kc, tuple(a >> (k - Kc) for a in I))
            par.setdefault(q, []).append(i)
        cells = sorted(par)
        ch = [par[q] for q in cells]
        cm = Mesh(dc, cells)
        st = dict(K=K, to=Kc, merged=0, closing=0, short=0, case_b=0, case_c1=0, least_row_sv=1.0)
        E3 = sp.kron(transfer(dc, fm, cm, ch, st), sp.identity(3), format='csr')
        TI, TJ, TV, RI, RJ, RV = [], [], [], [], [], []
        nr, mean, wt, crow, rowof, rslot, tree = 0, [], [], [], np.full(f.G.shape[0], -1), [], {}
        for e, c in enumerate(ch):
            rows = [r for i in c for r in f.crow[i]]
            if f.cells[c[0]] == cells[e]:
                crow.append(list(range(nr, nr + len(rows))))
                for r in rows:
                    RI.append(nr), RJ.append(r), RV.append(1.0)
                    rowof[r] = nr
                    mean.append(f.mean[r]), wt.append(f.wt[r]), rslot.append(f.rslot[r])
                    nr += 1
                continue
            st['merged'] += 1
            t, sets = f.closing(rows)
            nt = len(t)
            st['closing'] += nt
            C = T = None
            if len(rows) > nt:
                C, rk = f.inside(c), 0
                if len(C):
                    _, T, _, info = f.local(C, c, rows, complement(t), True)
                    rk = info['rk']
                    st['least_row_sv'] = min(st['least_row_sv'], info.get('svmin', 1))
                    TI.append(np.repeat(C, len(rows))), TJ.append(np.tile(rows, len(C))), TV.append(T.ravel())
                st['short'] += rk < len(rows) - nt
            new = np.arange(s.nr, s.nr + nt, dtype=np.int32)
            s.nr += nt
            tree[e] = (C, T, f.rslot[rows].astype(np.int32), t, new)
            crow.append(list(range(nr, nr + nt)))
            for i in range(nt):
                for j, r in enumerate(rows):
                    if t[i, j]:
                        RI.append(nr), RJ.append(r), RV.append(t[i, j])
                        rowof[r] = nr
                mean.append(True), wt.append(sum(f.wt[r] for r in sets[i])), rslot.append(new[i])
                nr += 1
        nfr = f.G.shape[0]
        Tt = sp.csr_matrix((np.concatenate(TV), (np.concatenate(TI), np.concatenate(TJ))), (f.n, nfr)) if TV else sp.csr_matrix((f.n, nfr))
        del TI, TJ, TV
        R = sp.csr_matrix((RV, (RI, RJ)), (nr, nfr))
        P = (E3 - Tt @ (f.G @ E3)).tocsr()
        P.eliminate_zeros()
        del Tt, E3
        # functions passed on: the fine function's row is a single 1. They keep their slot.
        inner = np.zeros(f.n, bool)
        for C, T, *_ in tree.values():
            if T is not None:
                inner[C] = True
        one = np.nonzero((np.diff(P.indptr) == 1) & ~inner)[0]
        one = one[P.data[P.indptr[one]] == 1.0]
        cj, first = np.unique(P.indices[P.indptr[one]], return_index=True)
        fj = one[first]
        to = np.full(f.n, -1)
        to[fj] = cj
        # coarse cells
        cols, Dm = [], {}
        for e, c in enumerate(ch):
            if e in tree:
                sub = [P[f.cols[i]] for i in c]
                q = np.unique(np.concatenate([x.indices for x in sub]))
                A = np.concatenate([f.D[i] @ x[:, q].toarray() for i, x in zip(c, sub)])
                if len(A) > len(q):
                    A = np.linalg.qr(A, mode='r')
                ok = np.abs(A).max(0) > 0
                Dm[e] = A[:, ok]
                cols.append(q[ok])
            else:
                cols.append(to[f.cols[c[0]]])
                assert (cols[-1] >= 0).all(), 'a function of an unmerged cell without its own slot'
        used = np.zeros(P.shape[1], bool)
        for c in cols:
            used[c] = True
        st['dropped'] = int((~used).sum())
        num = np.where(used, np.cumsum(used) - 1, -1)
        nc = int(used.sum())
        slot = np.full(P.shape[1], -1)
        slot[cj] = f.slot[fj]
        newc = np.nonzero(used & (slot < 0))[0]
        slot[newc] = np.arange(s.ns, s.ns + len(newc))
        v.N = np.array([s.ns, s.ns + len(newc)], np.int32)
        s.ns += len(newc)
        G = (R @ f.G @ P).tocsr()
        # store the merged cells
        ids, v.M, seen = [], [], np.zeros(f.n, bool)
        for e, c in enumerate(ch):
            if e not in tree:
                ids.append(f.ids[c[0]])
                continue
            C, T, rows, t, new = tree[e]
            o = s.put(Dm.pop(e), slot[cols[e]])
            cols[e] = cols[e][o]
            ids.append(len(s.roots) - 1)
            s.rowid.append(new)
            g = G[crow[e]]
            s.rowblk.append(np.asfortranarray(g[:, cols[e]].toarray()))
            assert np.count_nonzero(s.rowblk[-1]) == np.count_nonzero(g.data)
            B = None
            if T is not None:
                p = P[C]
                B = np.asfortranarray(p[:, cols[e]].toarray())
                assert np.count_nonzero(B) == np.count_nonzero(p.data[used[p.indices]])
                seen[C] = True
            v.M.append((ids[-1], np.array([f.ids[i] for i in c], np.int32), None if C is None else f.slot[C].astype(np.int32), B, None if T is None else np.asfortranarray(T), rows, t, new))
        rest = np.nonzero((to < 0) & ~seen)[0]
        p = P[rest]
        q = np.unique(p.indices)
        q = q[used[q]]
        v.A2, v.J2, v.P2 = f.slot[rest].astype(np.int32), slot[q].astype(np.int32), p[:, q].tocsr()
        F = [s.cols[i] for i in v.T] + [v.A2] + [m[2] for m in v.M if m[4] is not None]
        v.F = np.unique(np.concatenate(F)).astype(np.int32)
        edges = {(min(rowof[i], rowof[j]), max(rowof[i], rowof[j])) for i, j in f.edges}
        edges = sorted((int(i), int(j)) for i, j in edges if i != j)
        cols = [num[c] for c in cols]
        G = G[:, used].tocsr()
        l = SetLevel(Kc, cells, cols, Lazy(s.roots, ids), crow, G, np.array(mean), np.array(wt), edges, nc)
        l.ids, l.slot, l.rslot = ids, slot[used].astype(np.int32), np.array(rslot, np.int32)
        if s.same:
            s.maps.append((l.slot, l.ids))
        st.update(n_fine=f.n, n_coarse=l.n, new_slots=len(newc), cells=len(cells))
        s.stats.append(st)
        return l, cm

    # ---- the leaf system ----
    def pj(s, p):
        return p - np.multiply.outer(s.one, s.one @ p)

    def Dx(s, x):
        return np.concatenate([s.roots[i].full() @ x[s.cols[i]] for i in range(s.nl)])

    def Dty(s, y):
        out = np.zeros((s.n,) + y.shape[1:])
        for i in range(s.nl):
            out[s.cols[i]] += s.roots[i].full().T @ y[s.leaf_off[i]:s.leaf_off[i + 1]]
        return out

    def Bx(s, x):
        return np.concatenate([s.rowblk[i] @ x[s.cols[i]] for i in range(s.nl)])

    def BTx(s, p):
        out = np.zeros((s.n,) + p.shape[1:])
        for i in range(s.nl):
            out[s.cols[i]] += s.rowblk[i].T @ p[4 * i:4 * i + 4]
        return out

    # ---- transfers on slots ----
    def down(s, v, x):
        """x <- P'x: passed-on functions stay where they are."""
        x[v.N[0]:v.N[1]] = 0
        for e, _, C, B, T, *_ in v.M:
            if T is not None:
                x[s.cols[e]] += B.T @ x[C]
        x[v.J2] += v.P2.T @ x[v.A2]

    def up(s, v, x):
        """x <- P x."""
        for e, _, C, B, T, *_ in v.M:
            if T is not None:
                x[C] = B @ x[s.cols[e]]
        x[v.A2] = v.P2 @ x[v.J2]

    def rows_of(s, kids, C):
        """rows of the children on the functions C, one block a child."""
        s.mark[C] = np.arange(len(C))
        out = []
        for c in kids:
            p = s.mark[s.cols[c]]
            k = np.nonzero(p >= 0)[0]
            out.append((s.rowid[c], s.rowblk[c][:, k], p[k]))
        s.mark[C] = -1
        return out

    # ---- tree ----
    def tree(s, g):
        r, x = np.zeros((s.nr,) + g.shape[1:]), np.zeros((s.ns,) + g.shape[1:])
        r[:len(g)] = g
        keep = []
        for v in s.lv:
            for e, kids, C, B, T, rows, t, new in v.M:
                if T is not None:
                    xe = T @ r[rows]
                    keep.append(xe)
                    for ri, b, p in s.rows_of(kids, C):
                        r[ri] -= b @ xe[p]
                r[new] = t @ r[rows]
        x[s.last_slots] = s.T0 @ r[s.last_rows]
        for v in s.lv[::-1]:
            s.up(v, x)
            for e, kids, C, B, T, *_ in v.M[::-1]:
                if T is not None:
                    x[C] += keep.pop()
        return x[:s.n].copy()

    def treeT(s, f):
        x, p, keep = np.zeros((s.ns,) + f.shape[1:]), np.zeros((s.nr,) + f.shape[1:]), []
        x[:s.n] = f
        for v in s.lv:
            for m in v.M:
                if m[4] is not None:
                    keep.append(m[4].T @ x[m[2]])
            s.down(v, x)
        p[s.last_rows] = s.T0.T @ x[s.last_slots]
        for v in s.lv[::-1]:
            for e, kids, C, B, T, rows, t, new in v.M[::-1]:
                p[rows] = t.T @ p[new]
                if T is not None:
                    z = np.zeros((len(C),) + f.shape[1:])
                    for ri, b, q in s.rows_of(kids, C):
                        z[q] += b.T @ p[ri]
                    p[rows] += keep.pop() - T.T @ z
        return p[:len(s.one)].copy()

    def start(s, G):
        x = s.tree(G)
        return x + s.tree(G - s.pj(s.Bx(x)))

    # ---- cycle ----
    def cycle(s, b):
        w = (b.shape[1],)
        bg, xg = np.zeros((s.ns,) + w), np.zeros((s.ns,) + w)
        bg[:s.n] = b
        s.scratch = bg.nbytes + xg.nbytes
        s.visit(0, bg, xg, 0)
        return xg[:s.n].copy()

    def visit(s, i, bg, xg, held):
        if i == len(s.lv):
            xg[s.last_slots] = s.last.apply(bg[s.last_slots])
            return
        v, pos = s.lv[i], s.pos
        off = np.cumsum([0] + [s.roots[c].m for c in v.T])
        where = dict(zip(v.T.tolist(), range(len(v.T))))
        b = bg[v.F]
        x, y = np.zeros_like(b), np.zeros((off[-1], b.shape[1]))
        held += b.nbytes + x.nbytes + y.nbytes
        s.scratch = max(s.scratch, bg.nbytes + xg.nbytes + held)
        pos[v.F] = np.arange(len(v.F))
        s.sweep(v, v.patches, b, x, y, off, where)
        out = np.zeros_like(b)
        for c, k in where.items():
            out[pos[s.cols[c]]] += s.roots[c].full().T @ y[off[k]:off[k + 1]]
        bg[v.F] = b - out
        pos[v.F] = -1
        del out, y
        s.down(v, bg)
        s.visit(i + 1, bg, xg, held - 8 * off[-1] * b.shape[1])
        s.up(v, xg)
        pos[v.F] = np.arange(len(v.F))
        x += xg[v.F]
        y = np.concatenate([s.roots[c].full() @ x[pos[s.cols[c]]] for c in where]) if len(where) else np.zeros((0, b.shape[1]))
        s.sweep(v, v.patches[::-1], b, x, y, off, where)
        xg[v.F] = x
        pos[v.F] = -1

    def sweep(s, v, patches, b, x, y, off, where):
        if s.skip == v.K:
            return
        mark, pos = s.mark, s.pos
        for C, cs, W in patches:
            Cl = pos[C]
            r = b[Cl]
            mark[C] = np.arange(len(C))
            blk = []
            for c in cs.tolist():
                p = mark[s.cols[c]]
                k = np.nonzero(p >= 0)[0]
                if len(k) == 0:
                    continue
                A, j = s.roots[c].full()[:, k], where[c]
                sl, p = slice(off[j], off[j + 1]), p[k]
                blk.append((A, sl, p))
                r[p] -= A.T @ y[sl]
            mark[C] = -1
            dx = W.apply(r)
            x[Cl] += dx
            for A, sl, p in blk:
                y[sl] += A @ dx[p]

    # ---- counts ----
    def ops(s):
        """stored numbers used in one step of the loop, for one column, by level and kind."""
        size = [0 if R is None else R.a.size for R in s.roots]
        by = []
        for v in s.lv:
            sw = 0
            for C, cs, W in v.patches:
                s.mark[C] = 0
                for c in cs:
                    k = np.nonzero(s.mark[s.cols[c]] >= 0)[0]
                    sw += int(np.minimum(k + 1, s.roots[c].m).sum())
                s.mark[C] = -1
            tr = sum(m[3].size for m in v.M if m[4] is not None) + int(v.P2.nnz)
            tt = sum(2 * m[4].size + sum(b.size for _, b, _ in s.rows_of(m[1], m[2])) for m in v.M if m[4] is not None) + sum(m[6].size for m in v.M)
            by.append(dict(level=v.K, sweep_roots=4 * sw, sweep_Y=4 * sum(W.a.size for *_, W in v.patches), defect=2 * sum(size[c] for c in v.T), transfer=2 * tr,
                           tree_transpose=tr + tt, touched=len(v.T), cells_new=len(v.M), patches=len(v.patches), new_slots=int(v.N[1] - v.N[0])))
        last = 2 * s.last.a.size + s.T0.size
        sysw = 4 * sum(size[:s.nl]) + sum(b.size for b in s.rowblk[:s.nl])
        tot = sum(b[k] for b in by for k in ('sweep_roots', 'sweep_Y', 'defect', 'transfer', 'tree_transpose')) + last + sysw
        return dict(by_level=by, last=last, system=sysw, step_one_column=int(tot))


class Plain:
    """the unchanged solver behind the same names."""

    def __init__(s, sv):
        dc = sv.dc
        s.sv, s.l, s.B, s.n = sv, sv.lv[0], sv.lv[0].G, sv.lv[0].n
        s.BT = s.B.T.tocsr()
        s.F, s.G, s.D0, s.one, s.pj = dc.F, dc.G, dc.D0, dc.one, dc.pj
        s.Dx, s.Dty, s.start, s.treeT, s.tree, s.cycle = s.l.Dx, s.l.Dty, sv.start, sv.treeT, sv.tree, sv.cycle

    def Bx(s, x):
        return s.B @ x

    def BTx(s, p):
        return s.BT @ p


def cg(S, limit=45, stop=1e-10, spy=None, lean=False):
    """loop.block_cg, block form, same arithmetic; its early ending by the fallen energy is off, only the whole residual is read, and
    blocks that are not needed again are let go. lean: the old block is kept with K Q (as long as the unknowns) in place of D Q (81 rows a leaf)."""
    F, G, pj, RAUG = S.F, S.G, S.pj, 100.0
    fn = np.sqrt(((F + RAUG * S.BTx(G))**2).sum(0) + (G**2).sum(0))
    U = S.start(G)
    Q = DQ = None
    H = []
    for k in range(limit + 1):
        DU = S.Dx(U)
        E = -F.T @ U
        E = S.D0 + E + E.T + DU.T @ DU
        rr = F - S.Dty(DU)
        del DU
        p = pj(S.treeT(rr))
        rr = rr - S.BTx(p)
        gB = G - S.Bx(U)
        q = rr - S.BTx(pj(p) - p) + RAUG * S.BTx(gB)
        gq = pj(gB)
        w = float((np.sqrt((q**2).sum(0) + (gq**2).sum(0)) / fn).max())
        rows = float((np.linalg.norm(gq, axis=0) / np.linalg.norm(G, axis=0)).max())
        H.append(dict(whole=w, rows=rows, E=E))
        del q, gq, gB
        if w < stop or k == limit or not np.isfinite(w):
            break
        if spy is not None and k == 1:
            spy(dict(U=U, rr=rr, p=p, Q=Q, DQ=DQ, fn=fn, E=E))
        Z = S.cycle(rr)
        if lean and Q is not None:
            for _ in range(2):
                Z = Z - Q @ (DQ.T @ Z)
        DZ = S.Dx(Z)
        if Q is not None and not lean:
            for _ in range(2):
                a = DQ.T @ DZ
                Z = Z - Q @ a
                DZ = DZ - DQ @ a
        s = np.linalg.norm(DZ, axis=0)
        DQ, r = np.linalg.qr(DZ / s)
        Q = np.linalg.solve(r.T, (Z / s).T).T
        del Z, DZ
        if lean:
            DQ = S.Dty(DQ)
        U = U + Q @ (Q.T @ rr)
    return U, p, H
