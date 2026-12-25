"""slots.py's one store with the functions of space.py: the meshes and the transfer are its, and a cell that is not merged is stored again if a function it shares gets a wider box."""
import numpy as np
import scipy.sparse as sp
from levels import complement, leaf_level
from slots import FORM, SetLevel, Lazy, Visit, pack
from space import transfer
import os

CARRY = float(os.environ.get('CARRY', '1e-10'))                         # under 0: off. Else a row of a merged cell that its own inside functions meet only with a relative strength under this is handed to the coarser level, not met


class WLevel(SetLevel):
    """SetLevel whose merges can hand rows on"""

    def meet(s, C, cs, rows, Q):
        """as Level.local with restore; rows not met come back as combinations of the rows"""
        F, _, _, info = s.local(C, cs, rows, Q[:0])
        g = np.zeros((len(rows), len(C)))
        s.pos[C] = np.arange(len(C))
        for i, r in enumerate(rows):
            a, b = s.G.indptr[r], s.G.indptr[r + 1]
            p = s.pos[s.G.indices[a:b]]
            ok = p >= 0
            g[i, p[ok]] = s.G.data[a:b][ok]
        s.pos[C] = -1
        U, sv, Vm = np.linalg.svd((Q @ g) @ F)
        rk = int((sv > CARRY * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0
        info['rk'], info['svmin'] = rk, float(sv[rk - 1] / sv[0]) if rk else 0.0
        return F @ (Vm[:rk].T / sv[:rk]) @ (U[:, :rk].T @ Q), U[:, rk:].T @ Q, info


def hats(X, org, H):
    """the 8 lattice hats of spacing H at the points X: vertex indices (n, 8, 3), values (n, 8)"""
    t = (X - org) / H
    I = np.floor(t + 1e-9).astype(np.int64)
    t = t - I
    b = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    return I[:, None] + b, np.prod(np.where(b[None] == 1, t[:, None], 1 - t[:, None]), 2)


class Slots:
    def __init__(s, dc, form='echelon', log=lambda *a: None, same=False, odd=None, apart=False, calm=False):
        s.odd, s.verts, s.apart, s.calm = odd, None, apart, calm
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
        l = WLevel(l.K, l.cells, cols, Lazy(s.roots, ids), l.crow, l.G, l.mean, l.wt, l.edges, l.n)
        l.ids, l.slot, l.rslot = ids, np.arange(l.n, dtype=np.int32), np.arange(4 * s.nl, dtype=np.int32)
        s.ns, s.nr = l.n, 4 * s.nl
        s.lv = []
        mesh = dc.sp
        s.changed, s.kept_least, s.cut_most, s.cut_sets, s.row_least = 0, 1.0, 0.0, 0, 1.0
        s.gaps, s.handed = {}, 0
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
        s.gap(info, 'last')
        for i in l.ids:                                            # the last level is solved whole: its roots are not read again
            s.roots[i] = s.rowblk[i] = None
        dc.boxes = dc.wet = dc.D = dc.B = None
        s.keep_dc = None
        s.pos, s.mark = np.full(s.ns, -1, np.int32), np.full(s.ns, -1, np.int32)
        s.leaf_off = np.cumsum([0] + [s.roots[i].m for i in range(s.nl)])
        s.skip = None

    # ---- set-up ----
    def gap(s, info, where):
        """least relative singular value kept and largest left out, over all patches and merges"""
        s.kept_least, s.cut_most, s.cut_sets = min(s.kept_least, info['smin']), max(s.cut_most, info['sdrop']), s.cut_sets + (info['cut'] > 0)
        g = s.gaps.setdefault(where, [1.0, 0.0, 0])
        g[:] = min(g[0], info['smin']), max(g[1], info['sdrop']), g[2] + (info['cut'] > 0)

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
            s.gap(info, 'patch %d' % l.K)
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
        par_ = np.empty(len(f.cells), np.int64)
        for e, c in enumerate(ch):
            par_[c] = e
        cm = dc.space(Kc, cells, par_[fm.M.of_leaf])
        st = dict(K=K, to=Kc, merged=0, closing=0, short=0, case_b=0, case_c1=0, least_row_sv=1.0)
        E3 = sp.kron(transfer(fm, cm, par_), sp.identity(3), format='csr')
        if s.odd is not None:
            E3 = s.enrich(E3, fm, Kc)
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
            left = np.zeros((0, len(rows)))
            if len(rows) > nt:
                C, rk = f.inside(c), 0
                Q = complement(t)
                left = Q
                if len(C):
                    if CARRY >= 0:
                        T, left, info = f.meet(C, c, rows, Q)
                    else:
                        _, T, _, info = f.local(C, c, rows, Q, True)
                    rk = info['rk']
                    s.gap(info, 'merge %d' % f.K)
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
            if CARRY >= 0:
                for x in left:                                      # rows handed on
                    crow[-1].append(nr)
                    for j, r in enumerate(rows):
                        if x[j]:
                            RI.append(nr), RJ.append(r), RV.append(x[j])
                    mean.append(False), wt.append(0.0), rslot.append(s.nr)
                    s.nr += 1
                    s.handed += 1
                    nr += 1
        nfr = f.G.shape[0]
        Tt = sp.csr_matrix((np.concatenate(TV), (np.concatenate(TI), np.concatenate(TJ))), (f.n, nfr)) if TV else sp.csr_matrix((f.n, nfr))
        del TI, TJ, TV
        R = sp.csr_matrix((RV, (RI, RJ)), (nr, nfr))
        P = (E3 - Tt @ (f.G @ E3)).tocsr()
        P.eliminate_zeros()
        if s.calm:                                                        # each coarse function less its part in the energy space inside each merged cell: same pattern, least energy inside
            I, J, V = [], [], []
            for e, (C, T, *_) in tree.items():
                if T is None:
                    continue
                c = ch[e]
                rows = [r for i in c for r in f.crow[i]]
                Y = f.local(C, c, rows, complement(f.closing(rows)[0]))[0]
                if not Y.shape[1]:
                    continue
                q = np.unique(np.concatenate([P[f.cols[i]].indices for i in c]))
                A = f.root(C, c)[0]
                B = np.concatenate([(f.D[i] @ P[f.cols[i]][:, q].toarray()) for i in c if (np.isin(f.cols[i], C)).any()])
                X = -Y @ (Y.T @ (A.T @ B))
                I.append(np.repeat(C, len(q))), J.append(np.tile(q, len(C))), V.append(X.ravel())
            P = (P + sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), P.shape)).tocsr()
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
        cols, Dm, moved = [], {}, set()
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
                if not (cols[-1] >= 0).all():                       # its shared functions have a wider box on the coarser mesh: the cell is stored again
                    x = P[f.cols[c[0]]]
                    q = np.unique(x.indices)
                    A = f.D[c[0]] @ x[:, q].toarray()
                    ok = np.abs(A).max(0) > 0
                    Dm[e], cols[-1] = A[:, ok], q[ok]
                    moved.add(e)
        used = np.zeros(P.shape[1], bool)
        for c in cols:
            used[c] = True
        st['dropped'] = int((~used).sum())
        assert used.all() or s.odd is not None, 'a function lost on the way'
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
            if e not in tree and e not in moved:
                ids.append(f.ids[c[0]])
                continue
            if e in moved:
                s.changed += 1
                rs = np.array([rslot[r] for r in crow[e]], np.int32)
                C, T, rows, t, new = None, None, rs, np.eye(len(rs)), rs
            else:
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
        l = WLevel(Kc, cells, cols, Lazy(s.roots, ids), crow, G, np.array(mean), np.array(wt), edges, nc)
        l.ids, l.slot, l.rslot = ids, slot[used].astype(np.int32), np.array(rslot, np.int32)
        if s.same:
            s.maps.append((l.slot, l.ids))
        st.update(n_fine=f.n, n_coarse=l.n, new_slots=len(newc), cells=len(cells))
        s.stats.append(st)
        return l, cm

    def enrich(s, E3, fm, Kc):
        """more coarse functions: hat of a vertex of the coarser lattice times a given leaf field (s.odd: n x k, in the leaf functions), the hat taken at the middle of each function's entity; nested from level to level.
        s.apart: the three components of a field apart"""
        S = fm.S
        H = S.h0 / 2.**Kc
        look, R, C, V = {}, [], [], []
        if s.verts is None and s.odd is True:
            return s.square(E3, fm, H)
        if s.verts is None:
            t, X = s.odd, np.array([S.org + S.h0 / 2.**g.kl / 2 * g.Ac for g in fm.g])
            I, v = hats(X, S.org, H)
            c = np.array([[look.setdefault(tuple(i), len(look)) for i in q] for q in I.tolist()])
            j = np.repeat(np.arange(len(fm.g)), np.diff(fm.off))          # the group of each scalar function
            j3, a3 = np.repeat(j, 3), np.tile(np.arange(3), len(j))
            m = 3 if s.apart else 1
            k = t.shape[1]
            for q in range(8):
                for f in range(k):
                    R.append(np.arange(3 * fm.n)), C.append((c[j3, q] * k + f) * m + (a3 if s.apart else 0)), V.append(v[j3, q] * t[:, f])
            n, w = 3 * fm.n, k * m
        else:
            I, v = hats(S.org + s.verts * H / 2, S.org, H)
            c = np.array([[look.setdefault(tuple(i), len(look)) for i in q] for q in I.tolist()])
            w = s.width
            for q in range(8):
                for f in range(w):
                    R.append(np.arange(len(I)) * w + f), C.append(c[:, q] * w + f), V.append(v[:, q])
            n = len(I) * w
        X = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (n, len(look) * w))
        X.eliminate_zeros()
        v = np.array(list(look), np.int64)
        live = np.unique(X.indices // w)                                  # vertices with something to carry
        X = X[:, (live[:, None] * w + np.arange(w)).ravel()]
        E = sp.hstack([E3, X]) if s.verts is None else sp.bmat([[E3, None], [None, X]])
        s.verts, s.width = v[live], w
        return E.tocsr()

    def square(s, E3, fm, H):
        """for each vertex of the coarser lattice (spacing H) the leaf field nearest in energy to w * (w * hat), among the functions that live only where the hat does; the same scalar for the three components"""
        S, dc = fm.S, s.keep_dc
        x0 = np.array([l.x0 for l in dc.leaves])
        h = np.array([l.h for l in dc.leaves])
        C8 = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        vs = {}
        for i in range(len(x0)):
            I = np.floor((x0[i] - S.org) / H + 1e-9).astype(int)
            for c in C8:
                vs.setdefault(tuple((I + c).tolist()), []).append(i)
        R, C, V, live, s.fit, s.sizes = [], [], [], [], [], []
        nf = 1
        for v, lv in sorted(vs.items()):
            L = set(lv)
            js = sorted({g for i in lv for g in fm.incell[i] if fm.g[g].supp <= L})
            J = fm.cols(js)
            if not len(J):
                continue
            at = {int(c): k for k, c in enumerate(J)}
            A, b = [], []
            for i in lv:
                q, Z, T = dc.sq[i]
                nf = T.shape[1] // 8
                k = np.array([at.get(int(c), -1) for c in q])
                ok = k >= 0
                B = np.zeros((len(Z), len(J)))
                B[:, k[ok]] = Z[:, ok]
                A.append(B)
                t = np.prod(1 - abs((x0[i] + C8 * h[i] - S.org) / H - np.array(v)), 1)
                b.append(T.reshape(len(T), nf, 8) @ t)
            A, b = np.concatenate(A), np.concatenate(b)
            c = np.linalg.norm(A, axis=0)
            U, sv, W = np.linalg.svd(A / c, full_matrices=False)
            k = sv > 1e-12 * sv[0]
            x = W[k].T @ ((U[:, k].T @ b) / sv[k][:, None]) / c[:, None]
            s.fit.append(float((np.linalg.norm(A @ x - b, axis=0) / np.linalg.norm(b, axis=0)).max()))
            s.sizes.append(len(J))
            for f in range(nf):
                R.append(J), C.append(np.full(len(J), nf * len(live) + f)), V.append(x[:, f])
            live.append(v)
        X = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (fm.n, nf * len(live)))
        s.verts, s.width = np.array(live), 3 * nf
        return sp.hstack([E3, sp.kron(X, sp.identity(3))]).tocsr()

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
