"""Solver levels: transfer, merges, patches, tree start, symmetric cycle."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
from disc import lattice_eval, LOC

KCUT = 1e-10
RTOL = 1e-10


def complement(t):
    """orthonormal basis of the complement of the (orthonormal) rows t."""
    return np.linalg.svd(t)[2][len(t):]


class Level:
    """cells, D per cell (dense, columns cols[c]), rows G (csr), mean rows with weights, joined graph."""

    def __init__(s, K, cells, cols, D, crow, G, mean, wt, edges, n):
        s.K, s.cells, s.cols, s.D, s.crow, s.G, s.mean, s.wt, s.n = K, cells, cols, D, crow, G, mean, wt, n
        s.adj = {}
        for i, j in edges:
            s.adj.setdefault(i, set()).add(j)
            s.adj.setdefault(j, set()).add(i)
        s.edges = edges
        s.off = np.cumsum([0] + [len(d) for d in D])
        r = np.repeat(np.arange(len(cells)), [len(c) for c in cols])
        s.S = sp.csr_matrix((np.ones(len(r), np.int32), (r, np.concatenate(cols))), (len(cells), n))
        s.nsup = np.asarray(s.S.sum(0)).ravel()
        s.pos = np.full(n, -1)
        s.nb = 0

    def body(s, nb):
        s.nb = nb                                                   # the last nb unknowns: the body's own, never in a patch
        s.nsup[s.n - nb:] = 10**9
        return s

    def Dx(s, x):
        return np.concatenate([D @ x[c] for D, c in zip(s.D, s.cols)])

    def Dty(s, y):
        out = np.zeros((s.n,) + y.shape[1:])
        for i, (D, c) in enumerate(zip(s.D, s.cols)):
            out[c] += D.T @ y[s.off[i]:s.off[i + 1]]
        return out

    def Dx_part(s, C, cs, T):
        return s.root(C, cs)[0] @ T

    def inside(s, cs):
        """functions whose support lies in the cells cs."""
        if len(cs) == 1:
            c = s.cols[cs[0]]
            return np.sort(c[s.nsup[c] == 1])
        u, k = np.unique(np.concatenate([s.cols[c] for c in cs]), return_counts=True)
        return u[k == s.nsup[u]]

    def closing(s, rows):
        """closing sums of a list of rows (orthonormal), the sets."""
        rows = [int(r) for r in rows]
        where = {r: i for i, r in enumerate(rows)}
        seen, T, sets = set(), [], []
        for r in rows:
            if not s.mean[r] or r in seen:
                continue
            comp, st = [r], [r]
            seen.add(r)
            while st:
                for j in s.adj.get(st.pop(), ()):
                    if j in where and j not in seen:
                        seen.add(j)
                        comp.append(j)
                        st.append(j)
            v = np.zeros(len(rows))
            for j in comp:
                v[where[j]] = np.sqrt(s.wt[j])
            T.append(v / np.linalg.norm(v))
            sets.append(sorted(comp))
        return np.array(T).reshape(len(T), len(rows)), sets

    def root(s, C, cs):
        s.pos[C] = np.arange(len(C))
        out, parts = [], []
        for c in cs:
            p = s.pos[s.cols[c]]
            lc = np.nonzero(p >= 0)[0]
            if len(lc) == 0:
                continue
            A = np.zeros((len(s.D[c]), len(C)))
            A[:, p[lc]] = s.D[c][:, lc]
            out.append(A)
            parts.append((c, lc.astype(np.int32), p[lc].astype(np.int32)))
        s.pos[C] = -1
        return np.concatenate(out), parts

    def local(s, C, cs, rows, Q, restore=False):
        A, parts = s.root(C, cs)
        n = len(C)
        if len(A) < n:
            A = np.concatenate([A, np.zeros((n - len(A), n))])
        c = np.linalg.norm(A, axis=0)
        c = 1 / np.where(c > 0, c, 1)
        Ra = np.linalg.qr(A * c, mode='r')
        _, sa, Vt = np.linalg.svd(Ra)
        keep = sa > KCUT * sa[0]
        F = c[:, None] * (Vt[keep].T / sa[keep])
        g = np.zeros((len(rows), n))
        s.pos[C] = np.arange(n)
        for i, r in enumerate(rows):
            a, b = s.G.indptr[r], s.G.indptr[r + 1]
            p = s.pos[s.G.indices[a:b]]
            ok = p >= 0
            g[i, p[ok]] = s.G.data[a:b][ok]
        s.pos[C] = -1
        info = dict(n=n, cut=int((~keep).sum()), smin=float(sa[keep][-1] / sa[0]), sdrop=float(sa[~keep][0] / sa[0]) if (~keep).any() else 0.0)
        if len(Q) == 0:
            info['rk'] = 0
            return F, np.zeros((n, len(rows))), parts, info
        U, sv, Vm = np.linalg.svd((Q @ g) @ F)
        rk = int((sv > RTOL * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0
        info['rk'] = rk
        info['svmin'] = float(sv[rk - 1] / sv[0]) if rk else 0.0
        Y = F @ Vm[rk:].T
        T = F @ (Vm[:rk].T / sv[:rk]) @ (U[:, :rk].T @ Q) if restore else None
        return Y, T, parts, info


def leaf_level(dc):
    nl = len(dc.leaves)
    cells = [(l.k, l.I) for l in dc.leaves]
    r = np.concatenate([np.repeat(np.arange(4 * i, 4 * i + 4), len(c)) for i, c in enumerate(dc.cols)])
    G = sp.csr_matrix((np.concatenate([b.ravel() for b in dc.B]), (r, np.concatenate([np.tile(c, 4) for c in dc.cols]))), (4 * nl, dc.n))
    G.eliminate_zeros()
    mean = np.zeros(4 * nl, bool)
    mean[::4] = True
    wt = np.zeros(4 * nl)
    wt[::4] = 1 / dc.m00**2
    return Level(dc.rig.L, cells, dc.cols, dc.D, [list(range(4 * i, 4 * i + 4)) for i in range(nl)], G, mean, wt,
                 [(4 * i, 4 * j) for i, j in dc.edges], dc.n).body(getattr(dc, 'nb', 0))


class Mesh:
    """scalar functions of a mesh of cells, numbered; keys as in Disc.gather."""

    def __init__(s, dc, cells, keys=None):
        s.cells = cells
        s.idx = {} if keys is None else {k: i for i, k in enumerate(keys)}
        s.g = []
        for k, I in cells:
            sh, ow = dc.gather(k, I)
            for a in sh:
                for kk, _ in a:
                    s.idx.setdefault(kk, len(s.idx))
            for kk in ow:
                s.idx.setdefault(kk, len(s.idx))
            s.g.append((sh, ow))
        s.n = len(s.idx)


def transfer(dc, fine, coarse, children, stats):
    """E: coarse scalar functions in the fine ones."""
    r = dc.rig
    ent = {}
    hL = r.hk(r.L) / 2
    for e, ch in enumerate(children):
        csh, cow = coarse.g[e]
        k, I = coarse.cells[e]
        if len(ch) == 1 and fine.cells[ch[0]] == (k, I):
            for a in csh:
                for kk, _ in a:
                    j = coarse.idx[kk]
                    ent[fine.idx[kk], j] = 1.0
            for kk in cow:
                ent[fine.idx[kk], coarse.idx[kk]] = 1.0
            continue
        cc = dc.cell(k, I)
        ck = sorted({kk for a in csh for kk, _ in a})
        lk = {kk: i for i, kk in enumerate(ck)}
        H = np.zeros((len(csh), len(ck)))
        for i, a in enumerate(csh):
            for kk, w in a:
                H[i, lk[kk]] = w
        cj = [coarse.idx[kk] for kk in ck] + [coarse.idx[kk] for kk in cow]

        def values(X):
            """all coarse local functions at X, exact zeros where they vanish for the lattice's reason."""
            ph = lattice_eval(cc.x0, cc.h, X)
            v = np.zeros((len(X), len(cj)))
            v[:, :len(ck)] = ph[:, cc.sh] @ H
            nz = np.abs(ph[:, cc.ow]).sum(1) > 0
            if len(cc.ow) and nz.any():
                v[np.ix_(nz, range(len(ck), len(cj)))] = cc.own_eval(X[nz])
            return v
        pts = sorted({kk for c in ch for a in fine.g[c][0] for kk, _ in a})
        if pts:
            v = values(r.org + hL * np.array([kk[1:] for kk in pts], float))
            for i, kk in enumerate(pts):
                fi = fine.idx[kk]
                for j in np.nonzero(v[i])[0]:
                    ent[fi, cj[j]] = v[i, j]
            shown = np.abs(v[:, len(ck):]).max() > 0 if len(cow) else False
        else:
            shown = False
        for c in ch:
            fk, fI = fine.cells[c]
            fc = dc.cell(fk, fI)
            X = fc.x0 + LOC[fc.ow] * 0.5 * fc.h
            v = fc.T_own() @ values(X)
            if len(ch) == 1 and len(cow) and not shown:
                T = cc.into_child(fc)
                if T is not None:
                    stats['case_b'] += 1
                    v[:, len(ck):] = T
                else:
                    stats['case_c1'] += 1
            for i, kk in enumerate(fine.g[c][1]):
                fi = fine.idx[kk]
                for j in np.nonzero(v[i])[0]:
                    ent[fi, cj[j]] = v[i, j]
    ij = np.array(list(ent.keys()))
    return sp.csr_matrix((np.fromiter(ent.values(), float), (ij[:, 0], ij[:, 1])), (fine.n, coarse.n))


class Solver:
    def __init__(s, dc, log=print):
        s.dc = dc
        s.lv, s.P, s.Tt, s.R, s.patch, s.stats = [leaf_level(dc)], [], [], [], [], []
        mesh = Mesh(dc, s.lv[0].cells, dc.keys)
        assert mesh.n * 3 == dc.n - s.lv[0].nb
        s.E = []
        while s.lv[-1].K > dc.kmin:
            mesh = s.merge(mesh, log)
        for l in s.lv[:-1]:
            s.patches(l, log)
        l = s.lv[-1]
        rows = list(range(l.G.shape[0]))
        t, sets = l.closing(rows)
        C = np.arange(l.n)
        Q = complement(t)
        Y, s.T0, parts, info = l.local(C, range(len(l.cells)), rows, Q, True)
        info.update(sets=len(sets), nk=Y.shape[1])
        s.patch.append([(C, Y, parts)])
        s.last = info
        s.tlast = t
        log('last level', l.K, 'cells', len(l.cells), info)

    def merge(s, fm, log):
        dc, f = s.dc, s.lv[-1]
        K = f.K
        Kc = K - 1
        par = {}
        for i, (k, I) in enumerate(f.cells):
            q = (k, I) if k <= Kc else (Kc, tuple(a >> (k - Kc) for a in I))
            par.setdefault(q, []).append(i)
        cells = sorted(par)
        ch = [par[q] for q in cells]
        cm = Mesh(dc, cells)
        st = dict(K=K, to=Kc, merged=0, single_child=0, closing=0, multi_set=0, short=0, short_rows=0, cut=0, cutmax=0, case_b=0, case_c1=0,
                  least_row_sv=1.0, most_restoring=0.0)
        E = transfer(dc, fm, cm, ch, st)
        nb = f.nb
        E3 = sp.kron(E, sp.identity(3), format='csr')
        if nb:
            E3 = sp.block_diag([E3, sp.identity(nb)], format='csr')
        TI, TJ, TV = [], [], []
        RI, RJ, RV = [], [], []
        nr, mean, wt, crow, rowof = 0, [], [], [], np.full(f.G.shape[0], -1)
        for e, c in enumerate(ch):
            rows = [r for i in c for r in f.crow[i]]
            if f.cells[c[0]] == cells[e]:
                crow.append(list(range(nr, nr + len(rows))))
                for r in rows:
                    RI.append(nr), RJ.append(r), RV.append(1.0)
                    rowof[r] = nr
                    mean.append(f.mean[r]), wt.append(f.wt[r])
                    nr += 1
                continue
            st['merged'] += 1
            st['single_child'] += len(c) == 1
            t, sets = f.closing(rows)
            nt = len(t)
            st['closing'] += nt
            st['multi_set'] += nt > 1
            if len(rows) > nt:
                C = f.inside(c)
                rk = 0
                if len(C):
                    Q = complement(t)
                    _, T, _, info = f.local(C, c, rows, Q, True)
                    rk = info['rk']
                    st['cut'] += info['cut'] > 0
                    if info.get('svmin', 1) < st['least_row_sv']:
                        st['least_row_sv'] = info['svmin']
                        st['least_row_cell'] = dict(level=int(cells[e][0]), children=len(c), sets=nt, functions=len(C), smin=info['smin'])
                    if rk:
                        st['most_restoring'] = max(st['most_restoring'], float(np.linalg.norm(f.Dx_part(C, c, T), 2)))
                    st['cutmax'] = max(st['cutmax'], info['cut'])
                    TI.append(np.repeat(C, len(rows)))
                    TJ.append(np.tile(rows, len(C)))
                    TV.append(T.ravel())
                if rk < len(rows) - nt:
                    st['short'] += 1
                    st['short_rows'] += len(rows) - nt - rk
            crow.append(list(range(nr, nr + nt)))
            for i in range(nt):
                for j, r in enumerate(rows):
                    if t[i, j]:
                        RI.append(nr), RJ.append(r), RV.append(t[i, j])
                        rowof[r] = nr
                mean.append(True), wt.append(sum(f.wt[r] for r in sets[i]))
                nr += 1
        nfr = f.G.shape[0]
        Tt = sp.csr_matrix((np.concatenate(TV), (np.concatenate(TI), np.concatenate(TJ))), (f.n, nfr)) if TV else sp.csr_matrix((f.n, nfr))
        R = sp.csr_matrix((RV, (RI, RJ)), (nr, nfr))
        P = (E3 - Tt @ (f.G @ E3)).tocsr()
        P.eliminate_zeros()
        edges = {(min(rowof[i], rowof[j]), max(rowof[i], rowof[j])) for i, j in f.edges}
        edges = sorted((int(i), int(j)) for i, j in edges if i != j)
        cols, D = [], []
        for c in ch:
            if len(c) == 1 and f.cells[c[0]][0] <= Kc:
                pass
            sub = [P[f.cols[i]] for i in c]
            cj = np.unique(np.concatenate([q.indices for q in sub]))
            A = np.concatenate([f.D[i] @ q[:, cj].toarray() for i, q in zip(c, sub)])
            if len(A) > len(cj):
                A = np.linalg.qr(A, mode='r')
            ok = np.abs(A).max(0) > 0
            cols.append(cj[ok])
            D.append(A[:, ok])
        used = np.zeros(cm.n * 3 + nb, bool)
        for c in cols:
            used[c] = True
        st['dropped'] = int((~used).sum())
        if st['dropped']:
            new = np.cumsum(used) - 1
            cols = [new[c] for c in cols]
            P = P[:, used]
        s.Emesh = E
        l = Level(Kc, cells, cols, D, crow, (R @ f.G @ P).tocsr(), np.array(mean), np.array(wt), edges, int(used.sum())).body(nb)
        l.G.data[np.abs(l.G.data) == 0] = 0
        s.lv.append(l)
        s.P.append(P), s.Tt.append(Tt), s.R.append(R)
        st['n_fine'], st['n_coarse'], st['rows_coarse'] = f.n, l.n, nr
        s.stats.append(st)
        log('merge', st)
        return cm

    def patches(s, l, log):
        Sc = l.S.tocsc()
        Sc.sort_indices()
        sup = {tuple(Sc.indices[Sc.indptr[j]:Sc.indptr[j + 1]].tolist()) for j in range(l.n - l.nb)}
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
        out, ncut, cutmax, smin, sdrop, big, empty, short = [], 0, 0, 1.0, 0.0, 0, 0, 0
        for q in sorted(kept):
            C = l.inside(q)
            rows = [r for c in q for r in l.crow[c]]
            t, _ = l.closing(rows)
            Q = complement(t)
            Y, _, parts, info = l.local(C, q, rows, Q)
            ncut += info['cut'] > 0
            cutmax = max(cutmax, info['cut'])
            smin, sdrop, big = min(smin, info['smin']), max(sdrop, info['sdrop']), max(big, len(C))
            short += info['rk'] < len(Q)
            if Y.shape[1] == 0:
                empty += 1
                continue
            out.append((C, Y, parts))
        s.patch.append(out)
        st = dict(K=l.K, cells=len(l.cells), n=l.n, rows=l.G.shape[0], patches=len(out), empty=empty, biggest=big, with_cut=ncut, cutmax=cutmax,
                  smallest_kept=smin, largest_cut=sdrop, short_rowrank=short)
        s.stats.append(st)
        log('patches', st)

    # ---- tree ----
    def tree(s, g):
        r, xs = g, []
        for l, T, R in zip(s.lv, s.Tt, s.R):
            x = T @ r
            xs.append(x)
            r = R @ (r - l.G @ x)
        x = s.T0 @ r
        for P, xl in zip(s.P[::-1], xs[::-1]):
            x = P @ x + xl
        return x

    def treeT(s, f):
        x, ys = f, []
        for T, P in zip(s.Tt, s.P):
            ys.append(T.T @ x)
            x = P.T @ x
        p = s.T0.T @ x
        for l, T, R, y in zip(s.lv[-2::-1], s.Tt[::-1], s.R[::-1], ys[::-1]):
            p = R.T @ p
            p = p - T.T @ (l.G.T @ p) + y
        return p

    def start(s, G):
        B, pj = s.lv[0].G, s.dc.pj
        x = s.tree(G)
        return x + s.tree(G - pj(B @ x))

    # ---- cycle ----
    def cycle(s, b, i=0):
        l = s.lv[i]
        if i == len(s.lv) - 1:
            C, Y, _ = s.patch[i][0]
            return Y @ (Y.T @ b)
        x = np.zeros_like(b)
        y = np.zeros((l.off[-1], b.shape[1]))
        s.sweep(l, s.patch[i], b, x, y)
        x += s.P[i] @ s.cycle(s.P[i].T @ (b - l.Dty(y)), i + 1)
        y = l.Dx(x)
        s.sweep(l, s.patch[i][::-1], b, x, y)
        return x

    @staticmethod
    def sweep(l, patches, b, x, y):
        D, off = l.D, l.off
        for C, Y, parts in patches:
            r = b[C]
            blk = []
            for c, lc, pc in parts:
                A = D[c][:, lc]
                sl = slice(off[c], off[c + 1])
                blk.append((A, sl, pc))
                r[pc] -= A.T @ y[sl]
            dx = Y @ (Y.T @ r)
            x[C] += dx
            for A, sl, pc in blk:
                y[sl] += A @ dx[pc]

    def bytes(s):
        """bytes kept through the loop, by part."""
        sm = lambda M: M.data.nbytes + M.indices.nbytes + M.indptr.nbytes
        o = dict(roots=sum(d.nbytes for l in s.lv for d in l.D), root_columns=sum(c.nbytes for l in s.lv for c in l.cols),
                 rows=sum(sm(l.G) for l in s.lv), Y=sum(Y.nbytes for p in s.patch for _, Y, _ in p),
                 patch_lists=sum(C.nbytes + sum(a.nbytes + b.nbytes for _, a, b in q) for p in s.patch for C, _, q in p),
                 P=sum(map(sm, s.P)), Tt=sum(map(sm, s.Tt)), R=sum(map(sm, s.R)), T0=s.T0.nbytes)
        # vectors of the loop: U, rr, Z, the old block Q, its D-image, F (n x 6 each), G, p (rows x 6), one
        n, m = s.lv[0].n, s.lv[0].G.shape[0]
        o['vectors'] = 8 * (6 * (5 * n + 2 * m) + m + 6 * s.lv[0].off[-1])
        o['total'] = sum(o.values())
        o['total_in_vectors_of_n'] = o['total'] / (8 * n)
        return o
