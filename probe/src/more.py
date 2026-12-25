"""Two more solvers on the unchanged leaf system: the block loop started, read and repaired by the graph map; and the penalty with multiplier.
Levels, transfers and patch supports are those of levels.py. The measures are those of loop.py (true residual, true rows)."""
import types
import numpy as np
from graph import Graph
from levels import Level, Solver, leaf_level, KCUT, complement
from loop import Sys, RAUG

nr = np.linalg.norm


class Sys2(Sys):
    """the same measures; the absolute values of the roots are made when needed instead of kept (same arithmetic)"""

    def norms(s, F, G):
        s.aBT = abs(s.BT)
        s.F, s.G = F, G
        s.fn = np.sqrt(((F + RAUG * (s.BT @ G))**2).sum(0) + (G**2).sum(0))

    def resid(s, U, p, KU):
        s.aD = (abs(d) for d in s.l.D)
        return Sys.resid(s, U, p, KU)


def make_graph(dc, B, **k):
    q = types.SimpleNamespace(leaves=[types.SimpleNamespace(k=i, I=0) for i in range(len(dc.cells))], n=dc.n, cell=lambda i, _: dc.mesh.fn[i], cols=dc.cols,
                              diag=dc.diag, m00=dc.m00, edges=[e for e in dc.edges if e[0] != e[1]], D=dc.D, B=dc.B)
    return Graph(q, B, **k)


def going(H, k, limit, stop=1e-10, rows=1e-10, flat=14):
    """go on? ends when both measures are met, at the limit, on a number that is not finite, or when `flat` steps brought no new least whole residual (economy only)"""
    w = [h['whole'] for h in H]
    if (w[-1] < stop and H[-1]['rows'] < rows) or k >= limit or not np.isfinite(w[-1]):
        return False
    return len(w) - 1 - int(np.argmin(w)) < flat


def settle(first, more, size):
    """x = first, then x += more(x) as long as each addition is under half the one before: repeated to rounding, no size chosen"""
    x, n = first, 1
    last = size(first)
    while True:
        d = more(x)
        e = size(d)
        if not e < 0.5 * last:
            return x, n
        x, last, n = x + d, e, n + 1


def graph_cg(S, F, G, g, mode, limit=60, log=None, settled=False):
    """mode 'meet': the rows are met again after each step, U + T(G - B U); mode 'back': each correction is put back, z - T(B z); 'both'.
    settled: every use of the map (start, read, repair) is repeated on what it left until rounding, instead of two passes and one."""
    sv, pj = S.sv, S.pj
    T, start, read, n = g.T, g.start, g.read, []
    if settled:
        def T(b):
            x, m = settle(g.T(b), lambda x: g.T(b - pj(S.B @ x)), lambda d: abs(pj(S.B @ d)).max())
            n.append(m)
            return x
        start = T

        def read(f):
            return settle(pj(g.Tt(f)), lambda p: pj(g.Tt(f - S.BT @ p)), lambda d: abs(d).max())[0]
    S.norms(F, G)
    U = start(G)
    Q = DQ = None
    H = []
    k = 0
    while True:
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = pj(read(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        E = -F.T @ U
        E = E + E.T + DU.T @ DU
        q = p.T @ (pj(S.B @ U) - G)
        H.append(dict(whole=w, scaled=sc, rows=rows, E=E, R=-F.T @ U - G.T @ p, M=E + q + q.T, norm=nr(DU, axis=0)))
        if log:
            log('  step %2d whole %.2e scaled %.2e rows %.1e' % (k, w, sc, rows))
        if not going(H, k, limit):
            break
        Z = sv.cycle(rr)
        if mode != 'meet':
            Z = Z - T(pj(S.B @ Z))
        DZ = S.l.Dx(Z)
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z = Z - Q @ a
                DZ = DZ - DQ @ a
        s = nr(DZ, axis=0)
        DQ, r = np.linalg.qr(DZ / s)
        Q = np.linalg.solve(r.T, (Z / s).T).T
        U = U + Q @ (Q.T @ rr)
        if mode != 'back':
            U = U + T(G - pj(S.B @ U))
        k += 1
    H[0]['passes'] = max(n, default=0)
    return U, p, H


class Whole(Solver):
    """levels and transfers of Solver; patches of K + r B'B without row conditions; every level's energy is the leaf's through the transfers,
    also where a merge could not reach a row (that row is then carried on in the merged cell's root)"""

    def __init__(s, dc, r, log=print):
        s.dc, s.r = dc, r
        s.lv, s.P, s.Tt, s.R, s.patch, s.stats, s.al, s.extra = [leaf_level(dc)], [], [], [], [], [], [], [{}]
        s.wrap(s.lv[0], {})
        dc.D = s.lv[0].D
        mesh = dc.mesh
        while s.lv[-1].K > dc.kmin:
            mesh = s.merge(mesh, log)
        s.Tt, s.R = [], []                                            # only the build needs them
        for i, l in enumerate(s.lv[:-1]):
            s.wholes(i, s.supports(l), log)
        s.wholes(len(s.lv) - 1, [tuple(range(len(s.lv[-1].cells)))], log)
        for l in s.lv[1:]:
            l.S = l.G = None
        s.last = s.stats[-1]

    def rows_of(s, l, e, C):
        """dense rows of cell e in the functions C (sorted)"""
        g = np.zeros((len(l.crow[e]), len(C)))
        for k, q in enumerate(l.crow[e]):
            a, b = l.G.indptr[q], l.G.indptr[q + 1]
            j, v = l.G.indices[a:b], l.G.data[a:b]
            at = np.minimum(np.searchsorted(C, j), len(C) - 1)
            ok = C[at] == j
            g[k, at[ok]] = v[ok]
        return g

    def wrap(s, l, extra):
        """roots of K + r B'B a cell, the rows first; l.D becomes a view of its lower part"""
        D, sr = [], np.sqrt(s.r)
        for e, c in enumerate(l.cols):
            o = np.argsort(c)
            g = np.zeros((len(l.crow[e]), len(c)))
            g[:, o] = s.rows_of(l, e, c[o])
            top = [sr * g]
            if e in extra:
                x = np.zeros((len(extra[e][1]), len(c)))
                x[:, o[np.searchsorted(c[o], extra[e][0])]] = extra[e][1]
                top.append(sr * x)
            m = sum(map(len, top))
            D.append(np.concatenate(top + [l.D[e]]))
            l.D[e] = D[-1][m:]
        q = types.SimpleNamespace(D=D, cols=l.cols, n=l.n, off=np.cumsum([0] + [len(d) for d in D]))
        q.Dx = types.MethodType(Level.Dx, q)
        q.Dty = types.MethodType(Level.Dty, q)
        s.al.append(q)

    def merge(s, fm, log):
        f = s.lv[-1]
        cm = Solver.merge(s, fm, log)
        l, P, st, old, new = s.lv[-1], s.P[-1], s.stats[-1], s.extra[-1], {}
        if old or st['short']:
            _, ch = fm.coarsen()
            short = {h['cell'] for h in st.get('hard', []) if h['rk'] < h['rows'] - h['nt']}
            for e, c in enumerate(ch):
                X = [np.asarray(old[i][1] @ P[old[i][0]].toarray()) for i in c if i in old]
                if repr(l.cells[e]) in short:
                    rows = [r for i in c for r in f.crow[i]]
                    X.append(complement(f.closing(rows)[0]) @ (f.G[rows] @ P).toarray())
                if X:
                    X = np.concatenate(X)
                    j = np.nonzero(abs(X).max(0) > 0)[0]
                    if len(j):
                        new[e] = (j, X[:, j])
            st['carried'] = {repr(l.cells[e]): float(abs(x).max()) for e, (_, x) in new.items()}
        s.extra.append(new)
        s.wrap(l, new)
        return cm

    @staticmethod
    def supports(l):
        """the patch supports, as Solver.patches chooses them"""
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
        return sorted(kept)

    def wholes(s, i, kept, log):
        l, ex = s.lv[i], s.extra[i]
        out, ncut, smin, sdrop, big = [], 0, 1.0, 0.0, 0
        for q in kept:
            C = l.inside(q)
            A, parts = l.root(C, q)
            n = len(C)
            if len(A) < n:
                A = np.concatenate([A, np.zeros((n - len(A), n))])
            c = 1 / nr(A, axis=0)
            _, sa, Vt = np.linalg.svd(np.linalg.qr(A * c, mode='r'))
            keep = sa > KCUT * sa[0]
            Fk = c[:, None] * (Vt[keep].T / sa[keep])
            g = [s.rows_of(l, e, C) for e in q]
            for e in q:
                if e in ex:
                    x = np.zeros((len(ex[e][1]), n))
                    at = np.minimum(np.searchsorted(C, ex[e][0]), n - 1)
                    ok = C[at] == ex[e][0]
                    x[:, at[ok]] = ex[e][1][:, ok]
                    g.append(x)
            _, sg, Vg = np.linalg.svd(np.concatenate(g) @ Fk)
            t = np.zeros(len(Vg))
            t[:len(sg)] = sg**2
            out.append((C, Fk @ (Vg.T / np.sqrt(1 + s.r * t)), parts))
            ncut += int((~keep).sum())
            smin, sdrop, big = min(smin, float(sa[keep][-1] / sa[0])), max(sdrop, float(sa[~keep][0] / sa[0]) if (~keep).any() else 0.0), max(big, n)
        s.patch.append(out)
        s.stats.append(dict(K=l.K, cells=len(l.cells), n=l.n, patches=len(out), biggest=big, cut=ncut, smallest_kept=smin, largest_cut=sdrop))
        log('whole patches', s.stats[-1])

    def cycle(s, b, i=0):
        l = s.al[i]
        x, y = np.zeros_like(b), np.zeros((l.off[-1], b.shape[1]))
        if i == len(s.al) - 1:
            C, Y, _ = s.patch[i][0]
            return Y @ (Y.T @ b)
        Solver.sweep(l, s.patch[i], b, x, y)
        x += s.P[i] @ s.cycle(s.P[i].T @ (b - l.Dty(y)), i + 1)
        y = l.Dx(x)
        Solver.sweep(l, s.patch[i][::-1], b, x, y)
        return x

    def bytes(s):
        sm = lambda M: M.data.nbytes + M.indices.nbytes + M.indptr.nbytes
        n, m, nm = s.lv[0].n, s.lv[0].G.shape[0], s.dc.geo.nm
        o = dict(roots=sum(d.nbytes for l in s.al for d in l.D), root_columns=sum(c.nbytes for l in s.lv for c in l.cols), rows=sm(s.lv[0].G),
                 Y=sum(Y.nbytes for p in s.patch for _, Y, _ in p), patch_lists=sum(C.nbytes + sum(a.nbytes + b.nbytes for _, a, b in q) for p in s.patch for C, _, q in p),
                 P=sum(map(sm, s.P)), vectors=8 * (nm * (5 * n + 2 * m) + m + nm * s.lv[0].off[-1]))
        o['total'] = sum(o.values())
        return o


def multiplier_cg(S, F, G, limit=90, eta=1e-3, log=None):
    """block conjugate gradients on K + r B'B; the multiplier moves when a step's energy is under eta^2 of that gained since it last moved"""
    sv, pj, l, B, BT = S.sv, S.pj, S.l, S.B, S.BT
    r = sv.r
    sr = np.sqrt(r)
    S.norms(F, G)
    U, p = np.zeros_like(F), np.zeros_like(G)
    Q = DQ = None
    H, moved, k, got, e = [], [], 0, 0., None
    root = lambda X: np.concatenate([l.Dx(X), sr * pj(B @ X)])
    while True:
        DU = l.Dx(U)
        KU = l.Dty(DU)
        V = pj(B @ U) - G
        P = p + r * V
        w, sc, rows = S.resid(U, P, KU)
        E = -F.T @ U
        E = E + E.T + DU.T @ DU
        q = P.T @ V
        H.append(dict(whole=w, scaled=sc, rows=rows, E=E, R=-F.T @ U - G.T @ P, M=E + q + q.T, norm=nr(DU, axis=0)))
        if log:
            log('  step %2d whole %.2e scaled %.2e rows %.1e rounds %d' % (k, w, sc, rows, len(moved)))
        if not going(H, k, limit):
            break
        rr = F - KU - BT @ P
        if k and (e < eta**2 * got).all():
            p, Q, got = P, None, 0.
            moved.append(k)
            rr = rr - r * (BT @ V)
        Z = sv.cycle(rr)
        DZ = root(Z)
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z = Z - Q @ a
                DZ = DZ - DQ @ a
        s = nr(DZ, axis=0)
        DQ, t = np.linalg.qr(DZ / s)
        Q = np.linalg.solve(t.T, (Z / s).T).T
        t = Q.T @ rr
        U = U + Q @ t
        e = (t**2).sum(0)
        got = got + e
        k += 1
    return U, P, H, moved
