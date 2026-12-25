"""The same solver state held compactly: each distinct cell root once and triangular, patch factors trapezoidal, transfers without their identity part,
rows and restoring maps as dense blocks without indices. Same maps up to rounding."""
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from loop import RAUG


def packed(R):
    """rows of an upper trapezoid, end to end"""
    m, n = R.shape
    return np.concatenate([R[i, i:] for i in range(m)]) if m else np.zeros(0)


def unpack(v, m, n):
    A = np.zeros((m, n))
    A[~np.tri(m, n, -1, dtype=bool)] = v
    return A


def tri(A):
    return np.linalg.qr(A, mode='r')


class CL:
    pass


class Compact:
    def __init__(s, sv, f32=False, E=None, put=False):
        """E: plain transfers (scalar, one a merge): the corrected transfer is then applied as E - T G E. put: rows of each cycle's output are put back by the tree."""
        s.put = put
        s.Es = E
        dc = sv.dc
        s.one = dc.one.copy()
        s.roots, s.shape, s.G, s.lv = [], [], [], []
        s.stat = dict(shared=0, own=0, permuted_not_equal=0)
        ty = np.float32 if f32 else np.float64
        for i, l in enumerate(sv.lv):
            c = CL()
            c.n, c.nr, c.K = l.n, l.G.shape[0], l.K
            c.root = np.zeros(len(l.cells), np.int32)
            c.cols, c.row0 = [], np.zeros(len(l.cells) + 1, np.int32)
            up = {}
            if i:
                P = sv.P[i - 1]
                f = sv.lv[i - 1]
                at = {q: j for j, q in enumerate(f.cells)}
            for e, q in enumerate(l.cells):
                rows = l.crow[e]
                assert rows == list(range(rows[0], rows[0] + len(rows))) if rows else True
                assert rows[0] == c.row0[e]
                c.row0[e + 1] = c.row0[e] + len(rows)
                j = at.get(q) if i else None
                if j is not None:
                    fc = s.lv[i - 1].cols[j]
                    sub = P[fc]
                    if sub.nnz == len(fc) and (np.diff(sub.indptr) == 1).all() and (sub.data == 1).all():
                        cj = sub.indices.astype(np.int32)
                        o = np.argsort(cj)
                        r = s.lv[i - 1].root[j]
                        if len(cj) == len(l.cols[e]) and (cj[o] == l.cols[e]).all():
                            c.root[e] = r
                            c.cols.append(cj)
                            s.stat['shared'] += 1
                            continue
                    s.stat['permuted_not_equal'] += 1
                R = tri(l.D[e])
                g = np.zeros((len(rows), len(l.cols[e])))
                ex = l.G[rows]
                so = np.argsort(l.cols[e])
                p = so[np.minimum(np.searchsorted(l.cols[e], ex.indices, sorter=so), len(so) - 1)]
                nz = ex.data != 0
                assert (l.cols[e][p] == ex.indices)[nz].all()
                rr = np.repeat(np.arange(len(rows)), np.diff(ex.indptr))
                g[rr[nz], p[nz]] = ex.data[nz]
                c.root[e] = len(s.roots)
                c.cols.append(l.cols[e].astype(np.int32))
                s.roots.append(packed(R))
                s.shape.append(R.shape)
                s.G.append(g)
                s.stat['own'] += 1
            c.off = np.cumsum([0] + [s.shape[r][0] for r in c.root])
            c.patch = []
            for C, Y, parts in sv.patch[i]:
                R = tri(Y.T)
                c.patch.append((C.astype(np.int32), np.array([q[0] for q in parts], np.int32), packed(R).astype(ty), R.shape))
            if i + 1 < len(sv.lv):
                P, T = sv.P[i], sv.Tt[i].tocsr()
                c.E = None
                if E is not None and E[i].shape[1] * 3 == P.shape[1]:
                    c.E = sp.csr_matrix((E[i].data, E[i].indices.astype(np.int32), E[i].indptr.astype(np.int32)), E[i].shape)
                one = np.diff(P.indptr) == 1
                ip = P.indptr[:-1]
                same = one.copy()
                same[one] = P.data[ip[one]] == 1
                c.same_f = np.nonzero(same)[0].astype(np.int32)
                c.same_c = P.indices[ip[same]].astype(np.int32)
                c.rest = np.nonzero(~same)[0].astype(np.int32)
                Q = P[c.rest]
                Q.eliminate_zeros()
                c.P = sp.csr_matrix((Q.data, Q.indices.astype(np.int32), Q.indptr.astype(np.int32)), Q.shape)
                if c.E is not None:
                    del c.P, c.same_f, c.same_c, c.rest
                c.T = []
                k = np.diff(T.indptr)
                left = set(np.nonzero(k)[0].tolist())
                R = sv.R[i]
                c.R = sp.csr_matrix((R.data, R.indices.astype(np.int32), R.indptr.astype(np.int32)), R.shape)
                done = {}
                for fi in sorted(left):
                    ro = T.indices[T.indptr[fi]:T.indptr[fi + 1]]
                    # the merged cell of a restoring row: its coarse cell
                    done.setdefault(int(sv.lv[i + 1].K * 0 + s._par(sv, i, ro[0])), []).append(fi)
                for e, fs in done.items():
                    sub = T[fs]
                    rw = np.unique(sub.indices)
                    c.T.append((np.array(fs, np.int32), rw.astype(np.int32), sub[:, rw].toarray()))
            s.lv.append(c)
        s.T0 = sv.T0
        s.Es = None
        s.n = s.lv[0].n

    @staticmethod
    def _par(sv, i, r):
        l = sv.lv[i]
        if not hasattr(l, 'cell_of_row'):
            l.cell_of_row = np.zeros(l.G.shape[0], int)
            for j, q in enumerate(l.crow):
                l.cell_of_row[q] = j
        k, I = l.cells[l.cell_of_row[r]]
        Kc = l.K - 1
        if not hasattr(l, 'pid'):
            l.pid = {}
        a = (k, I) if k <= Kc else (Kc, tuple(x >> (k - Kc) for x in I))
        return l.pid.setdefault(a, len(l.pid))

    def A(s, r):
        return unpack(s.roots[r], *s.shape[r])

    def Dx(s, c, x):
        return np.concatenate([s.A(r) @ x[q] for r, q in zip(c.root, c.cols)])

    def Dty(s, c, y):
        o = np.zeros((c.n,) + y.shape[1:])
        for e, (r, q) in enumerate(zip(c.root, c.cols)):
            o[q] += s.A(r).T @ y[c.off[e]:c.off[e + 1]]
        return o

    def Gx(s, c, x):
        return np.concatenate([s.G[r] @ x[q] for r, q in zip(c.root, c.cols)])

    def Gtx(s, c, p):
        o = np.zeros((c.n,) + p.shape[1:])
        for e, (r, q) in enumerate(zip(c.root, c.cols)):
            o[q] += s.G[r].T @ p[c.row0[e]:c.row0[e + 1]]
        return o

    def Px(s, c, x):
        if c.E is not None:
            z = (c.E @ x.reshape(c.E.shape[1], -1)).reshape((c.n,) + x.shape[1:])
            return z - s.Tx(c, s.Gx(c, z))
        o = np.zeros((c.n,) + x.shape[1:])
        o[c.same_f] = x[c.same_c]
        o[c.rest] = c.P @ x
        return o

    def Ptx(s, c, x):
        if c.E is not None:
            z = x - s.Gtx(c, s.Ttx(c, x))
            return (c.E.T @ z.reshape(c.E.shape[0], -1)).reshape((3 * c.E.shape[1],) + x.shape[1:])
        o = c.P.T @ x[c.rest]
        np.add.at(o, c.same_c, x[c.same_f])
        return o

    def Tx(s, c, r):
        o = np.zeros((c.n,) + r.shape[1:])
        for C, w, T in c.T:
            o[C] += T @ r[w]
        return o

    def Ttx(s, c, x):
        o = np.zeros((c.nr,) + x.shape[1:])
        for C, w, T in c.T:
            o[w] += T.T @ x[C]
        return o

    def tree(s, g):
        r, xs = g, []
        for c in s.lv[:-1]:
            x = s.Tx(c, r)
            xs.append(x)
            r = c.R @ (r - s.Gx(c, x))
        x = s.T0 @ r
        for c, xl in zip(s.lv[-2::-1], xs[::-1]):
            x = s.Px(c, x) + xl
        return x

    def treeT(s, f):
        x, ys = f, []
        for i, c in enumerate(s.lv[:-1]):
            ys.append(s.Ttx(c, x))
            x = s.Ptx(c, x)
        p = s.T0.T @ x
        for c, y in zip(s.lv[-2::-1], ys[::-1]):
            p = c.R.T @ p
            p = p - s.Ttx(c, s.Gtx(c, p)) + y
        return p

    def pj(s, p):
        return p - np.multiply.outer(s.one, s.one @ p)

    def start(s, G):
        x = s.tree(G)
        return x + s.tree(G - s.pj(s.Gx(s.lv[0], x)))

    def sweep(s, c, patches, b, x, y):
        pos = np.full(c.n, -1, np.int32)
        for C, cs, v, sh in patches:
            pos[C] = np.arange(len(C))
            r = b[C]
            blk = []
            for e in cs:
                p = pos[c.cols[e]]
                lc = np.nonzero(p >= 0)[0]
                A = s.A(c.root[e])[:, lc]
                sl = slice(c.off[e], c.off[e + 1])
                blk.append((A, sl, p[lc]))
                r[p[lc]] -= A.T @ y[sl]
            Y = unpack(v, *sh)
            dx = Y.T @ (Y @ r)
            x[C] += dx
            pos[C] = -1
            for A, sl, pc in blk:
                y[sl] += A @ dx[pc]

    def cycle(s, b, i=0):
        c = s.lv[i]
        if i == len(s.lv) - 1:
            C, _, v, sh = c.patch[0]
            Y = unpack(v, *sh)
            return Y.T @ (Y @ b)
        x, y = np.zeros_like(b), np.zeros((c.off[-1], b.shape[1]))
        s.sweep(c, c.patch, b, x, y)
        q = b - s.Dty(c, y)
        del y
        q = s.Ptx(c, q)
        x += s.Px(c, s.cycle(q, i + 1))
        del q
        y = s.Dx(c, x)
        s.sweep(c, c.patch[::-1], b, x, y)
        if i == 0 and s.put:
            x = x - s.tree(s.pj(s.Gx(c, x)))
        return x

    def parts(s):
        g = lambda ks: [[getattr(l, k) for k in ks if hasattr(l, k)] for l in s.lv]
        return [('roots', s.roots), ('rows', s.G), ('last level map', s.T0), ('patch factors', g(['patch'])), ('transfers', g(['P', 'same_f', 'same_c', 'rest', 'E'])),
                ('restoring maps', g(['T'])), ('row maps', g(['R'])), ('column lists', g(['cols', 'root', 'row0', 'off'])), ('other', s)]

    def touched(s):
        """stored numbers read in one step, by part (one pass of an object = its size)"""
        o = dict(roots=0, rows=0, patch=0, transfers=0, restoring=0)
        rs = [v.size for v in s.roots]
        k = 2 if s.put else 1
        for i, c in enumerate(s.lv):
            D, G = sum(rs[r] for r in c.root), sum(s.G[r].size for r in c.root)
            last = i == len(s.lv) - 1
            o['patch'] += (2 if last else 4) * sum(p[2].size for p in c.patch)
            if i == 0:
                o['roots'] += 3 * D
                o['rows'] += (1 + (2 if s.put else 0)) * G
            if last:
                o['restoring'] += k * s.T0.size
                continue
            for C, cs, v, sh in c.patch:
                for e in cs:
                    m, n = s.shape[c.root[e]]
                    j = np.nonzero(np.isin(c.cols[e], C))[0]
                    o['roots'] += 4 * int(np.minimum(j + 1, m).sum())
            o['roots'] += 2 * D
            T = sum(t[2].size for t in c.T)
            o['restoring'] += k * 2 * T
            o['rows'] += k * G
            if c.E is None:
                o['transfers'] += (2 + k) * (c.P.nnz + len(c.same_f))
            else:
                o['transfers'] += (2 + k) * c.E.nnz * 3
                o['rows'] += (2 + k) * G
                o['restoring'] += (2 + k) * T
        o['total'] = sum(o.values())
        return o


class CSys:
    """what the loop asks of a system, on the compact state"""

    class L:
        pass

    class Op:
        def __init__(s, f):
            s.f = f

        def __matmul__(s, x):
            return s.f(x)

    def __init__(s, c):
        s.sv, s.pj = c, c.pj
        l0 = c.lv[0]
        s.l = CSys.L()
        s.l.n, s.l.off = l0.n, l0.off
        s.l.Dx, s.l.Dty = (lambda x: c.Dx(l0, x)), (lambda y: c.Dty(l0, y))
        s.B, s.BT = CSys.Op(lambda x: c.Gx(l0, x)), CSys.Op(lambda p: c.Gtx(l0, p))

    def norms(s, F, G):
        s.F, s.G = F, G
        s.fn = np.sqrt(((F + RAUG * (s.BT @ G))**2).sum(0) + (G**2).sum(0))

    def resid(s, U, p, KU):
        BU = s.B @ U
        q = s.F - KU - s.BT @ s.pj(p) + RAUG * (s.BT @ (s.G - BU))
        gq = s.G - s.pj(BU)
        w = np.sqrt((q**2).sum(0) + (gq**2).sum(0)) / s.fn
        return float(w.max()), 0.0, float((np.linalg.norm(gq, axis=0) / np.linalg.norm(s.G, axis=0)).max())


def lean_cg(c, F, G, limit=30, stop=1e-10):
    """the same block CG holding only U, the last block Q and one product: products with K cell by cell, the block made orthonormal by two Cholesky passes"""
    l0 = c.lv[0]

    def K(x):
        o = np.zeros_like(x)
        for r, q in zip(l0.root, l0.cols):
            A = c.A(r)
            o[q] += A.T @ (A @ x[q])
        return o
    U, Q, H, t0 = c.start(G), None, [], None
    f = F + RAUG * c.Gtx(l0, G)
    fn = np.sqrt((f**2).sum(0) + (G**2).sum(0))
    for k in range(limit + 1):
        rr = F - K(U)
        E = -U.T @ (F + rr)                                   # -F'U - U'F + U'KU
        p = c.pj(c.treeT(rr))
        rr -= c.Gtx(l0, p)
        gq = G - c.Gx(l0, U)
        q = rr + RAUG * c.Gtx(l0, gq)
        w = float((np.sqrt((q**2).sum(0) + (c.pj(gq)**2).sum(0)) / fn).max())
        H.append(dict(whole=w, rows=float((np.linalg.norm(c.pj(gq), axis=0) / np.linalg.norm(G, axis=0)).max()), E=E))
        del q, gq, p
        if w < stop or k == limit:
            break
        Z = c.cycle(rr)
        t = (rr * Z).sum(0)
        t0 = t if t0 is None else t0
        if (t < 1e-24 * t0).all():
            break
        KZ = K(Z)
        if Q is not None:
            for _ in range(2):
                Z = Z - Q @ (Q.T @ KZ)
                KZ = K(Z)
        Q = None
        for _ in range(2):
            M = Z.T @ KZ
            s = 1 / np.sqrt(np.diag(M))
            R = sla.cholesky(0.5 * (M + M.T) * np.outer(s, s))
            Z = sla.solve_triangular(R, (Z * s).T, trans='T').T
            KZ = K(Z) if _ == 0 else None
        Q, Z = Z, None
        U = U + Q @ (Q.T @ rr)
    return U, H
