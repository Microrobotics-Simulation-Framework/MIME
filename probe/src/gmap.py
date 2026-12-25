"""The scalar graph map for the mean rows, then each leaf's own functions for rows 1..3; its transpose; kept beside the one store of the slot solver
(no second copy of a row). And settle: a map repeated on what it left until rounding."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
import scipy.sparse.linalg as sl


def settle(first, more, size):
    """x = first, then x += more(x) while each addition is under half the one before: repeated to rounding, no size chosen. -> x, times the map was used"""
    x, last, n = first, size(first), 1
    while True:
        d = more(x)
        e = size(d)
        n += 1
        if not e < 0.5 * last:
            return x, n
        x, last = x + d, e


big = lambda d: float(abs(d).max())


class Settled:
    """start / put back / read by a map M (T, Tt, pj) on rows Bx, BTx, each repeated to rounding"""

    def __init__(s, M, Bx, BTx):
        s.M, s.Bx, s.BTx, s.used, s.most = M, Bx, BTx, 0, 0

    def note(s, n):
        s.used += n
        s.most = max(s.most, n)

    def T(s, g):
        M = s.M
        x, n = settle(M.T(g), lambda x: M.T(g - M.pj(s.Bx(x))), lambda d: big(M.pj(s.Bx(d))))
        s.note(n)
        return x

    def read(s, f):
        M = s.M
        p, n = settle(M.pj(M.Tt(f)), lambda p: M.pj(M.Tt(f - s.BTx(p))), big)
        s.note(n)
        return p


class Graph:
    """made from the leaf system before the slot store takes its blocks; attach(S) then reads the rows from the store"""

    def __init__(s, dc):
        nl, n = len(dc.leaves), dc.n
        s.nl, s.n = nl, n
        no = dc.no if hasattr(dc, 'no') else [3 * len(dc.cell(l.k, l.I).ow) for l in dc.leaves]
        own = np.zeros(n, bool)
        for c, q in zip(dc.cols, no):
            own[c[len(c) - q:]] = True
        s.w = np.where(own, 0, 1 / dc.diag)                          # the functions that carry flux between leaves, by their own energy
        r = np.repeat(np.arange(nl), [len(c) for c in dc.cols])
        C = sp.csr_matrix((np.concatenate([b[0] for b in dc.B]), (r, np.concatenate(dc.cols))), (nl, n))
        A = (C @ sp.diags(s.w) @ C.T).tocsr()
        one = 1 / dc.m00
        e = np.array(dc.edges).reshape(-1, 2)
        ns, s.set = cg.connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (nl, nl)), directed=False)
        a = [int(np.nonzero(s.set == k)[0][np.argmax(one[s.set == k])]) for k in range(ns)]      # held at zero: the leaf with the largest diagonal of its joined set
        s.keep = np.setdiff1d(np.arange(nl), a)
        A = A[s.keep][:, s.keep].tocsc()
        q = 1 / np.sqrt(A.diagonal())
        s.q = q[:, None]
        s.lu = sl.splu((sp.diags(q) @ A @ sp.diags(q)).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        s.nnz = int(s.lu.L.nnz)
        s.least_pivot = float(s.lu.U.diagonal().min())
        s.co, s.Q = [], []
        for c, q, D, B in zip(dc.cols, no, dc.D, dc.B):
            co, Do = c[len(c) - q:], D[:, len(c) - q:]
            sc = np.linalg.norm(Do, axis=0)
            _, sv, Vt = np.linalg.svd(Do / sc, full_matrices=False)
            X = (Vt @ (B[1:, len(c) - q:] / sc).T) / sv[:, None]
            a_, b_ = np.linalg.qr(X)
            s.co.append(co.astype(np.int32))
            s.Q.append((Vt.T @ (np.linalg.solve(b_, a_.T).T / sv[:, None])) / sc[:, None])
        s.O = one / np.sqrt(np.bincount(s.set, one**2))[s.set]       # one constant a joined set, scaled to length one
        s.nsets, s.S = ns, None

    def attach(s, S):
        s.S = S

    def pj(s, p):
        p = p.copy()
        c = np.zeros((s.nsets, p.shape[1]))
        np.add.at(c, s.set, s.O[:, None] * p[::4])
        p[::4] -= s.O[:, None] * c[s.set]
        return p

    def solve(s, g):
        lam = np.zeros((s.nl, g.shape[1]))
        lam[s.keep] = s.q * s.lu.solve(s.q * g[s.keep])
        return lam

    def T(s, g):
        S = s.S
        lam = s.solve(g[::4])
        x = np.zeros((s.n, g.shape[1]))
        for i in range(s.nl):
            x[S.cols[i]] += np.multiply.outer(S.rowblk[i][0], lam[i])
        x *= s.w[:, None]
        add = [s.Q[i] @ (g[4 * i + 1:4 * i + 4] - S.rowblk[i][1:] @ x[S.cols[i]]) for i in range(s.nl)]
        for co, a in zip(s.co, add):
            x[co] += a
        return x

    def Tt(s, f):
        S = s.S
        p, f = np.zeros((4 * s.nl, f.shape[1])), f.copy()
        for i in range(s.nl):
            p[4 * i + 1:4 * i + 4] = s.Q[i].T @ f[s.co[i]]
        for i in range(s.nl):
            f[S.cols[i]] -= S.rowblk[i][1:].T @ p[4 * i + 1:4 * i + 4]
        f *= s.w[:, None]
        p[::4] = s.solve(np.stack([S.rowblk[i][0] @ f[S.cols[i]] for i in range(s.nl)]))
        return p

    def factor_bytes(s):
        """both triangles as the library holds them: a number and an index an entry, two pointers and two orders a column"""
        return 2 * 12 * s.nnz + 16 * s.nl

    def touched(s):
        """numbers used in one application, one column"""
        return 2 * s.nnz + s.n + sum(b.size for b in s.S.rowblk[:s.nl]) + sum(q.size for q in s.Q)


class ByRows:
    """the same map in its separate first writing (graph.py), on whole sparse rows: behind the unchanged storage"""

    def __init__(s, g):
        s.g, s.T, s.Tt, s.pj = g, g.T, g.Tt, g.pj


class Tree:
    """the solver's own map through the levels"""

    def __init__(s, S):
        s.T, s.Tt, s.pj = S.tree, S.treeT, S.pj
