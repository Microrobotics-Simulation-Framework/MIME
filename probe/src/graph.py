"""Graph start: one scalar system over the leaves for the mean rows, then each leaf's own functions for its rows 1..3; and its exact transpose.
Works in the block-scaled rows. There the scaled system has a unit diagonal; the raw diagonal is one_i^2 (one_i = 1 / m00_i)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
import scipy.sparse.linalg as sl


class Failed(Exception):
    pass


class Graph:
    def __init__(s, dc, B, anchor='largest', carriers=None, plant=None):
        nl, n = len(dc.leaves), dc.n
        s.nl, s.n, s.B, s.BT = nl, n, B, B.T.tocsr()
        no = [3 * len(dc.cell(l.k, l.I).ow) for l in dc.leaves]
        own = np.zeros(n, bool)
        for c, q in zip(dc.cols, no):
            own[c[len(c) - q:]] = True
        s.own = own
        s.w = np.where(own, 0, 1 / dc.diag)
        if carriers is not None:                                    # control only: fewer carriers
            s.w = np.where(carriers, s.w, 0)
        r0 = np.arange(0, 4 * nl, 4)
        s.r0, s.rm = r0, np.setdiff1d(np.arange(4 * nl), r0)
        s.C0 = B[r0]
        if plant is not None:                                       # control only: one leaf's row of the carrier scaled
            f = np.ones(nl)
            f[plant[0]] += plant[1]
            s.C0 = (sp.diags(f) @ s.C0).tocsr()
        s.C0T = s.C0.T.tocsr()
        s.S = (s.C0 @ sp.diags(s.w) @ s.C0T).tocsr()
        s.one = 1 / dc.m00
        e = np.array(dc.edges).reshape(-1, 2)
        ns, s.set = cg.connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (nl, nl)), directed=False)
        s.nsets = ns
        if anchor == 'largest':
            a = [int(np.nonzero(s.set == k)[0][np.argmax(s.one[s.set == k])]) for k in range(ns)]
        else:                                                       # comparison only: 'first' leaf, or 'smallest' diagonal
            a = [int(np.nonzero(s.set == k)[0][0 if anchor == 'first' else np.argmin(s.one[s.set == k])]) for k in range(ns)]
        s.anchor = a
        s.keep = np.setdiff1d(np.arange(nl), a)
        A = s.S[s.keep][:, s.keep].tocsc()
        q = 1 / np.sqrt(A.diagonal())
        s.q = q[:, None]
        A = (sp.diags(q) @ A @ sp.diags(q)).tocsc()
        s.A = A
        try:
            s.lu = sl.splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        except RuntimeError as x:
            raise Failed(str(x))
        s.piv = s.lu.U.diagonal()
        s.symmetric = bool((s.lu.perm_r == s.lu.perm_c).all())
        if not (s.piv > 0).all():
            raise Failed('pivot %.1e' % s.piv.min())
        # own part: least-energy own combination for the leaf's three rows
        I, J, V, s.koo = [], [], [], 1.0
        for i, (c, q, D) in enumerate(zip(dc.cols, no, dc.D)):
            co, Do = c[len(c) - q:], D[:, len(c) - q:]
            sc = np.linalg.norm(Do, axis=0)
            U, sv, Vt = np.linalg.svd(Do / sc, full_matrices=False)
            s.koo = min(s.koo, float(sv[-1] / sv[0]))
            R = dc.B[i][1:, len(c) - q:]
            X = (Vt @ (R / sc).T) / sv[:, None]
            a_, b_ = np.linalg.qr(X)
            Q = (Vt.T @ (np.linalg.solve(b_, a_.T).T / sv[:, None])) / sc[:, None]
            I.append(np.repeat(co, 3)), J.append(np.tile(np.arange(3 * i, 3 * i + 3), q)), V.append(Q.ravel())
        s.Q = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, 3 * nl))
        s.QT = s.Q.T.tocsr()
        s.Bm = B[s.rm]
        s.BmT = s.Bm.T.tocsr()
        s.lam = 0.0
        O = np.zeros((4 * nl, ns))
        O[4 * np.arange(nl), s.set] = s.one
        s.O = O / np.linalg.norm(O, axis=0)

    def pj(s, p):
        """one constant a joined set removed"""
        return p - s.O @ (s.O.T @ p)

    def solve(s, g0):
        lam = np.zeros((s.nl, g0.shape[1]))
        lam[s.keep] = s.q * s.lu.solve(s.q * g0[s.keep])
        return lam

    def T(s, g):
        lam = s.solve(g[s.r0])
        s.lam = max(s.lam, float(abs(lam).max()))
        u = s.w[:, None] * (s.C0T @ lam)
        return u + s.Q @ (g[s.rm] - s.Bm @ u)

    def Tt(s, f):
        p = np.zeros((4 * s.nl, f.shape[1]))
        pm = s.QT @ f
        p[s.rm] = pm
        p[s.r0] = s.solve(s.C0 @ (s.w[:, None] * (f - s.BmT @ pm)))
        return p

    def start(s, G, passes=2):
        u = s.T(G)
        for _ in range(passes - 1):
            u = u + s.T(G - s.B @ u)
        return u

    def read(s, f, passes=2):
        p = s.Tt(f)
        for _ in range(passes - 1):
            p = p + s.Tt(f - s.BT @ p)
        return p

    def size(s):
        sm = lambda M: M.data.nbytes + M.indices.nbytes + M.indptr.nbytes
        nz = int(s.lu.L.nnz)
        # the factor is symmetric: L alone is needed; an index is 4 bytes, a number 8
        return dict(system_nnz=int(s.A.nnz), factor_nnz=nz, factor_a_leaf=nz / s.nl, factor_bytes=12 * nz + 4 * s.nl, own_bytes=sm(s.Q), carrier_bytes=sm(s.C0) + 8 * int((~s.own).sum()),
                    touched_a_pass=2 * nz + int(s.C0.nnz) + int(s.Bm.nnz) + int(s.Q.nnz), leaves=s.nl)
