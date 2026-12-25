"""The solver's stored form made one cell, one patch at a time: each root, patch factor, transfer block and row block is made, put in its final place and let go.
No matrix of a whole level is formed. Numbers are those of slots.py (stored once, factor made in long doubles) up to rounding. Start, read and corrections by the graph map only."""
import itertools
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cgr
import scipy.sparse.linalg as sl
from disc import Disc, Leaf, LOC, lattice_eval
from geom import G4, near_far
from levels import KCUT, RTOL, complement
from slots import Echelon, Trap, pack


class Factor(Echelon):
    """slots.EchelonLong (R of the QR of Y', in long doubles, rounded once), its reflections applied 16 at a time."""
    __slots__ = ()

    def __init__(s, Y, nb=16):
        A = np.array(Y, np.longdouble)
        n, m = A.shape
        for a in range(0, m, nb):
            e = min(a + nb, m)
            V, T = np.zeros((e - a, m - a), np.longdouble), np.zeros((e - a, e - a), np.longdouble)
            for k in range(a, e):
                i, v = k - a, A[k, k:].copy()
                d = np.sqrt(np.dot(v, v))
                if d == 0:
                    continue
                d = -d if v[0] > 0 else d
                v[0] -= d
                b = np.dot(v, v)
                if b > 0:
                    V[i, i:] = v
                    X = A[k + 1:e, k:]
                    X -= np.multiply.outer(np.dot(X, v) * (2 / b), v)
                    if i:
                        T[:i, i] = -(2 / b) * np.dot(T[:i, :i], np.dot(V[:i, i:], v))
                    T[i, i] = 2 / b
                A[k, k], A[k, k + 1:] = d, 0
            if e < n:
                B = A[e:, a:]
                B -= np.dot(np.dot(np.dot(B, V.T.copy()), T), V)
        Trap.__init__(s, A.T.astype(float))


class Pool:
    """what is kept for good, laid end to end in blocks of 512 KiB with pages of their own, so that scratch leaves no holes between."""

    def __init__(s, size=1 << 19):
        s.size, s.b = size, {}

    def __call__(s, a):
        b, at = s.b.get(a.dtype.char, (None, 0))
        if a.size * 8 > s.size:
            return a.copy(order='K')
        if b is None or at + a.size > len(b):
            b, at = np.empty(s.size // a.itemsize, a.dtype), 0
        s.b[a.dtype.char] = b, at + a.size
        out = b[at:at + a.size].reshape(a.shape, order='F')
        out[...] = a
        return out


class Mesh1(Disc):
    """disc.Disc whose quadrature points and cell functions are made when asked for and not kept."""

    def find_leaves(self):
        r = self.rig
        self.leaves, self.drywet = [], 0
        g1 = G4[0]
        for k in range(r.L + 1):
            h = r.hk(k)
            for J in itertools.product(range(r.n[k]), repeat=3):
                I = tuple(int(r.o[k][d]) + J[d] for d in range(3))
                if r.refined(k, I):
                    continue
                x0 = r.org + h * np.array(I)
                if near_far(x0, h, r.C0)[1] <= 3.0 or near_far(x0, h, r.C1)[0] >= 7.0:
                    continue
                q = r.vol_quad(x0, h)
                if q is None or not q[1].sum() > 0:
                    self.drywet += 1
                    continue
                lf = Leaf()
                lf.k, lf.I, lf.x0, lf.h, lf.q, lf.vol = k, I, x0, h, None, float(q[1].sum())
                pn, px = q[0].min(0), q[0].max(0)
                e = (px - pn) * g1 / (1 - 2 * g1)
                lf.a = np.maximum(x0, pn - e)
                lf.l = np.minimum(x0 + h, px + e) - lf.a
                lf.md = (((q[0] - x0) / h) * q[1][:, None]).sum(0) / lf.vol
                self.leaves.append(lf)
        self.leafid = {(lf.k, lf.I): i for i, lf in enumerate(self.leaves)}

    def cell(self, k, I):
        if len(self.cf) > 16:
            self.cf.clear()
        return super().cell(k, I)

    def leaf(self, il, edges, D0):
        """one leaf's root, load part, raw rows and data, as disc.Disc.assemble makes them; its shared keys (sorted) and number of own functions."""
        r, lf = self.rig, self.leaves[il]
        s2, gV = math.sqrt(2), r.gradV()
        cf = self.cell(lf.k, lf.I)
        gsh, gow = self.gather(lf.k, lf.I)
        keys = sorted({kk for g in gsh for kk, _ in g})
        loc = {kk: i for i, kk in enumerate(keys)}
        ns, no = len(gsh), len(gow)
        H = np.zeros((ns + no, len(keys) + no))
        for i, g in enumerate(gsh):
            for kk, w_ in g:
                H[i, loc[kk]] = w_
        H[ns:, len(keys):] = np.eye(no)
        H3 = np.kron(H, np.eye(3))
        nloc = ns + no
        P, W = r.vol_quad(lf.x0, lf.h)[:2]
        w, gw, qs, gq = r.fields(P)
        v, g = lattice_eval(lf.x0, lf.h, P, True)
        ov, og = cf.own_eval(P, True)
        f = np.concatenate([v[:, cf.sh], ov], 1)
        sq = np.sqrt(W)[:, None]
        GR = [sq * (w[:, None] * np.concatenate([g[d][:, cf.sh], og[d]], 1) + gw[:, d:d + 1] * f) for d in range(3)]
        Vp = r.V(P)
        LG = [[sq * (gq[:, d:d + 1] * Vp[:, c] + qs[:, None] * gV[d, c]) for c in range(3)] for d in range(3)]
        M = np.concatenate(GR + [LG[d][c] for d in range(3) for c in range(3)], 1)
        if len(M) > M.shape[1]:
            M = np.linalg.qr(M, mode='r')
        n0 = len(M)
        GR = [M[:, d * nloc:(d + 1) * nloc] for d in range(3)]
        LG = [[M[:, 3 * nloc + 6 * (3 * d + c):3 * nloc + 6 * (3 * d + c) + 6] for c in range(3)] for d in range(3)]
        S = np.zeros((6 * n0, 3 * nloc + 6))
        for i in range(3):
            S[i * n0:(i + 1) * n0, i:3 * nloc:3] = s2 * GR[i]
            S[i * n0:(i + 1) * n0, 3 * nloc:] = s2 * LG[i][i]
            j = (i + 1) % 3
            b = slice((3 + i) * n0, (4 + i) * n0)
            S[b, j:3 * nloc:3] = GR[i]
            S[b, i:3 * nloc:3] = GR[j]
            S[b, 3 * nloc:] = LG[i][j] + LG[j][i]
        R = np.linalg.qr(S, mode='r')
        m = 3 * nloc
        Dl, Lf = R[:m, :m], R[:m, m:]
        D0 += R[:, m:].T @ R[:, m:]
        Br, gg = np.zeros((4, m)), np.zeros((4, 6))
        vf = (w * W) @ f
        for d in range(3):
            Br[d + 1, d::3] -= vf / lf.h
        meets = near_far(lf.x0, lf.h, r.C0)[0] <= 3.0
        wall = near_far(lf.x0, lf.h, r.C1)[1] > 7.0
        sh_q = (lambda q: q) if not meets else (lambda q: q - 1)
        both = meets and wall
        if both:
            vq = np.einsum('nct,nc->nt', Vp, gq) * W[:, None]
            xl = (P - lf.x0) / lf.h - lf.md
            for d in range(3):
                gg[d + 1] = (xl[:, d:d + 1] * vq).sum(0)
        else:
            for d in range(3):
                gg[d + 1] = -(Vp[:, d] * (sh_q(qs) * W)[:, None]).sum(0) / lf.h
        for d in range(3):
            for s in (0, 1):
                y = lf.x0.copy()
                y[d] += s * lf.h
                nb = list(lf.I)
                nb[d] += 2 * s - 1
                nb = tuple(nb)
                sg = 2 * s - 1
                if r.in_region(lf.k, nb) and r.refined(lf.k, nb):
                    sq4 = []
                    for a_ in (0, 1):
                        for b_ in (0, 1):
                            z = y.copy()
                            z[(d + 1) % 3] += a_ * lf.h / 2
                            z[(d + 2) % 3] += b_ * lf.h / 2
                            sq4.append((z, lf.h / 2))
                else:
                    sq4 = [(y, lf.h)]
                wetw = 0.0
                for z, side in sq4:
                    (Pf, Wf), (Pb, Wbd) = r.face_quad(z, side, d)
                    if len(Wf):
                        wetw += Wf.sum()
                        ww, _, qf, _ = r.fields(Pf)
                        fv = lattice_eval(lf.x0, lf.h, Pf)[:, cf.sh]
                        Q = np.concatenate([np.ones((len(Pf), 1)), (Pf - lf.x0) / lf.h - lf.md], 1)
                        Br[:, d:3 * ns:3] += sg * (Q * (Wf * ww)[:, None]).T @ fv
                        Vn = r.V(Pf)[:, d]
                        if both:
                            gg[0] += sg * (Wf * qf) @ Vn
                        else:
                            gg += sg * (Q * (Wf * sh_q(qf))[:, None]).T @ Vn
                    if both and len(Wbd):
                        gg[0] += sg * Wbd @ r.V(Pb)[:, d]
                if len(sq4) == 1 and wetw > 0:
                    if r.in_region(lf.k, nb):
                        j = self.leafid.get((lf.k, nb))
                    else:
                        kk, nn = lf.k, nb
                        j = None
                        while kk > 0 and j is None:
                            kk, nn = kk - 1, tuple(i >> 1 for i in nn)
                            j = self.leafid.get((kk, nn))
                    if j is not None:
                        edges.add((min(il, j), max(il, j)))
        return keys, no, Dl @ H3, Lf, Br @ H3, -gg


class Visit:
    """what one level keeps: touched cells T, the slots F of their functions, patches (slots, cells, factor), new slots N,
    merged cells M: (cell id, fine slots C, block P[C, functions of the cell]), and the few other rows of P."""
    __slots__ = ('K', 'T', 'F', 'patches', 'N', 'M', 'A2', 'J2', 'P2')


class Cells:
    def __init__(s, rig, hook=lambda name: None):
        s.hook, s.stats, s.refactored, s.store = hook, [], 0, Pool()
        dc = s.dc = Mesh1(rig)
        hook('mesh')
        s.leaves()
        hook('leaves')
        s.graph()
        hook('graph')
        K, cells = rig.L, [(l.k, l.I) for l in dc.leaves]
        dc.leaves = dc.leafid = None
        ids = list(range(s.nl))
        s.count(ids)
        s.lv, s.at = [], (K, cells, ids)
        while K > dc.kmin:
            v = Visit()
            v.K = K
            s.patches(K, cells, ids, v)
            hook('patches %d' % K)
            cells, ids = s.merge(K, cells, ids, v)
            s.lv.append(v)
            K -= 1
            s.at = K, cells, ids
            hook('merge to %d' % K)
        C = np.unique(np.concatenate([s.cols[i] for i in ids]))
        rows = [r for i in ids for r in s.rowid[i].tolist()]
        Y, _, info = s.local(C, ids, len(rows), complement(s.closing(rows)[0]))
        s.last_slots, s.last, s.last_info = C.astype(np.int32), Factor(Y), info
        del Y
        used = set(range(s.nl)).union(*[v.T.tolist() for v in s.lv])
        for i in range(len(s.roots)):                               # read again only where a patch touches the cell
            if i not in used:
                s.roots[i] = None
        del s.rowblk[s.nl:]
        s.dc = s.rowid = s.loc = s.pt = s.adj = s.mean = s.wt = s.nsup = s.hook = s.at = s.store = None
        s.pos, s.mark, s.skip = np.full(s.ns, -1, np.int32), np.full(s.ns, -1, np.int32), None
        hook('last')

    # ---- leaves: two passes, one leaf at a time ----
    def leaves(s):
        dc = s.dc
        nl = s.nl = len(dc.leaves)
        s.roots, s.cols, s.loc, s.rowblk, s.rowid, s.pt = [], [], [], [], [], {}
        s.own = np.zeros((nl, 2), np.int32)                         # first own slot, number of own slots
        D0, edges, ng = np.zeros((6, 6)), set(), 0
        top = 81 * nl
        diag, F, G, aside = np.zeros(top), np.zeros((top // 2, 6)), np.zeros((4 * nl, 6)), {}
        for i in range(nl):
            keys, no, D, L, B, G[4 * i:4 * i + 4] = dc.leaf(i, edges, D0)
            g = []
            for kk in keys:
                if kk not in s.pt:
                    s.pt[kk] = ng
                    ng += 1
                g.append(s.pt[kk])
            g += range(ng, ng + no)
            s.own[i] = 3 * ng, 3 * no
            ng += no
            g = np.array(g, np.int32)
            c = (g[:, None] * 3 + np.arange(3)).ravel()
            if 3 * ng > len(F):
                F = np.concatenate([F, np.zeros((len(F) // 4 + 300, 6))])
            np.add.at(diag, c, (D**2).sum(0))
            F[c] -= D.T @ L
            o, new = s.put(D, c)
            if new:
                aside[i] = D[:, len(c) - 3 * no:].copy()
            s.loc.append(g)
            s.rowblk.append(s.store(B[:, o]))
            s.rowid.append(np.arange(4 * i, 4 * i + 4, dtype=np.int32))
        s.n = s.ns = 3 * ng
        s.nr = 4 * nl
        s.F, s.D0, diag = F[:s.n].copy(), 0.5 * (D0 + D0.T), diag[:s.n].copy()
        del F
        assert (diag > 0).all(), 'a function without energy'
        m00, s.lift = np.zeros(nl), []
        for i in range(nl):                                         # the rows' block scale needs the whole diagonal
            c, (a, q) = s.cols[i], s.own[i]
            g = (s.loc[i][:, None] * 3 + np.arange(3)).ravel()
            w = np.argsort(c)
            w = w[np.searchsorted(c, g, sorter=w)]                  # slots back in the order of the leaf's functions
            ns, Bw = len(c) - q, s.rowblk[i][:, w]
            Do = aside.pop(i) if i in aside else s.roots[i].full()[:, w[ns:]]
            sc = np.linalg.norm(Do, axis=0)
            U, sv, Vt = np.linalg.svd(Do / sc, full_matrices=False)
            root = np.concatenate([(Bw[:, :ns] / np.sqrt(diag[g[:ns]])).T, (Vt @ (Bw[:, ns:] / sc).T) / sv[:, None]])
            cs = np.linalg.norm(root, axis=0)
            R = np.linalg.qr(root / cs, mode='r')
            R = R * np.sign(np.diag(R))[:, None]
            M = np.linalg.inv(R).T / cs
            m00[i] = M[0, 0]
            s.rowblk[i][...] = M @ s.rowblk[i]
            G[4 * i:4 * i + 4] = M @ G[4 * i:4 * i + 4]
            X = (Vt @ ((M @ Bw)[1:, ns:] / sc).T) / sv[:, None]     # least-energy own combination for rows 1..3
            a_, b_ = np.linalg.qr(X)
            s.lift.append(s.store((Vt.T @ (np.linalg.solve(b_, a_.T).T / sv[:, None])) / sc[:, None]))
        s.scal = 1 / m00
        one = np.zeros(4 * nl)
        one[::4] = 1 / m00
        s.one = one / np.linalg.norm(one)
        s.G = s.pj(G)
        s.w = 1 / diag
        for a, q in s.own:
            s.w[a:a + q] = 0
        s.edges = edges
        s.mean, s.wt = [j % 4 == 0 for j in range(4 * nl)], np.zeros(4 * nl)
        s.wt[::4] = 1 / m00**2
        s.wt = s.wt.tolist()
        s.join(edges, lambda i: 4 * i)

    def join(s, edges, f):
        s.adj = {}
        for i, j in edges:
            s.adj.setdefault(f(i), set()).add(f(j))
            s.adj.setdefault(f(j), set()).add(f(i))

    def put(s, D, slots):
        R, o, new = pack(D)
        s.refactored += new
        R.a = s.store(R.a)
        s.roots.append(R)
        s.cols.append(s.store(np.asarray(slots)[o].astype(np.int32)))
        return o, new

    # ---- the graph map: one factor over the leaves ----
    def graph(s):
        nl = s.nl
        p = np.cumsum([0] + [len(c) for c in s.cols])
        C0 = sp.csr_matrix((np.concatenate([b[0] for b in s.rowblk]), np.concatenate(s.cols), p), (nl, s.n))
        C0.eliminate_zeros()
        C0.sort_indices()
        S = (C0 @ sp.diags(s.w) @ C0.T).tocsr()
        del C0
        e = np.array(sorted(s.edges)).reshape(-1, 2)
        s.edges = None
        k, at = cgr.connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (nl, nl)), directed=False)
        s.anchor = [int(np.nonzero(at == j)[0][np.argmax(s.scal[at == j])]) for j in range(k)]
        assert k == 1, 'several joined sets'
        s.keep = np.setdiff1d(np.arange(nl), s.anchor)
        A = S[s.keep][:, s.keep].tocsc()
        q = 1 / np.sqrt(A.diagonal())
        s.q = q[:, None]
        A = (sp.diags(q) @ A @ sp.diags(q)).tocsc()
        lu = sl.splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        assert (lu.perm_r == lu.perm_c).all(), 'the factor is not symmetric'
        s.perm, s.piv, s.L = lu.perm_c.copy(), lu.U.diagonal()[:, None], sp.csc_array(lu.L)      # U = diag(piv) L': one triangle is enough
        s.L.sum_duplicates()
        assert (s.piv > 0).all(), 'pivot'
        s.scal = None

    def solve(s, g):
        lam = np.zeros((s.nl, g.shape[1]))
        x = np.empty((len(s.keep), g.shape[1]))
        x[s.perm] = s.q * g[s.keep]
        x = sl.spsolve_triangular(s.L, x, lower=True, unit_diagonal=True, overwrite_A=True, overwrite_b=True) / s.piv
        x = sl.spsolve_triangular(s.L.T, x, lower=False, unit_diagonal=True, overwrite_A=True, overwrite_b=True)
        lam[s.keep] = s.q * x[s.perm]
        return lam

    def T(s, g):
        """flows that meet the rows' data g."""
        lam = s.solve(g[::4])
        u = np.zeros((s.n, g.shape[1]))
        for i in range(s.nl):
            u[s.cols[i]] += np.multiply.outer(s.rowblk[i][0], lam[i])
        u *= s.w[:, None]
        for i, (a, q) in enumerate(s.own):
            u[a:a + q] += s.lift[i] @ (g[4 * i + 1:4 * i + 4] - s.rowblk[i][1:] @ u[s.cols[i]])
        return u

    def Tt(s, f):
        """its exact transpose."""
        p, x = np.zeros((4 * s.nl, f.shape[1])), f.copy()
        for i, (a, q) in enumerate(s.own):
            p[4 * i + 1:4 * i + 4] = z = s.lift[i].T @ f[a:a + q]
            x[s.cols[i]] -= s.rowblk[i][1:].T @ z
        x *= s.w[:, None]
        r = np.empty((s.nl, f.shape[1]))
        for i in range(s.nl):
            r[i] = s.rowblk[i][0] @ x[s.cols[i]]
        p[::4] = s.solve(r)
        return p

    def start(s, G):
        u = s.T(G)
        return u + s.T(G - s.Bx(u))

    def read(s, f):
        p = s.Tt(f)
        return p + s.Tt(f - s.BTx(p))

    # ---- levels, one patch and one cell at a time ----
    def count(s, ids):
        """how many cells of the level each slot lives on"""
        s.nsup = np.zeros(s.ns, np.int32)
        for i in ids:
            s.nsup[s.cols[i]] += 1

    def inside(s, ids):
        if len(ids) == 1:
            c = s.cols[ids[0]]
            return np.sort(c[s.nsup[c] == 1])
        u, k = np.unique(np.concatenate([s.cols[c] for c in ids]), return_counts=True)
        return u[k == s.nsup[u]]

    def closing(s, rows):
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
                        seen.add(j), comp.append(j), st.append(j)
            v = np.zeros(len(rows))
            for j in comp:
                v[where[j]] = np.sqrt(s.wt[j])
            T.append(v / np.linalg.norm(v))
            sets.append(sorted(comp))
        return np.array(T).reshape(len(T), len(rows)), sets

    def local(s, C, ids, nrow, Q, restore=False):
        """levels.Level.local, roots and rows read from the cells' own blocks."""
        n, A, g, at = len(C), [], np.zeros((nrow, len(C))), 0
        for i in ids:
            c = s.cols[i]
            p = np.minimum(np.searchsorted(C, c), n - 1)
            k = np.nonzero(C[p] == c)[0]
            p = p[k]
            b = s.rowblk[i]
            g[at:at + len(b), p] = b[:, k]
            at += len(b)
            if len(k):
                a = np.zeros((s.roots[i].m, n))
                a[:, p] = s.roots[i].full()[:, k]
                A.append(a)
        A = np.concatenate(A)
        if len(A) < n:
            A = np.concatenate([A, np.zeros((n - len(A), n))])
        c = np.linalg.norm(A, axis=0)
        c = 1 / np.where(c > 0, c, 1)
        A *= c
        A = np.linalg.qr(A, mode='r')
        _, sa, Vt = np.linalg.svd(A)
        del A
        keep = sa > KCUT * sa[0]
        F = c[:, None] * (Vt[keep].T / sa[keep])
        info = dict(n=n, cut=int((~keep).sum()), smin=float(sa[keep][-1] / sa[0]), rk=0)
        if len(Q) == 0:
            return F, np.zeros((n, nrow)), info
        U, sv, Vm = np.linalg.svd((Q @ g) @ F)
        rk = info['rk'] = int((sv > RTOL * sv[0]).sum()) if len(sv) and sv[0] > 0 else 0
        T = F @ (Vm[:rk].T / sv[:rk]) @ (U[:, :rk].T @ Q) if restore else None
        return None if restore else F @ Vm[rk:].T, T, info

    def patches(s, K, cells, ids, v):
        r = np.repeat(np.arange(len(ids), dtype=np.int32), [len(s.cols[i]) for i in ids])
        f = np.concatenate([s.cols[i] for i in ids])
        r = r[np.lexsort((r, f))]
        f = np.cumsum(s.nsup[s.nsup > 0])
        sup = {tuple(r[a:b].tolist()) for a, b in zip(np.concatenate([[0], f[:-1]]), f)}
        kept, by = [], {}
        for q in sorted(sup, key=lambda t: (-len(t), t)):
            fs = frozenset(q)
            if any(fs <= o for o in by.get(q[0], ())):
                continue
            kept.append(q)
            for c in q:
                by.setdefault(c, []).append(fs)
        del sup, by
        if K > 0:
            kept = [q for q in kept if any(cells[c][0] == K for c in q)]
        v.patches, touched, st = [], set(), dict(K=K, cells=len(cells), n=int((s.nsup > 0).sum()), empty=0, cutmax=0, smallest_kept=1.0)
        for q in sorted(kept):
            q = [ids[c] for c in q]
            C = s.inside(q)
            rows = [r for i in q for r in s.rowid[i].tolist()]
            Y, _, info = s.local(C, q, len(rows), complement(s.closing(rows)[0]))
            st['cutmax'], st['smallest_kept'] = max(st['cutmax'], info['cut']), min(st['smallest_kept'], info['smin'])
            if Y.shape[1] == 0:
                st['empty'] += 1
                continue
            touched.update(q)
            W = Factor(Y)
            W.a = s.store(W.a)
            v.patches.append((s.store(C.astype(np.int32)), s.store(np.array(q, np.int32)), W))
        at = {i: j for j, i in enumerate(ids)}
        v.T = np.array(sorted(touched, key=at.get), np.int32)
        st['patches'] = len(v.patches)
        s.stats.append(st)

    def shapes(s, q, kids, names, st):
        """values of the functions of coarse cell q in the functions of its children: scalar slots of the children, keys of q's shared functions, matrix."""
        dc, (k, I) = s.dc, q
        r = dc.rig
        csh, cow = dc.gather(k, I)
        cc = dc.cell(k, I)
        ck = sorted({kk for a in csh for kk, _ in a})
        lk = {kk: i for i, kk in enumerate(ck)}
        H = np.zeros((len(csh), len(ck)))
        for i, a in enumerate(csh):
            for kk, w in a:
                H[i, lk[kk]] = w
        nk, nc = len(ck), len(ck) + len(cow)

        def values(X):
            ph = lattice_eval(cc.x0, cc.h, X)
            v = np.zeros((len(X), nc))
            v[:, :nk] = ph[:, cc.sh] @ H
            nz = np.abs(ph[:, cc.ow]).sum(1) > 0
            if len(cc.ow) and nz.any():
                v[np.ix_(nz, range(nk, nc))] = cc.own_eval(X[nz])
            return v
        f = np.unique(np.concatenate([s.loc[i] for i in kids]))
        E, shown = np.zeros((len(f), nc)), False
        gs = [sorted({kk for a in dc.gather(*c)[0] for kk, _ in a}) for c in names]
        pts = {kk: g for i, ks in zip(kids, gs) for kk, g in zip(ks, s.loc[i])}
        if pts:
            v = values(r.org + r.hk(r.L) / 2 * np.array([kk[1:] for kk in pts], float))
            E[np.searchsorted(f, list(pts.values()))] = v
            shown = len(cow) > 0 and np.abs(v[:, nk:]).max() > 0
        for i, c, ks in zip(kids, names, gs):
            fc = dc.cell(*c)
            v = fc.T_own() @ values(fc.x0 + LOC[fc.ow] * 0.5 * fc.h)
            if len(kids) == 1 and len(cow) and not shown:
                T = cc.into_child(fc)
                st['case_c1' if T is None else 'case_b'] += 1
                if T is not None:
                    v[:, nk:] = T
            E[np.searchsorted(f, s.loc[i][len(ks):])] = v
        return f, ck, E

    def merge(s, K, cells, ids, v):
        Kc = K - 1
        par = {}
        for i, (k, I) in enumerate(cells):
            q = (k, I) if k <= Kc else (Kc, tuple(a >> (k - Kc) for a in I))
            par.setdefault(q, []).append(i)
        new_cells = sorted(par)
        st = dict(K=K, to=Kc, merged=0, short=0, case_b=0, case_c1=0)
        todo, rowof, inner = {}, {}, np.zeros(s.ns, bool)
        for e, q in enumerate(new_cells):                           # which functions a merged cell keeps to itself
            c = par[q]
            if cells[c[0]] == q:
                continue
            kids = [ids[i] for i in c]
            rows = [r for i in kids for r in s.rowid[i].tolist()]
            t, sets = s.closing(rows)
            new = np.arange(s.nr, s.nr + len(t), dtype=np.int32)
            s.nr += len(t)
            C = s.inside(kids) if len(rows) > len(t) else np.zeros(0, np.int32)
            inner[C] = True
            for i in range(len(t)):
                s.mean.append(True), s.wt.append(sum(s.wt[r] for r in sets[i]))
                rowof.update({r: int(new[i]) for r, x in zip(rows, t[i]) if x})
            todo[e] = (kids, [cells[i] for i in c], t, new)
            st['merged'] += 1
        ns0, pt, done = s.ns, {}, np.zeros(s.ns, bool)
        v.M, new_ids, R2, J2, V2, A2, touched = [], [], [], [], [], [], set(v.T.tolist())
        for e, q in enumerate(new_cells):
            if e not in todo:
                new_ids.append(ids[par[q][0]])
                continue
            kids, names, t, new = todo.pop(e)
            f, ck, E = s.shapes(q, kids, names, st)
            g = []
            for kk in ck:                                           # a point function keeps its slot unless a merged cell changed it
                b = pt.get(kk)
                if b is None:
                    b = s.pt.get(kk)
                    if b is None or s.nsup[3 * b:3 * b + 3].max() == 0 or inner[3 * b:3 * b + 3].any():
                        b, s.ns = s.ns // 3, s.ns + 3
                    pt[kk] = b
                g.append(b)
            no = E.shape[1] - len(ck)
            g = np.array(g + list(range(s.ns // 3, s.ns // 3 + no)), np.int32)
            s.ns += 3 * no
            P = np.kron(E, np.eye(3))
            slot = (g[:, None] * 3 + np.arange(3)).ravel()
            at = [3 * np.searchsorted(f, s.cols[i] // 3) + s.cols[i] % 3 for i in kids]
            C = s.inside(kids)
            C = C[inner[C]]
            nrow = t.shape[1]
            GP = np.concatenate([s.rowblk[i] @ P[a] for i, a in zip(kids, at)])
            if len(C):
                _, T, info = s.local(C, kids, nrow, complement(t), True)
                st['short'] += info['rk'] < nrow - len(t)
                pc = 3 * np.searchsorted(f, C // 3) + C % 3
                P[pc] -= T @ GP
                GP = np.concatenate([s.rowblk[i] @ P[a] for i, a in zip(kids, at)])
            else:
                st['short'] += nrow > len(t)
            A = np.concatenate([s.roots[i].full() @ P[a] for i, a in zip(kids, at)])
            if len(A) > A.shape[1]:
                A = np.linalg.qr(A, mode='r')
            ok = np.nonzero(np.abs(A).max(0) > 0)[0]
            o = s.put(A[:, ok], slot[ok])[0]
            ok = ok[o]
            s.rowblk.append(np.asfortranarray((t @ GP)[:, ok]))
            s.rowid.append(new)
            s.loc.append(g)
            new_ids.append(len(s.roots) - 1)
            if len(C):
                v.M.append((new_ids[-1], s.store(C.astype(np.int32)), s.store(P[pc][:, ok])))
            # the other functions of the children that end here, each once
            a = np.unique(np.concatenate([s.cols[i] for i in kids]))
            a = a[~inner[a] & ~done[a] & ~np.isin(a // 3, g)]
            done[a] = True
            p = sp.coo_matrix(P[3 * np.searchsorted(f, a // 3) + a % 3])
            R2.append(p.row + sum(map(len, A2))), J2.append(slot[p.col]), V2.append(p.data), A2.append(a)
            for i in kids:                                          # nothing reads these again
                if i >= s.nl:
                    s.rowblk[i] = None
                    if i not in touched:
                        s.roots[i] = None
                s.loc[i] = None
        A2, J2 = np.concatenate(A2), np.concatenate(J2)
        v.J2, j = np.unique(J2, return_inverse=True)
        v.P2 = sp.csr_matrix((np.concatenate(V2), (np.concatenate(R2), j)), (len(A2), len(v.J2)))
        v.A2, v.J2 = A2.astype(np.int32), v.J2.astype(np.int32)
        v.N = np.array([ns0, s.ns], np.int32)
        F = [s.cols[i] for i in v.T] + [v.A2] + [m[1] for m in v.M]
        v.F = np.unique(np.concatenate(F)).astype(np.int32)
        s.count(new_ids)
        assert not s.nsup[v.A2].any(), 'a function both ended and passed on'
        s.pt = {kk: b for kk, b in list(s.pt.items()) + list(pt.items()) if s.nsup[3 * b:3 * b + 3].any() and not (b < len(inner) // 3 and inner[3 * b:3 * b + 3].any())}
        ed = {(rowof.get(i, i), rowof.get(j, j)) for i, a in s.adj.items() for j in a if i < j}
        s.join({(i, j) for i, j in ed if i != j}, lambda i: i)
        st.update(cells=len(new_cells), new_slots=s.ns - ns0)
        s.stats.append(st)
        return new_cells, new_ids

    # ---- the leaf system, one leaf at a time ----
    def pj(s, p):
        return p - np.multiply.outer(s.one, s.one @ p)

    def KE(s, x):
        """K x and x'K x."""
        out, E = np.zeros_like(x), np.zeros((x.shape[1],) * 2)
        for i in range(s.nl):
            D, c = s.roots[i].full(), s.cols[i]
            y = D @ x[c]
            E += y.T @ y
            out[c] += D.T @ y
        return out, E

    def tri(s, x):
        """triangle of the QR of D x, a few leaves at a time."""
        R = np.zeros((0, x.shape[1]))
        for a in range(0, s.nl, 32):
            R = np.linalg.qr(np.concatenate([R] + [s.roots[i].full() @ x[s.cols[i]] for i in range(a, min(a + 32, s.nl))]), mode='r')
        return R

    def Dx(s, x):
        return np.concatenate([s.roots[i].full() @ x[s.cols[i]] for i in range(s.nl)])

    def Bx(s, x):
        out = np.empty((4 * s.nl, x.shape[1]))
        for i in range(s.nl):
            out[4 * i:4 * i + 4] = s.rowblk[i] @ x[s.cols[i]]
        return out

    def BTx(s, p):
        out = np.zeros((s.n,) + p.shape[1:])
        for i in range(s.nl):
            out[s.cols[i]] += s.rowblk[i].T @ p[4 * i:4 * i + 4]
        return out

    # ---- cycle ----
    def cycle(s, b):
        bg, xg = np.zeros((s.ns, b.shape[1])), np.zeros((s.ns, b.shape[1]))
        bg[:s.n] = b
        s.visit(0, bg, xg)
        del bg
        return xg[:s.n].copy()

    def visit(s, i, bg, xg):
        if i == len(s.lv):
            xg[s.last_slots] = s.last.apply(bg[s.last_slots])
            return
        v, pos = s.lv[i], s.pos
        b = bg[v.F]
        x, out = np.zeros_like(b), np.zeros_like(b)
        pos[v.F] = np.arange(len(v.F))
        s.sweep(v, v.patches, b, x, out)
        np.subtract(b, out, out)
        bg[v.F] = out
        pos[v.F] = -1
        del out
        bg[v.N[0]:v.N[1]] = 0
        for e, C, B in v.M:
            bg[s.cols[e]] += B.T @ bg[C]
        bg[v.J2] += v.P2.T @ bg[v.A2]
        s.visit(i + 1, bg, xg)
        for e, C, B in v.M:
            xg[C] = B @ xg[s.cols[e]]
        xg[v.A2] = v.P2 @ xg[v.J2]
        pos[v.F] = np.arange(len(v.F))
        x += xg[v.F]
        s.sweep(v, v.patches[::-1], b, x, None)
        xg[v.F] = x
        pos[v.F] = -1

    def sweep(s, v, patches, b, x, out):
        """patches in turn. A cell's image y = D x lives from the first patch that touches the cell to the last;
        out (first sweep, x from zero): gathers D'y when a cell is done."""
        if s.skip == v.K:
            return
        mark, pos, left, Y = s.mark, s.pos, {}, {}
        for _, cs, _ in patches:
            for c in cs.tolist():
                left[c] = left.get(c, 0) + 1
        for C, cs, W in patches:
            Cl = pos[C]
            r = b[Cl]
            mark[C] = np.arange(len(C))
            blk = []
            for c in cs.tolist():
                D, cols = s.roots[c].full(), s.cols[c]
                p = mark[cols]
                k = np.nonzero(p >= 0)[0]
                A, p = D[:, k], p[k]
                if c not in Y:
                    Y[c] = np.zeros((len(D), b.shape[1])) if out is not None else D @ x[pos[cols]]
                r[p] -= A.T @ Y[c]
                blk.append((c, A, p))
            mark[C] = -1
            dx = W.apply(r)
            x[Cl] += dx
            for c, A, p in blk:
                Y[c] += A @ dx[p]
                left[c] -= 1
                if left[c] == 0:
                    y = Y.pop(c)
                    if out is not None:
                        out[pos[s.cols[c]]] += s.roots[c].full().T @ y


def loop(S, limit=45, stop=1e-10, RA=100.0):
    """the block loop with the graph's start, read and corrections put back; no image D x of the whole system is formed."""
    F, G, pj, nr = S.F, S.G, S.pj, np.linalg.norm
    fn = np.sqrt(((F + RA * S.BTx(G))**2).sum(0) + (G**2).sum(0))
    ng = nr(G, axis=0)
    U, Q, KQ, H = S.start(G), None, None, []
    for k in range(limit + 1):
        rr, E = S.KE(U)
        np.subtract(F, rr, rr)
        c = F.T @ U
        E = S.D0 - c - c.T + E
        p = pj(S.read(rr))
        rr -= S.BTx(p)
        g = G - S.Bx(U)
        q = S.BTx(RA * g - (pj(p) - p))
        q += rr
        g = pj(g)
        w = float((np.sqrt((q**2).sum(0) + (g**2).sum(0)) / fn).max())
        del q
        H.append(dict(whole=w, rows=float((nr(g, axis=0) / ng).max()), E=(E + E.T) / 2, asym=float(nr(E - E.T) / 2 / nr(E))))
        if w < stop or k == limit or not np.isfinite(w):
            break
        Z = S.cycle(rr)
        Z -= S.T(pj(S.Bx(Z)))
        if Q is not None:
            for _ in range(2):
                Z -= Q @ (KQ.T @ Z)
        R = S.tri(Z)
        t = nr(R, axis=0)
        Q = KQ = None
        Z /= t
        Q = np.linalg.solve((R / t).T, Z.T).T
        del Z
        KQ = S.KE(Q)[0]
        U += Q @ (Q.T @ rr)
        del rr
    f = lambda t: next((i for i, x in enumerate(H) if x['whole'] < t), None)
    return dict(count8=f(1e-8), count10=f(1e-10), floor=min(x['whole'] for x in H), whole=[x['whole'] for x in H], rows=[x['rows'] for x in H]), H, U
