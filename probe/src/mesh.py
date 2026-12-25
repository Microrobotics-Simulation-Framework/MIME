"""Graded lattice (octree) with cells split by connected bits of fluid; functions of every solver level; leaf system."""
import itertools
import math
import numpy as np
from cellfn import CellFn, LOC, NB26, lattice_eval, lag


class Tree:
    """cells (k, I) of the box org + h0*[0,n); period in z if per; split while larger than lam; neighbours differ by one level."""

    def __init__(s, geo, h0, n, org, L, lam, per):
        s.geo, s.h0, s.n, s.org, s.L, s.per = geo, h0, tuple(n), np.array(org, float), L, per
        kmin = 0
        while max(s.n[d] / 2.0**(-kmin) for d in range(3)) > 2 and not (per and s.n[2] % 2**(1 - kmin)):
            kmin -= 1
        s.kmin = kmin
        s.split = set()
        cur = list(itertools.product(*[range(m) for m in s.n]))
        for k in range(L):
            h = s.hk(k)
            X = s.org + h * (np.array(cur, float).reshape(-1, 3) + 0.5)
            want = lam(X, h) < h * (1 - 1e-9) if len(cur) else []
            new = [I for I, w in zip(cur, want) if w and s.wet(k, I)]
            for I in new:
                s.split.add((k, I))
            cur = [tuple(2 * I[d] + c[d] for d in range(3)) for I in new for c in itertools.product((0, 1), repeat=3)]
        st = sorted(s.split, key=lambda t: -t[0])
        while st:                                                     # one level between neighbours, corners too
            nxt = []
            for k, I in st:
                if k == 0:
                    continue
                for v in NB26:
                    J = s.wrap(k, tuple(I[d] + v[d] for d in range(3)))
                    if J is None:
                        continue
                    q = (k - 1, tuple(i >> 1 for i in J))
                    if q not in s.split and s.wet(*q):
                        s.split.add(q)
                        nxt.append(q)
            st = nxt

    def hk(s, k):
        return s.h0 / 2.0**k

    def wet(s, k, I):
        """cheap: the box reaches into the tube."""
        x, h = s.org + s.hk(k) * np.array(I), s.hk(k)
        L = x[:2] - [s.geo.ax, s.geo.ay]
        if math.hypot(max(L[0], -L[0] - h, 0), max(L[1], -L[1] - h, 0)) >= 1:
            return False
        return s.per or (x[2] < s.geo.cap1 and x[2] + h > s.geo.cap0)

    def nk(s, k):
        return tuple(m * 2**k if k >= 0 else max(1, -(-m // 2**(-k))) for m in s.n)

    def wrap(s, k, I):
        n = s.nk(k)
        z = I[2] % n[2] if s.per else I[2]
        return (I[0], I[1], z) if 0 <= I[0] < n[0] and 0 <= I[1] < n[1] and 0 <= z < n[2] else None

    def leaves(s):
        out = []
        for I in itertools.product(*[range(m) for m in s.n]):
            st = [(0, I)]
            while st:
                k, J = st.pop()
                if (k, J) in s.split:
                    st += [(k + 1, tuple(2 * J[d] + c[d] for d in range(3))) for c in itertools.product((1, 0), repeat=3)]
                elif s.wet(k, J):
                    out.append((k, J))
        return sorted(out)


class Mesh:
    """cells (k, I, c), a box and a set of neighbours each; numbered scalar functions; local expressions."""

    def __init__(s, tree, cells, box, edges, split):
        s.tree, s.cells, s.box, s.edges, s.split = tree, cells, box, edges, split
        s.adj = [set() for _ in cells]
        for a, b in edges:
            if a != b:
                s.adj[a].add(b)
                s.adj[b].add(a)
        s.at = {}
        for i, (k, I, c) in enumerate(cells):
            s.at.setdefault((k, I), []).append(i)
        L = tree.L
        s.K = max(k for k, _, _ in cells)
        s.kl = min(k for k, _, _ in cells)
        nz = tree.n[2] * 2**(L + 1)
        s.nz = nz
        # points -> cells that touch them
        s.pt = [None] * len(cells)
        touch, comp = {}, {}
        for i, (k, I, c) in enumerate(cells):
            q = 2**(L - k)
            P = (2 * np.array(I) + LOC) * q
            if tree.per:
                P[:, 2] %= nz
            s.pt[i] = [tuple(p) for p in P.tolist()]
        for i in range(len(cells)):
            for p in s.pt[i]:
                if p not in touch:
                    touch[p] = s.touching(p)
        s.idx, s.pos = {}, []
        s.comp = {}
        for p, cs in touch.items():
            for g in (s.comps(cs) if split else [sorted(cs)]):
                key = (p, g[0])
                for c in g:
                    s.comp[c, p] = (key, g)
        if split and Mesh.tie:
            s.tied = s.tie_copies()
        s.fn = [None] * len(cells)
        s.expr = [None] * len(cells)
        s.exprs = {}
        # a node that a finer neighbour's value hangs on is shared too, though no other cell may touch it
        used = set()
        for i in range(len(cells)):
            for p in s.pt[i]:
                e = s.express(i, p)
                if len(e) > 1:
                    used.update(e)
        for i, (k, I, c) in enumerate(cells):
            sh = np.zeros(27, bool)
            ex = []
            for j, p in enumerate(s.pt[i]):
                key, g = s.comp[i, p]
                # shared: another cell, or the same one again by the period
                sh[j] = len(g) > 1 or key in used or (tree.per and s.pt[i].count(p) > 1)
            for j in np.nonzero(sh)[0]:
                ex.append(s.express(i, s.pt[i][j]))
            ow = [('o', i, m) for m in range(27 - int(sh.sum()))]
            for e in ex:
                for kk in e:
                    s.idx.setdefault(kk, len(s.idx))
            for kk in ow:
                s.idx[kk] = len(s.idx)
            lo, hi = box[i]
            h = tree.hk(k)
            s.fn[i] = CellFn(k, I, tree.org + h * np.array(I), h, sh, lo, hi - lo)
            s.expr[i] = (ex, ow)
        s.nf = len(s.idx)

    tie = True

    def tie_copies(s):
        """Two copies of a lattice node are one when a finer node hangs on both: a value hanging on the cells C and C' has one trace only if the
        nodes that carry it, on the face or edge the two cells share, are the same unknowns. So a copy belongs to a connected part of the fluid in
        the node's whole SUPPORT, finer cells that hang on it included, not only in the cells that touch it. A yes or no of the cells; repeated until nothing joins."""
        L, tree = s.tree.L, s.tree
        par = {}

        def find(a):
            while par.get(a, a) != a:
                a = par[a]
            return a
        parts = {}
        for (c, p), (key, g) in s.comp.items():
            parts[key] = set(g)
        n = 0
        while True:
            more = False
            for key in sorted(k for k in parts if find(k) == k):
                if find(key) != key:                                  # joined to another in this pass
                    continue
                p = key[0]
                big = [c for c in sorted(parts[key]) if p not in s.pt[c]]
                if len(big) < 2:
                    continue
                on = {}                                               # node -> copies that carry the value at p
                for c in big:
                    k, I, _ = s.cells[c]
                    q = 2**(L - k)
                    f = []
                    for d in range(3):
                        t = p[d] - 2 * I[d] * q
                        if d == 2 and tree.per:
                            t %= s.nz
                        f.append(lag(np.array([t / (2 * q)]))[0])
                    for j in range(27):
                        if f[0][LOC[j, 0]] * f[1][LOC[j, 1]] * f[2][LOC[j, 2]]:
                            v = s.pt[c][j]
                            on.setdefault(v, set()).add(find(s.comp[c, v][0]))
                for v, ks in on.items():
                    ks = sorted({find(a) for a in ks})
                    for b in ks[1:]:
                        par[b] = ks[0]
                        parts[ks[0]] |= parts.pop(b)
                        n += 1
                        more = True
            if not more:
                break
        if n:
            whole = {k: sorted(v) for k, v in parts.items()}
            for a, (key, _) in list(s.comp.items()):
                r = find(key)
                s.comp[a] = (r, whole[r])
        return n

    def touching(s, p):
        out = set()
        t, L = s.tree, s.tree.L
        for v in itertools.product((-1, 0), repeat=3):
            J = [p[0] + v[0], p[1] + v[1], p[2] + v[2]]               # in half cells of the finest level
            if t.per:
                J[2] %= s.nz
            if min(J) < 0:
                continue
            for k in range(s.K, s.kl - 1, -1):
                a = L + 1 - k
                q = (k, (J[0] >> a, J[1] >> a, J[2] >> a))
                if q in s.at:
                    out.update(s.at[q])
                    break
        return out

    def comps(s, cs):
        left, out = set(cs), []
        while left:
            a = min(left)
            left.discard(a)
            g, st = [a], [a]
            while st:
                for b in s.adj[st.pop()]:
                    if b in left:
                        left.discard(b)
                        g.append(b)
                        st.append(b)
            out.append(sorted(g))
        return out

    def express(s, i, p):
        """value at point p, seen from cell i, in the free point functions: {key: weight}."""
        key, g = s.comp[i, p]
        if key in s.exprs:
            return s.exprs[key]
        best = None
        for c in g:
            k = s.cells[c][0]
            if p not in s.pt[c] and (best is None or k < s.cells[best][0]):
                best = c
        if best is None:
            r = {key: 1.0}
        else:
            k, I, _ = s.cells[best]
            q = 2**(s.tree.L - k)
            f = []
            for d in range(3):
                t = p[d] - 2 * I[d] * q
                if d == 2 and s.tree.per:
                    t %= s.nz
                f.append(lag(np.array([t / (2 * q)]))[0])
            r = {}
            for j in range(27):
                w = f[0][LOC[j, 0]] * f[1][LOC[j, 1]] * f[2][LOC[j, 2]]
                if w:
                    for kk, v in s.express(best, s.pt[best][j]).items():
                        r[kk] = r.get(kk, 0.0) + w * v
            r = {a: b for a, b in r.items() if b}
        s.exprs[key] = r
        return r

    def local(s, i):
        """(function numbers, matrix local -> numbers) of cell i: rows shared nodes then own functions."""
        ex, ow = s.expr[i]
        ks = sorted({s.idx[k] for e in ex for k in e})
        lk = {k: a for a, k in enumerate(ks)}
        H = np.zeros((len(ex) + len(ow), len(ks) + len(ow)))
        for a, e in enumerate(ex):
            for k, w in e.items():
                H[a, lk[s.idx[k]]] += w
        H[len(ex):, len(ks):] = np.eye(len(ow))
        return np.array(ks + [s.idx[k] for k in ow], int), H

    def coarsen(s):
        """cells of the finest level joined in their parents; -> mesh, children lists"""
        Kc = s.K - 1
        par = {}
        for i, (k, I, c) in enumerate(s.cells):
            if k > Kc:
                par.setdefault((k - 1, tuple(a >> 1 for a in I)), []).append(i)
        items = [((k, I, c), [i]) for i, (k, I, c) in enumerate(s.cells) if k <= Kc]
        for (k, I), ch in par.items():
            gs = s.comps(ch) if s.split else [sorted(ch)]
            items += [((k, I, a), g) for a, g in enumerate(gs)]
        items.sort(key=lambda t: t[0])
        cells, ch = [a for a, _ in items], [b for _, b in items]
        new = {}
        for e, g in enumerate(ch):
            for i in g:
                new[i] = e
        box = [(np.min([s.box[i][0] for i in g], 0), np.max([s.box[i][1] for i in g], 0)) for g in ch]
        edges = sorted({(min(new[a], new[b]), max(new[a], new[b])) for a, b in s.edges if new[a] != new[b]})
        return Mesh(s.tree, cells, box, edges, s.split), ch


class Disc:
    def __init__(s, tree, split=True):
        s.tree, s.geo = tree, tree.geo
        g = s.geo
        s.L, s.kmin = tree.L, tree.kmin
        G1 = g.vr[1][0][0]
        cells, box, s.q, s.lab = [], [], [], []
        s.vol, s.md = [], []
        s.where = {}
        s.twobit = 0
        for k, I in tree.leaves():
            h = tree.hk(k)
            x0 = tree.org + h * np.array(I)
            P, W = g.vol_quad(x0, h)
            if len(W) == 0:
                continue
            la = g.label(P)
            b = g.bits(x0, h, la)
            nb = max(b.values()) + 1
            s.twobit += nb > 1
            if not split:
                b, nb = {v: 0 for v in b}, 1
            at = np.array([b[int(v)] for v in la])
            s.where[k, I] = (len(cells), b)
            for c in range(nb):
                m = at == c
                X, w = P[m], W[m]
                pn, px = X.min(0), X.max(0)
                e = (px - pn) * G1 / (1 - 2 * G1)
                box.append((np.maximum(x0, pn - e), np.minimum(x0 + h, px + e)))
                cells.append((k, I, c))
                s.q.append((X, w))
                s.vol.append(w.sum())
                s.md.append(((X - x0) / h * w[:, None]).sum(0) / w.sum())
        s.cells, s.box = cells, box
        s.h_w = tree.h0
        s.faces()
        s.mesh = Mesh(tree, cells, box, s.edges, split)

    def bit(s, q, la):
        """cell numbers of points with labels la in lattice cell q; -1 if dry."""
        if q not in s.where:
            return np.full(len(la), -1)
        n, b = s.where[q]
        return np.array([n + b[int(v)] if int(v) in b else -1 for v in la])

    def faces(s):
        """every wet face piece once: normal d, points, weights, the cell below, the cell above."""
        t, g = s.tree, s.geo
        s.fl = [[] for _ in s.cells]                                  # cell -> (d, sign, P, W)
        ed, s.lost = {}, 0.0
        for (k, I), _ in s.where.items():
            h = t.hk(k)
            for d in range(3):
                for sg in (0, 1):
                    J = list(I)
                    J[d] += 2 * sg - 1
                    J = t.wrap(k, tuple(J))
                    if J is None or (k, J) in t.split:                # outside, or the finer side does it
                        continue
                    q = (k, J)
                    if q not in s.where:
                        q = next(((a, tuple(i >> (k - a) for i in J)) for a in range(k - 1, -1, -1)
                                  if (a, tuple(i >> (k - a) for i in J)) in s.where), None)
                        if q is None:
                            continue
                    elif sg == 0:                                     # equal cells: once, from the lower one
                        continue
                    x = t.org + h * np.array(I, float)
                    x[d] += sg * h
                    P, W = g.face_quad(x, h, d)
                    if len(W) == 0:
                        continue
                    la = g.label(P)
                    a, b = s.bit((k, I), la), s.bit(q, la)
                    ok = (a >= 0) & (b >= 0)
                    s.lost += W[~ok].sum()
                    # the neighbour sees the points shifted by the period
                    sh = 0.0
                    if t.per and d == 2:
                        sh = -t.n[2] * t.h0 if sg == 1 and J[2] < I[2] or (sg == 1 and t.nk(k)[2] == 1) else 0.0
                        if sg == 0 and J[2] > I[2]:
                            sh = t.n[2] * t.h0
                    for u, v in {(int(i), int(j)) for i, j in zip(a[ok], b[ok])}:
                        m = ok & (a == u) & (b == v)
                        s.fl[u].append((d, 2 * sg - 1, P[m], W[m]))
                        s.fl[v].append((d, 1 - 2 * sg, P[m] + [0, 0, sh], W[m]))
                        e = (min(u, v), max(u, v))
                        ed[e] = ed.get(e, 0.0) + W[m].sum() / h**2
        s.edges, s.area = sorted(ed), ed                              # wet share of the smaller cell's face

    def assemble(s):
        M, t, r, nm = s.mesh, s.tree, s.geo, s.geo.nm
        s.n = 3 * M.nf
        nl = len(s.cells)
        s.cols, s.D, Rl, Bl, gl, no_ = [], [], [], [], [], []
        D0, gV = np.zeros((nm, nm)), r.gradV()
        s2 = math.sqrt(2)
        for il, (k, I, c) in enumerate(s.cells):
            cf = M.fn[il]
            gk, H = M.local(il)
            ns, no = len(cf.sh), len(cf.ow)
            H3 = np.kron(H, np.eye(3))
            nloc = ns + no
            x0, h = cf.x0, cf.h
            P, W = s.q[il]
            w, gw, qs, gq = r.fields(P, s.h_w)
            v, g = lattice_eval(x0, h, P, True)
            ov, og = cf.own_eval(P, True)
            f = np.concatenate([v[:, cf.sh], ov], 1)
            sq = np.sqrt(W)[:, None]
            GR = [sq * (w[:, None] * np.concatenate([g[d][:, cf.sh], og[d]], 1) + gw[:, d:d + 1] * f) for d in range(3)]
            Vp = r.V(P)
            LG = [[sq * (gq[:, d:d + 1] * Vp[:, a] + qs[:, None] * gV[d, a]) for a in range(3)] for d in range(3)]
            A = np.concatenate(GR + [LG[d][a] for d in range(3) for a in range(3)], 1)
            if len(A) > A.shape[1]:
                A = np.linalg.qr(A, mode='r')
            n0 = len(A)
            GR = [A[:, d * nloc:(d + 1) * nloc] for d in range(3)]
            LG = [[A[:, 3 * nloc + nm * (3 * d + a):3 * nloc + nm * (3 * d + a) + nm] for a in range(3)] for d in range(3)]
            S = np.zeros((6 * n0, 3 * nloc + nm))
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
            D0 += R[:, m:].T @ R[:, m:]
            Br, gg = np.zeros((4, m)), np.zeros((4, nm))
            vf = (w * W) @ f
            for d in range(3):
                Br[d + 1, d::3] -= vf / h
            meets = r.body_near(x0, h)
            md = s.md[il]
            off = 1.0 if meets else 0.0
            for d in range(3):
                gg[d + 1] = -(Vp[:, d] * ((qs - off) * W)[:, None]).sum(0) / h
            for d, sg, Pf, Wf in s.fl[il]:
                ww, _, qf, _ = r.fields(Pf, s.h_w)
                fv = lattice_eval(x0, h, Pf)[:, cf.sh]
                Q = np.concatenate([np.ones((len(Pf), 1)), (Pf - x0) / h - md], 1)
                Br[:, d:3 * ns:3] += sg * (Q * (Wf * ww)[:, None]).T @ fv
                gg += sg * (Q * (Wf * (qf - off))[:, None]).T @ r.V(Pf)[:, d]
            if meets and r.wall_near(x0, h):
                Pw, Ww, N = r.wall_quad(x0, h)
                if len(Ww):
                    m_ = s.bit((k, I), r.label(Pw)) == il
                    Pw, Ww, N = Pw[m_], Ww[m_], N[m_]
                    Q = np.concatenate([np.ones((len(Pw), 1)), (Pw - x0) / h - md], 1)
                    gg -= (Q * Ww[:, None]).T @ np.einsum('nct,nc->nt', r.V(Pw), N)
            s.cols.append((gk[:, None] * 3 + np.arange(3)).ravel())
            s.D.append(R[:m, :m] @ H3)
            Rl.append(R[:m, m:])
            Bl.append(Br @ H3)
            gl.append(-gg)
            no_.append(3 * no)
        s.q = s.fl = None
        s.D0 = 0.5 * (D0 + D0.T)
        diag, F = np.zeros(s.n), np.zeros((s.n, nm))
        for c, D, Lf in zip(s.cols, s.D, Rl):
            np.add.at(diag, c, (D**2).sum(0))
            F[c] -= D.T @ Lf
        assert (diag > 0).all(), 'a function without energy'
        s.diag, s.F = diag, F
        G = np.zeros((4 * nl, nm))
        s.B, s.M, s.m00 = [], [], np.zeros(nl)
        for i, (c, D, Bw, no) in enumerate(zip(s.cols, s.D, Bl, no_)):
            ns = len(c) - no
            Do = D[:, ns:]
            root = [(Bw[:, :ns] / np.sqrt(diag[c[:ns]])).T]
            if no:
                sc = np.linalg.norm(Do, axis=0)
                U, sv, Vt = np.linalg.svd(Do / sc, full_matrices=False)
                root.append((Vt @ (Bw[:, ns:] / sc).T) / sv[:, None])
            root = np.concatenate(root)
            cs = np.linalg.norm(root, axis=0)
            R = np.linalg.qr(root / cs, mode='r')
            R = R * np.sign(np.diag(R))[:, None]
            Mi = np.linalg.inv(R).T / cs
            s.m00[i] = Mi[0, 0]
            s.B.append(Mi @ Bw)
            s.M.append(Mi)
            G[4 * i:4 * i + 4] = Mi @ gl[i]
        one = np.zeros(4 * nl)
        one[::4] = 1 / s.m00
        s.one = one / np.linalg.norm(one)
        s.Graw, s.G = G, s.pj(G)

    def pj(s, p):
        return p - np.multiply.outer(s.one, s.one @ p)

    def pressure(s, p, X):
        """physical pressure at fluid points X (up to one constant), a column a motion; and the leaf size there."""
        t, out, hs = s.tree, [], []
        for x, la in zip(X, s.geo.label(X)):
            for k in range(t.L, -1, -1):
                h = t.hk(k)
                I = t.wrap(k, tuple(int(i) for i in np.floor((x - t.org) / h)))
                if (k, I) in s.where:
                    break
            i = int(s.bit((k, I), [la])[0])
            x0 = t.org + h * np.array(I)
            if t.per:
                x = np.array([x[0], x[1], x[2] % (t.n[2] * t.h0)])
            q = np.concatenate([[1.0], (x - x0) / h - s.md[i]])
            out.append(-(q @ s.M[i].T @ p[4 * i:4 * i + 4]))
            hs.append(h)
        return np.array(out), np.array(hs)
