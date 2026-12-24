"""Additive patches inside the kernel of the rows, sparse. Works on a plain description `s` of the problem (rigsys.py, toysys.py):
 s.n unknowns (unit diagonal), s.K csr, s.sc scaling; leaves s.lf = [dict(ij, dof, Ke, area, cen)], s.B csr (3 rows a leaf, row 1 = sum of face fluxes),
 s.seg = [dict(edge=(kind, i, j), A, B, sgn, F=(cols, vals), sides=((leaf, +-1), ..), mid)], s.bub[leaf] = (ux, uy), s.leaves_of[unknown] = tuple of leaves,
 s.vert[(i, j)] = (ux, uy) of wet lattice vertices, s.Pc csr (n x coarse unknowns), s.cun = [(ca, cb, comp)] coarse control points, s.pos[unknown] = control position (half cells)
No rank decision in the method: kernels are written down from own unknowns (pivots positive) and the cycles of an integer incidence."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
def forest(m, D, size=None):
    """D: list of (leaf a, leaf b or -1, sign at a) a column, over m leaves; -1 = outside. -> parent structure of a spanning forest, columns not in it"""
    adj = [[] for _ in range(m + 1)]
    for c, (a, b) in enumerate(D):
        a = m if a < 0 else a; b = m if b < 0 else b; adj[a].append((b, c)); adj[b].append((a, c))
    par = {}; order = []; used = set()
    for r in [m] + (list(range(m)) if size is None else [int(k) for k in np.argsort(-np.asarray(size), kind='stable')]):    # size: the largest leaf of a connected part is its root
        if r in par: continue
        par[r] = None; q = [r]
        while q:
            x = q.pop(0); order.append(x)
            for y, c in adj[x]:
                if y not in par: par[y] = (x, c); used.add(c); q.append(y)
    return par, order, [c for c in range(len(D)) if c not in used]
def cycles(m, E, sg):
    """basis of the integer null space of the incidence (sg[c] = (sign at a, sign at b)), one vector a column outside the forest"""
    par, order, out = forest(m, E); Z = np.zeros((len(E), len(out))); depth = {}
    for x in order: depth[x] = 0 if par[x] is None else depth[par[x][0]] + 1
    for k, c in enumerate(out):
        a, b = [m if v < 0 else v for v in E[c]]; Z[c, k] = 1.
        # unit flow along c from a to b (sign at a is +1: out of a); return along the tree from b to a
        def edge(x, y, e):  # flow of one unit from x to y through column e
            u, v = [m if w < 0 else w for w in E[e]]; Z[e, k] += (1. if (u, v) == (x, y) else -1.) * flip[e]
        flip = [s_[0] if s_[0] else -s_[1] for s_ in sg]; Z[c, k] = flip[c]
        x, y = b, a; up, dn = [], []
        while x != y:
            if depth[x] >= depth[y]: up.append((x, par[x][0], par[x][1])); x = par[x][0]
            else: dn.append((par[y][0], y, par[y][1])); y = par[y][0]
        for t in up + dn: edge(*t)
    return Z
class Solver:
    def __init__(s, P, patch=None, stars='all', coarse=True):
        s.__dict__.update(P.__dict__); s.P = P; s.L = getattr(P, 'L', 0); s.which = stars; s.use_c = coarse; s.flags = []; n = s.n; s.np_ = len(s.lf); s.nseg = len(s.seg)
        s.F = sp.csr_matrix((np.concatenate([e['F'][1] for e in s.seg]), (np.repeat(np.arange(s.nseg), [len(e['F'][0]) for e in s.seg]), np.concatenate([e['F'][0] for e in s.seg]))), (s.nseg, n))
        s.mid = np.array([e['mid'] for e in s.seg]); s.dg = np.array([s.F[k, m] for k, m in enumerate(s.mid)]); assert (s.dg > 0).all(), 'a face flux with no own unknown'
        s.segof = {int(m): k for k, m in enumerate(s.mid)}; assert len(s.segof) == s.nseg
        if not hasattr(P, 'face'): s.face = [(e['sides'][0][0], e['sides'][1][0], e['sides'][0][1], *e['F']) for e in s.seg]
        by = {}
        for k, e in enumerate(s.seg):
            e.setdefault('fine', (e['sides'][0][0],)); e['all'] = set(e['fine']) | {e['sides'][1][0]}
            if len(e['fine']) == 1: by[frozenset(p for p, _ in e['sides'])] = k
        s.hang = set(); s.nojoin = []                                       # faces that join the finer leaves before one coarser face
        for k, e in enumerate(s.seg):
            f = e['fine']
            if len(f) > 1:
                hs = [h for a in range(len(f)) for b in range(a) for h in [by.get(frozenset((f[a], f[b])))] if h is not None]; s.hang |= set(hs)
                if len(hs) < len(f) - 1: s.nojoin.append((k, f))
        s.pid = {}
        for k, l in enumerate(s.lf): s.pid.setdefault(tuple(l['ij']), []).append(k)
        s.dofs_leaf = [l['dof'] for l in s.lf]; s.nrm = np.sqrt(np.asarray(s.B.multiply(s.B).sum(1)).ravel()); s.kres = 0.; s.Bc = s.B.tocsr()
        s.piv = np.array([abs(np.linalg.det(np.asarray(s.B[[3 * p + 1, 3 * p + 2]][:, list(s.bub[p])].todense()) / s.nrm[[3 * p + 1, 3 * p + 2]][:, None])) for p in range(s.np_)])
        ii = [(i, j) for (i, j) in s.pid]; s.stars = sorted({(i + a, j + b) for i, j in ii for a in (0, 1) for b in (0, 1)}); s.patch = patch or []
        s.byleaf = [[] for _ in range(s.np_)]
        for u, L in enumerate(s.leaves_of):
            for p in L: s.byleaf[p].append(u)
    def leaves(s, cells): return [p for c in cells for p in s.pid.get(c, [])]
    def inside(s, R):  # unknowns whose wet support lies in the leaves R
        cs = set(R); return np.array(sorted({u for p in R for u in s.byleaf[p] if set(s.leaves_of[u]) <= cs}), int)
    def touch(s, R): return np.array(sorted({u for p in R for u in s.byleaf[p]}), int)
    def kernel(s, S, R):
        """basis of {x on S: rows of R zero}, dense |S| x k; written down, no tolerance"""
        pos = {int(d): k for k, d in enumerate(S)}; ri = {p: k for k, p in enumerate(R)}; own, segs = [], []
        for d in S:
            k = s.segof.get(int(d))
            if k is not None: segs.append(k); own.append(pos[int(d)])
        g, H, ng = s.groups(R, segs); th = {h for _, h, _, _ in H}; hown = [pos[int(s.mid[h])] for h in th]; kk = [k for k in range(len(segs)) if segs[k] not in th]; segs = [segs[k] for k in kk]; own = [own[k] for k in kk]
        E, sg = [], []
        for e in segs:
            (a, x), (b, y) = s.seg[e]['sides']; assert len(s.seg[e]['fine']) == 1 or s.seg[e]['all'] <= set(R); a_, b_ = [g[ri[v]] if v in ri else -1 for v in (a, b)]; E.append((a_, b_)); sg.append((x if a_ >= 0 else 0, y if b_ >= 0 else 0))
        keep = [k for k, (a, b) in enumerate(E) if a >= 0 or b >= 0]; free = [k for k in range(len(E)) if k not in set(keep)]
        M = [pos[int(b)] for p in R for b in s.bub[p]]; fixed = set(own[k] for k in keep) | set(M) | set(hown); T = [k for k in range(len(S)) if k not in fixed]
        cy = cycles(ng, [E[k] for k in keep], [sg[k] for k in keep]); Z = np.zeros((len(S), len(T) + cy.shape[1])); Z[T, np.arange(len(T))] = 1.
        if keep:
            es = [segs[k] for k in keep]; ow = [own[k] for k in keep]; Fl = s.F[es][:, S].toarray(); d = s.dg[es][:, None]; Z[ow, :len(T)] = -Fl[:, T] / d; Z[ow, len(T):] = cy / d
        if H: hs = [h for _, h, _, _ in H]; Z[[pos[int(s.mid[h])] for h in hs], :len(T)] = -(s.F[hs][:, S].toarray()[:, T]) / s.dg[hs][:, None]; s.hfix(s.Bc[[3 * p for p in R]][:, S] @ Z, H, Z, pos)
        if not Z.shape[1]: return Z
        s.pay(Z, S, R, pos)
        nz = np.linalg.norm(Z, axis=0); Z = Z / nz
        if len(R): rr = [3 * p + t for p in R for t in range(3)]; s.kres = max(s.kres, (abs(s.Bc[rr][:, S] @ Z) / s.nrm[rr][:, None]).max())
        return Z
    def groups(s, R, segs):
        """finer leaves before one coarser face taken together: tree of the faces that leave the hanging vertices, by counting. -> group of each leaf, [(leaf, face, its parent, sign at the leaf)] from the outside in, number of groups"""
        hs = [e for e in segs if e in s.hang]
        if not hs: return list(range(len(R))), [], len(R)
        ri = {p: k for k, p in enumerate(R)}; hs = [h for h in hs if s.seg[h]['all'] <= set(ri)]; par, order, _ = forest(len(R), [tuple(ri[p] for p, _ in s.seg[h]['sides']) for h in hs], [s.lf[p]['area'] for p in R]); g = [0] * len(R); H = []; ng = 0
        for x in order:
            if x == len(R): continue
            if par[x] is None: g[x] = ng; ng += 1
            else: y, c = par[x]; g[x] = g[y]; H.append((x, hs[c], y, dict(s.seg[hs[c]]['sides'])[R[x]]))
        return g, H[::-1], ng
    def hfix(s, r, H, X, pos):
        """row 1 of every leaf of a group but its root, by the own unknown of the face to its parent (pivot = that face's own flux)"""
        r = np.array(r, float)
        for x, h, y, sg in H: f = -r[x] * sg; X[pos[int(s.mid[h])]] += f / s.dg[h]; r[y] -= sg * f; r[x] = 0.
    def pay(s, Z, S, R, pos):
        if isinstance(S, slice):
            for p in R: m = list(s.bub[p]); rw = s.Bc[[3 * p + 1, 3 * p + 2]]; Z[m] -= np.linalg.solve(rw[:, m].toarray(), rw @ Z)
            return
        rr = [3 * p + t for p in R for t in (1, 2)]; Bl = s.Bc[rr][:, S].toarray() if len(rr) else None
        for k, p in enumerate(R): rw = Bl[2 * k:2 * k + 2]; m = [pos[int(b)] for b in s.bub[p]]; Z[m] -= np.linalg.solve(rw[:, m], rw @ Z)
    def low(s, Z, S, K=None, R=None):
        """L with L L' = Z (Z'KZ)^-1 Z' on S"""
        if R is not None and 'R' in s.lf[R[0]]:                               # from the leaves' own roots of the energy, by one QR: nothing squared
            pos = np.full(s.n, -1); pos[S] = np.arange(len(S)); A = []
            for p in R: k = pos[s.lf[p]['dof']]; m = k >= 0; A.append(s.lf[p]['R'][:, m] @ Z[k[m]])
            A = np.concatenate(A); d = 1 / np.linalg.norm(A, axis=0); T = np.linalg.qr(A * d, 'r'); s.gmin = min(getattr(s, 'gmin', 1.), float(abs(np.diag(T)).min()) ** 2); return sl.solve_triangular(T, (Z * d).T, trans='T').T
        K = s.K[S][:, S].toarray() if K is None else K; G = Z.T @ K @ Z; d = 1 / np.sqrt(np.diag(G)); G = G * d[:, None] * d; s.gmin = min(getattr(s, 'gmin', 1.), np.linalg.eigvalsh(G)[0]); L = np.linalg.cholesky(G); return sl.solve_triangular(L, (Z * d).T, lower=True).T
    def low2(s, Z, S, R):
        """the same factor taken twice: rows restored on the first one (rounding of its triangular solve), then its own Gram matrix, now near the identity"""
        L = s.low(Z, S, R=R); g0 = s.gmin; pos = {int(d): k for k, d in enumerate(S)}; s.tree(s.Bc[[3 * p for p in R]][:, S] @ L, R, L, pos, S); s.pay(L, S, R, pos); G = L.T @ (s.K[S][:, S] @ L); s.orth = max(getattr(s, 'orth', 0.), abs(G - np.eye(len(G))).max()); L = sl.solve_triangular(np.linalg.cholesky(G), L.T, lower=True).T
        rr = [3 * p + t for p in R for t in range(3)]; s.lres = max(getattr(s, 'lres', 0.), (abs(s.Bc[rr][:, S] @ L) / s.nrm[rr][:, None]).max()); return L
    # ------------------------------------------------ the method
    def build(s):
        s.S, s.Ls, s.sR = [], [], []; s.slv = []
        if s.L == 0: RR = [(0, s.leaves([(vi - 1, vj - 1), (vi, vj - 1), (vi - 1, vj), (vi, vj)])) for (vi, vj) in s.stars]
        else: RR = [(k if q < s.nleafstar else -1 - k, list(z)) for q, (k, z) in enumerate(s.starl) if s.which == 'all' or q < s.nleafstar]
        for k_, R in RR:
            s.slv.append(k_); S = s.inside(R); s.S.append(S); s.sR.append(R); Z = s.kernel(S, R) if len(S) else np.zeros((0, 0)); s.Ls.append(s.low2(Z, S, R) if Z.shape[1] else None)
        s.x = []
        for (i0, i1, j0, j1) in s.patch:
            cells = [(i, j) for i in range(i0 - 1, i1 + 2) for j in range(j0 - 1, j1 + 2) if (i, j) in s.pid]; R = s.leaves(cells); S = s.inside(R); Z = s.kernel(S, R); s.x.append(dict(cells=cells, R=R, S=S, blk=(i0, i1, j0, j1), dim=Z.shape[1])); s.S.append(S); s.Ls.append(s.low2(Z, S, R)); s.slv.append(0)
        r, c, v = [], [], []; off = 0
        for S, L in zip(s.S, s.Ls):
            if L is None: continue
            r.append(np.repeat(S, L.shape[1])); c.append(np.tile(off + np.arange(L.shape[1]), len(S))); v.append(L.ravel()); off += L.shape[1]
        s.LL = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (s.n, off)); s.gstar = s.gmin; s.gmin = 1.; s.coarse(); s.gcoarse = s.gmin
    def coarse(s):
        cc = s.ccells = sorted({(i // 2, j // 2) for (i, j) in s.pid}); nq = len(s.cun); Pc = s.Pc.tocsc(); s.qof = {q: k for k, q in enumerate(s.cun)}
        cl = {c: s.leaves([(2 * c[0] + a, 2 * c[1] + b) for a in (0, 1) for b in (0, 1)]) for c in cc}; s.cl = cl; ccof = {p: c for c in cc for p in cl[c]}; s.ccof = ccof
        # a coarse function made only of functions that each live inside one coarse cell completes to zero: left out by count
        Pcoo = Pc.tocoo(); two = np.array([len({ccof[p] for p in L}) > 1 for L in s.leaves_of]); s.cin = np.zeros(nq, bool); k = two[Pcoo.row] & (Pcoo.data != 0); s.cin[Pcoo.col[k]] = True
        # connected parts of a coarse cell (over its inner faces)
        comp = {}; s.ncomp = {}; inn = {}
        for z in s.face:
            if ccof[z[0]] == ccof[z[1]]: inn.setdefault(ccof[z[0]], []).append(z)
        for c in cc:
            R = cl[c]; pr = {p: p for p in R}
            def rt(x):
                while pr[x] != x: x = pr[x]
                return x
            for z in inn.get(c, []): pr[rt(z[0])] = rt(z[1])
            ro = sorted({rt(p) for p in R}); s.ncomp[c] = len(ro); comp.update({p: (c, ro.index(rt(p))) for p in R})
        if max(s.ncomp.values()) > 1: s.flags.append(f"{sum(v > 1 for v in s.ncomp.values())} coarse cells in several parts")
        keys = {}
        for e, sg in enumerate(s.seg if s.L == 0 and not getattr(s, 'trace', False) else []):
            k, i, j = sg['edge']
            if (j if k == 'H' else i) % 2 == 0: keys.setdefault((k, i // 2, j // 2), []).append(e)
        s.ckeys = sorted(keys); s.cE = keys; cid = {c: k for k, c in enumerate(sorted(set(comp.values())))}; s.cjoin = []; refuse = []
        own, E, sgn, Fc = [], [], [], []
        for key in s.ckeys:
            es = sorted(keys[key], key=lambda e: s.seg[e]['edge']); k, m, l = key; q = s.qof[(2 * m + 1, 2 * l, 1) if k == 'H' else (2 * m, 2 * l + 1, 0)]; own.append(q); Fc.append(np.asarray(s.F[es].sum(0) @ s.Pc).ravel())
            pr = {(cid[comp[s.seg[e]['sides'][0][0]]], cid[comp[s.seg[e]['sides'][1][0]]]) for e in es}
            if len(pr) > 1: refuse.append(key)
            E.append(sorted(pr)[0]); sgn.append((s.seg[es[0]]['sides'][0][1], s.seg[es[0]]['sides'][1][1])); ends = [(s.seg[e]['A'], s.seg[e]['B']) for e in es]
            if len(es) == 1: s.cjoin.append(ends[0])
            elif ends[0][1] == ends[1][0]: s.cjoin.append((ends[0][0], ends[1][1]))
            else: s.flags.append(f"coarse edge {key}: two parts with different solids between")
        s.crefuse = refuse
        if own: s.own = np.array(own); s.Fc = np.array(Fc) * s.cin; s.cdg = s.Fc[np.arange(len(own)), own]
        T = [q for q in range(nq) if s.cin[q] and q not in set(own)]
        # the coarse kernel: one row a connected part of a coarse cell, the largest part of each closed set left out (its row is the sum of the others); then the rank is known by count
        # and an orthonormal basis comes from one QR. Same space as the one written down from the own unknowns; those pivots get small where a face is short.
        if refuse: s.flags.append(f"{len(refuse)} coarse edges whose parts join different parts of a cell")
        nf = len(s.face); FP = (sp.csr_matrix((np.concatenate([z[4] for z in s.face]), (np.repeat(np.arange(nf), [len(z[3]) for z in s.face]), np.concatenate([z[3] for z in s.face]))), (nf, s.n)) @ s.Pc).tocsr(); sd = [[(cid[comp[z[0]]], z[2]), (cid[comp[z[1]]], -z[2])] for z in s.face]; ce = [k for k, z in enumerate(sd) if z[0][0] != z[1][0]]; Dm = sp.csr_matrix(([g for k in ce for _, g in sd[k]], ([c for k in ce for c, _ in sd[k]], [k for k in ce for _ in (0, 1)])), (len(cid), nf)); pn = np.sqrt(np.asarray(s.Pc.multiply(s.Pc).sum(0)).ravel()); pn = np.where(pn > 0, 1 / np.where(pn > 0, pn, 1), 0.) * s.cin; A = (Dm @ FP).toarray() * pn; area = np.zeros(len(cid)); [area.__setitem__(cid[comp[p]], area[cid[comp[p]]] + s.lf[p]['area']) for p in range(s.np_)]
        par, order, _ = forest(len(cid), [(sd[k][0][0], sd[k][1][0]) for k in ce], area); keep = [k for k in range(len(cid)) if par[k] is not None]; Q = np.flatnonzero(s.cin); A = A[np.ix_(keep, Q)]; A = A / np.linalg.norm(A, axis=1)[:, None]; Qf, Rf = np.linalg.qr(A.T, 'complete'); s.crow = float(abs(np.diag(Rf)).min()); Wc = np.zeros((nq, len(Q) - len(keep))); Wc[Q] = Qf[:, len(keep):]; Wc *= pn[:, None]
        # completion inside each coarse cell: rows restored through own unknowns (a tree of faces), then least energy
        C0 = s.Pc.toarray(); C0[:, ~s.cin] = 0.; C = s.complete(C0.copy()); s.C = C; Zc = s.complete(C0 @ Wc)            # combined first, completed after: nothing large to cancel
        s.cviol = (abs(s.B @ Zc) / s.nrm[:, None]).max() / abs(Zc).max(); nz = np.linalg.norm(Zc, axis=0); Zc = Zc / nz; G = Zc.T @ (s.K @ Zc); d = 1 / np.sqrt(np.diag(G)); G = G * d[:, None] * d; s.cgmin = np.linalg.eigvalsh(G)[0]; X = sl.solve_triangular(np.linalg.cholesky(G), (Zc * d).T, lower=True).T; al = list(range(s.np_)); pos = {k: k for k in range(s.n)}; s.tree(s.B[::3] @ X, al, X, pos, None); s.pay(X, slice(None), al, pos); G = X.T @ (s.K @ X); s.corth = float(abs(G - np.eye(len(G))).max()); s.Lc = sl.solve_triangular(np.linalg.cholesky(G), X.T, lower=True).T; s.clres = float((abs(s.B @ s.Lc) / s.nrm[:, None]).max()); s.cdim = Zc.shape[1]; s.Csp = sp.csr_matrix(np.where(abs(C) > 0, C, 0.))
    def complete(s, C):
        cc, cl = s.ccells, s.cl
        for c in cc:
            R = cl[c]; S = s.inside(R)
            if not len(S): continue
            J = s.touch(R); Q = np.flatnonzero(abs(C[J]).max(0) > 0)
            if not len(Q): continue
            Cj = C[np.ix_(J, Q)]; pj = {int(d): k for k, d in enumerate(J)}; r1 = s.Bc[[3 * p for p in R]][:, J] @ Cj; s.tree(r1, R, Cj, pj, S);
            s.pay(Cj, J, R, pj); Z = s.kernel(S, R)
            if Z.shape[1]: L = s.low2(Z, S, R); iS = [pj[int(d)] for d in S]; Cj[iS] -= L @ (L.T @ (s.K[S][:, J] @ Cj))
            s.tree(s.Bc[[3 * p for p in R]][:, J] @ Cj, R, Cj, pj, S); s.pay(Cj, J, R, pj)       # the same correction again: rounding of the first
            C[np.ix_(J, Q)] = Cj
        return C
    def segs_inside(s, R): cs = set(R); return sorted({s.segof[int(u)] for p in R for u in s.byleaf[p] if int(u) in s.segof and s.seg[s.segof[int(u)]]['all'] <= cs})
    def tree(s, r1, R, X, pos, S):
        """change own flux unknowns inside R so that row 1 of every leaf but one a connected part takes r1 to zero"""
        es = s.segs_inside(R); ri = {p: k for k, p in enumerate(R)}; gr, H, ng = s.groups(R, es); th = {h for _, h, _, _ in H}; es = [e for e in es if e not in th]; ar = [0.] * ng
        for k, p in enumerate(R): ar[gr[k]] = max(ar[gr[k]], s.lf[p]['area'])
        E = [(gr[ri[s.seg[e]['sides'][0][0]]], gr[ri[s.seg[e]['sides'][1][0]]]) for e in es]; par, order, _ = forest(ng, E, ar); r1 = np.array(r1, float); r = np.zeros((ng,) + r1.shape[1:]); np.add.at(r, gr, r1); dl = {}
        for x in order[::-1]:
            if x == ng or par[x] is None: continue
            y, c = par[x]; e = es[c]; s0, s1 = [z[1] for z in s.seg[e]['sides']]; sx, sy = (s0, s1) if E[c][0] == x else (s1, s0); f = -r[x] * sx; dl[int(s.mid[e])] = f / s.dg[e]; X[pos[int(s.mid[e])]] += f / s.dg[e]; r[y] += sy * f; r[x] = 0.
        if H:
            if dl: r1 = r1 + s.Bc[[3 * p for p in R]][:, list(dl)] @ np.array(list(dl.values()))
            s.hfix(r1, H, X, pos)
    def M(s, r): return s.LL @ (s.LL.T @ r) + (s.Lc @ (s.Lc.T @ r) if s.use_c else 0.)
    # ------------------------------------------------ start on the rows
    def start(s, c, how='net'):
        """x with B x = c: fluxes by the leaf network (resistance = own energy of the flux unknown) or by a tree; moments by the centre pairs"""
        c = np.atleast_2d(c.T).T; x = np.zeros((s.n, c.shape[1])); R = list(range(s.np_)); pos = {k: k for k in range(s.n)}
        if how == 'net':
            gr, H, ng = s.groups(R, range(s.nseg)); th = {h for _, h, _, _ in H}; g = s.dg ** 2; g[list(th)] = 0.; G_ = sp.csr_matrix((np.ones(s.np_), (gr, R)), (ng, s.np_)); D = G_ @ sp.csr_matrix((np.array([[g for _, g in e['sides']] for e in s.seg]).ravel(), (np.array([[p for p, _ in e['sides']] for e in s.seg]).ravel(), np.repeat(np.arange(s.nseg), 2))), (s.np_, s.nseg)); A = (D @ sp.diags(g) @ D.T).tocsc()
            ar = np.zeros(ng); np.maximum.at(ar, gr, [l['area'] for l in s.lf]); par, order, _ = forest(ng, [tuple(gr[p] for p, _ in e['sides']) for e in s.seg], ar); root = [k for k in order if k < ng and par[k] is None]; k = np.setdiff1d(np.arange(ng), root); y = np.zeros((ng, c.shape[1])); y[k] = sp.linalg.splu(A[k][:, k]).solve((G_ @ c[::3])[k]); x[s.mid] = (g[:, None] * (D.T @ y)) / s.dg[:, None]
        for _ in range(3): s.tree((s.B @ x)[::3] - c[::3], R, x, pos, None)        # the same correction again: rounding of the first
        r = s.B @ x - c
        for p in R: m = list(s.bub[p]); x[m] -= np.linalg.solve(s.Bc[[3 * p + 1, 3 * p + 2]][:, m].toarray(), r[3 * p + 1:3 * p + 3])
        return x
    # ------------------------------------------------ global kernel, dense: for the exact spectrum only
    def gker(s):
        Zg = s.kernel_sparse(); KZ = s.K @ Zg; G = (Zg.T @ KZ).toarray(); d = 1 / np.sqrt(np.diag(G)); G *= d[:, None]; G *= d; s.Zg = Zg @ sp.diags(d); s.KZ = KZ @ sp.diags(d); s.Rg = np.linalg.cholesky(G); s.gk = G.shape[0]; del G
        Q = sp.csr_matrix(s.LL.T @ s.KZ); A = (Q.T @ Q).toarray(); Qc = np.asarray(s.Lc.T @ s.KZ); A += Qc.T @ Qc; del Q, Qc; A = sl.solve_triangular(s.Rg, A, lower=True, overwrite_b=True, check_finite=False); A = sl.solve_triangular(s.Rg, A.T, lower=True, overwrite_b=True, check_finite=False); s.asym = float(abs(A - A.T).max()); w = sl.eigvalsh((A + A.T) / 2, overwrite_a=True, check_finite=False); s.w = w; return w
    def spec(s):
        """spectrum on the kernel from the full space: the kernel's dimension is counted (unknowns less independent rows), the rest are rounding zeros"""
        par, order, _ = forest(s.np_, [z[:2] for z in s.face]); s.gk = s.n - 3 * s.np_ + sum(par[k] is None for k in range(s.np_)); Lk, bad = sl.lapack.dpotrf(s.K.toarray(order='F'), lower=1, clean=1, overwrite_a=1); assert bad == 0; A = (s.LL @ s.LL.T).toarray(order='F'); A = sl.blas.dsyrk(1., s.Lc, beta=1., c=A, lower=1, overwrite_c=1) if s.use_c else A
        
        for a in range(0, s.n, 512): b = min(a + 512, s.n); t = A[a:b, a:b]; A[a:b, a:b] = np.tril(t) + np.tril(t, -1).T; A[a:b, b:] = A[b:, a:b].T
        A = sl.blas.dtrmm(1., Lk, A, lower=1, trans_a=1, overwrite_b=1); A = sl.blas.dtrmm(1., Lk, A, side=1, lower=1, overwrite_b=1); del Lk; s.asym = float(abs(A[:200] - A[:, :200].T).max()); w = sl.eigvalsh(A, overwrite_a=True, check_finite=False); s.zero = float(abs(w[:s.n - s.gk]).max()) if s.n > s.gk else 0.; s.w = w[s.n - s.gk:]; return s.w
    def kernel_sparse(s):
        own = set(int(m) for m in s.mid); bub = {int(b) for p in range(s.np_) for b in s.bub[p]}; T = np.array([k for k in range(s.n) if k not in own and k not in bub]); par, order, out = forest(s.np_, [tuple(p for p, _ in e['sides']) for e in s.seg]); nc = len(out)
        # cycles: loops round nodes (vertices, solids) if they give the full number, else the forest's
        nodes = sorted({v for e in s.seg for v in (e['A'], e['B'])} - {'wall'}, key=str); ix = {v: k for k, v in enumerate(nodes)}; r, c, v = [], [], []
        for k, e in enumerate(s.seg):
            for a, g in zip((e['A'], e['B']), e['sgn']):
                if a in ix: r.append(k); c.append(ix[a]); v.append(g)
        Cy = sp.csr_matrix((v, (r, c)), (s.nseg, len(nodes))); D = sp.csr_matrix((np.array([[g for _, g in e['sides']] for e in s.seg]).ravel(), (np.array([[p for p, _ in e['sides']] for e in s.seg]).ravel(), np.repeat(np.arange(s.nseg), 2))), (s.np_, s.nseg)); s.loops_ok = len(nodes) == nc and abs(D @ Cy).max() == 0
        if not s.loops_ok: Cy = sp.csr_matrix(cycles(s.np_, [tuple(p for p, _ in e['sides']) for e in s.seg], [tuple(g for _, g in e['sides']) for e in s.seg])); s.flags.append(f"loops round nodes {len(nodes)} against {nc} cycles: forest basis")
        nT, ny = len(T), Cy.shape[1]; di = sp.diags(1 / s.dg); up = sp.csr_matrix((np.ones(nT), (T, np.arange(nT))), (s.n, nT)); O = sp.csr_matrix((np.ones(s.nseg), (s.mid, np.arange(s.nseg))), (s.n, s.nseg)); Z = sp.hstack([up - O @ di @ (s.F @ up), O @ di @ Cy]).tocsr()
        bx = np.array([b for p in range(s.np_) for b in s.bub[p]]); rr = np.array([3 * p + t for p in range(s.np_) for t in (1, 2)]); Bm = s.Bc[rr]; iv = sp.block_diag([np.linalg.inv(Bm[[2 * p, 2 * p + 1]][:, list(s.bub[p])].toarray()) for p in range(s.np_)]); Z = (Z - sp.csr_matrix((np.ones(len(bx)), (bx, np.arange(len(bx)))), (s.n, len(bx))) @ (iv @ (Bm @ Z))).tocsr(); nz = np.sqrt(np.asarray(Z.multiply(Z).sum(0)).ravel()); return Z @ sp.diags(1 / nz)
def steps(k, eps=1e-8): return 1 if k <= 1 + 1e-12 else int(np.ceil(np.log(2 / eps) / np.log((np.sqrt(k) + 1) / (np.sqrt(k) - 1))))
def bcg(s, x0, f, xs, watch=None, tol=1e-8, kmax=600, one=False):
    """min x'Kx/2 + f'x from x0 on the rows, block of columns sharing one space (one=True: each column alone); stops at tol in the energy distance to xs (known here), relative to the start's"""
    x = x0.copy(); r = -(s.K @ x + f); z = s.M(r); d = z.copy(); m = x.shape[1]; en = lambda e: np.sqrt(np.maximum((e * (s.K @ e)).sum(0), 0)); e0 = en(x - xs); H = [np.ones(m)]; k = 0
    if watch: watch(0, x)
    rz = r.T @ z; s.rz = [np.diag(rz).copy()]
    while H[-1].max() > tol and k < kmax:
        q = s.K @ d; A = d.T @ q
        if one: al = np.diag(np.diag(rz) / np.diag(A))
        else: al = np.linalg.solve(A, d.T @ r)
        x = x + d @ al; r = r - q @ al; z = s.M(r); n = r.T @ z
        be = np.diag(np.diag(n) / np.diag(rz)) if one else -np.linalg.solve(A, q.T @ z)
        d = z + d @ be
        if not one: d = d / np.sqrt(np.maximum((d * d).sum(0), 1e-300))
        rz = n; s.rz.append(np.diag(n).copy()); k += 1; H.append(en(x - xs) / e0)
        if watch: watch(k, x)
    return x, k, np.array(H)
