"""Nested level spaces inside the kernel of the rows, stars of constant size on every level, additive sum or a recursion with a fixed polynomial.
Level Lf: the leaves' unknowns. Level k = Lf - 1 .. -1: cells finer than k are merged into cells of level k (-1: twice the coarsest cell); unknowns = the level's own trace functions, completed with least energy among the functions one level up.
Ranks come from counts (rows less one a connected closed part), the bases from one QR."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sl, kern
from kern import Solver
from fractions import Fraction
def roots(nu, mu): t = np.cos((2 * np.arange(nu) + 1) * np.pi / nu); return ((1 + mu) - t * (1 - mu)) / 2
def lvl_least(nu, K, n):
    """declared least eigenvalues level by level: s -> tanh(nu artanh s) / sqrt(K), exact at the bottom"""
    out = [1.]; s = 1.
    for _ in range(n): s = (1. if s >= 1 else np.tanh(nu * np.arctanh(s))) / np.sqrt(K); out.append(s * s)
    return out
def bl(I, d, i):
    """control value of a point with half-unit index I, d levels below, in cell i of the coarser level: weights on its three control points"""
    e = 2. ** (d + 1); x, y = (I / e - i,) * 2 if I % 2 == 0 else ((I - 1) / e - i, (I + 1) / e - i); return (1 - x) * (1 - y), x * (1 - y) + y * (1 - x), x * y
def pt(z):
    """a key as the pair of points its value is read from, the same for every level that names it"""
    j, I, J = z[:3]; q = 2. ** (j + 1); return tuple((a / q, a / q) if a % 2 == 0 else ((a - 1) / q, (a + 1) / q) for a in (I, J))
def poor(zs, e, k):
    """do these values on edge e of level k fail to carry the three quadratics (three points or fewer count as failing)? exact arithmetic on halves"""
    zs = {z[:3]: 0 for z in zs}; ps = {pt(z) for z in zs}
    if len(ps) <= 3: return True
    d = 2 if e[0] == 'V' else 1; M = [[Fraction(x) for x in bl(z[d], z[0] - k, e[d])] for z in zs]; rk = 0
    for c in range(3):
        i = next((i for i in range(rk, len(M)) if M[i][c] != 0), None)
        if i is None: return True
        M[rk], M[i] = M[i], M[rk]; M = [m if q <= rk else [a - m[c] / M[rk][c] * b for a, b in zip(m, M[rk])] for q, m in enumerate(M)]; rk += 1
    return False
class Uni:
    def __init__(u, it): u.p = {i: i for i in it}
    def f(u, x):
        while u.p[x] != x: u.p[x] = u.p[u.p[x]]; x = u.p[x]
        return x
    def j(u, a, b): u.p[u.f(a)] = u.f(b)
class Nest(Solver):
    def __init__(s, P, tr=0, coarse=True, mid=True, orig=0):
        super().__init__(P, P.patch, 'leaf' if not orig else 'all', coarse); s.tr = tr; s.mid_on = mid
    def build(s):
        p = s.P.p; s.p = p; s.crow = 1.; s.gst = 1.; s.maxrow = 0.
        # leaf stars as in the copied build
        s.S, s.Ls, s.sR = [], [], []
        RR = [s.leaves([(vi - 1, vj - 1), (vi, vj - 1), (vi - 1, vj), (vi, vj)]) for (vi, vj) in s.stars] if s.L == 0 else [list(z) for q, (k, z) in enumerate(s.starl) if q < s.nleafstar]
        for R in RR: S = s.inside(R); Z = s.kernel(S, R) if len(S) else np.zeros((0, 0)); s.S.append(S); s.sR.append(R); s.Ls.append(s.low2(Z, S, R) if Z.shape[1] else None)
        for (i0, i1, j0, j1) in s.patch: R = s.leaves([(i, j) for i in range(i0 - 1, i1 + 2) for j in range(j0 - 1, j1 + 2) if (i, j) in s.pid]); S = s.inside(R); s.S.append(S); s.sR.append(R); s.Ls.append(s.low2(s.kernel(S, R), S, R))
        k = [q for q, L in enumerate(s.Ls) if L is not None]; s.S, s.Ls, s.sR = [[a[q] for q in k] for a in (s.S, s.Ls, s.sR)]
        # keys of the unknowns: level, half-unit indices, component
        nn = p.nn; inv = {u: z for z, u in p.num.items()}; key = [None] * s.n
        for u, a in enumerate(s.P.al): key[u] = (*inv[a % nn], int(a >= nn))
        s.lkey = key; cut = p.pc < 1 - 1e-9; s.lcut = np.array([bool(cut[list(L)].any()) for L in s.leaves_of]); area = np.array([l['area'] for l in s.lf]); s.area = area
        lev = dict(k=p.Lf, key=key, sc=np.asarray(s.sc), K=s.K.tocsr(), A=(sp.diags(1 / s.nrm) @ s.B).tocsr(), cells=[set(L) for L in s.leaves_of], cell=np.arange(s.np_), part=np.arange(s.np_), rows=[[3 * c, 3 * c + 1, 3 * c + 2] for c in range(s.np_)], S=s.S, Ls=s.Ls, R=s.sR); s.lv = [lev]; s.scl = s.nrm[::3]
        lev['net'] = s.nrm[::3]
        for k in range(p.Lf - 1, -2, -1): s.lv.append(s.merge(s.lv[-1], k))
        for l in s.lv: s.pack(l)
        # everything in leaf unknowns (for the additive sum and the spectrum only)
        E = sp.identity(s.n, format='csr'); X = [s.lv[0]['L']]
        for l in s.lv[1:]:
            E = (E @ l['P']).tocsr(); l['E_nnz'] = E.nnz
            if l['k'] >= 0 and s.mid_on: X.append(E @ l['L'])
            if l['k'] == -1: s.Lc = (E @ l['L']).toarray()
            Y = E @ l['L']; r = float((abs(s.B @ Y).max(1).toarray().ravel() / s.nrm).max()) if Y.nnz else 0.; l['rowoff'] = r; G = (Y.T @ (s.K @ Y)); l['one'] = float(abs(G.diagonal() - 1).max())
        s.LL = sp.hstack(X).tocsr(); s.cdim = s.lv[-1]['L'].shape[1]; s.mem = {str(l['k']): dict(stars=len(l['Ls']), full=int(sum(L.size for L in l['Ls'])), tri=int(sum(L.shape[1] * (L.shape[1] + 1) // 2 for L in l['Ls'])), big=max((L.shape[1] for L in l['Ls']), default=0), bigS=max((L.shape[0] for L in l['Ls']), default=0), P=int(l['P'].nnz) if 'P' in l else 0, dim=int(l['K'].shape[0]), K=int(l['K'].nnz), rowoff=l.get('rowoff', 0.), units=l.get('units', 0), cells=l.get('ncell', 0)) for l in s.lv}
        s.lres2 = max(l.get('rowoff', 0.) for l in s.lv)
    def merge(s, f, k):
        """level k from the level above it (k + 1)"""
        p = s.p; n1 = f['K'].shape[0]; sh = p.lv - k; mg = sh > 0; cell = f['cell'].copy(); pos = {}; ids = {}
        for c in np.flatnonzero(mg): q = (int(p.li[c]) >> int(sh[c]), int(p.lj[c]) >> int(sh[c])); cell[c] = ids.setdefault(q, s.np_ * (p.Lf + 1 - k) + len(ids)); pos[cell[c]] = q
        # connected parts of the merged cells, through wet faces inside them
        U = Uni(range(s.np_))
        for c in np.flatnonzero(mg): U.p[c] = c
        first = {}
        for c in range(s.np_):
            a = first.setdefault(int(f['part'][c]), c)
            if a != c: U.j(c, a)
        for z in s.face:
            if cell[z[0]] == cell[z[1]] and mg[z[0]]: U.j(z[0], z[1])
        part = np.array([U.f(c) for c in range(s.np_)]); nets = f.get('netrow') or {c: 3 * c for c in range(s.np_)}
        # unknowns of the level above: does one touch merged cells, and more than one cell
        c2 = {}; [c2.setdefault(int(a), int(b)) for a, b in zip(f['cell'], cell)]; tc = [{c2[a] for a in C} for C in f['cells']]; isM = [any(a in pos for a in C) for C in tc]; ins = [isM[w] and len(tc[w]) == 1 for w in range(n1)]
        raw = [w for w in range(n1) if not isM[w]]; sk = [w for w in range(n1) if isM[w] and not ins[w]]; ex = {}
        def free(j, I, J):
            if j < 0: return True
            return p.free(j, I, J)
        def expr(j, I, J):
            e = ex.get((j, I, J))
            if e is None:
                if j <= 0 or free(j, I, J): e = {(j, I, J): 1.}
                else:
                    n = p.reg[j - 1].shape; ci, cj = min(I // 4, n[0] - 1), min(J // 4, n[1] - 1); a, b = bl(I, 1, ci), bl(J, 1, cj); e = {}
                    for x in range(3):
                        for y in range(3):
                            if a[x] * b[y]:
                                for u, v in expr(j - 1, 2 * ci + x, 2 * cj + y).items(): e[u] = e.get(u, 0.) + a[x] * b[y] * v
                ex[(j, I, J)] = e
            return e
        r, c_, v, unit = [], [], [], []; col = {}; un = set()
        if s.tr:
            m = lambda j: 2 ** (j - k + 1)
            def where(z):
                j, I, J, c = z; e = m(j) if j >= k else None
                if e is None: return ('v',)                                    # an unknown of a coarser level: a vertex function kept as it is
                a, b = I % e == 0, J % e == 0; assert a or b
                return ('v', I // e, J // e) if a and b else ('V', I // e, J // e) if a else ('H', I // e, J // e)
            fl = set()
            for u in range(s.n):
                L = s.leaves_of[u]
                if s.lcut[u] and len({int(cell[a]) for a in L}) > 1 and any(mg[a] for a in L):
                    z = where(s.lkey[u])
                    if z[0] != 'v': fl.add(z)
            ends = lambda e: ((e[1], e[2]), (e[1], e[2] + 1) if e[0] == 'V' else (e[1] + 1, e[2])); fv = {q for e in fl for q in ends(e)}; by = {}
            for w in sk:
                z = where(f['key'][w])
                if z[0] == 'v':
                    if len(z) > 1 and z[1:] in fv: un.add(w)
                else: by.setdefault((z, f['key'][w][3]), []).append(w)
            for (e, c), ws in by.items():
                if (e in fl and (c == 0) == (e[0] == 'V')) or (any(q in fv for q in ends(e)) and poor([f['key'][w] for w in ws], e, k)): un |= set(ws)
        for w in sk:
            if w in un: unit.append(w); continue
            j, I, J, c = f['key'][w]
            if j < k: r.append(w); c_.append(col.setdefault((j, I, J, c), len(col))); v.append(1.); continue
            i_, j_ = pos[next(a for a in sorted(tc[w]) if a in pos)]; a, b = bl(I, j - k, i_), bl(J, j - k, j_); d = {}
            for x in range(3):
                for y in range(3):
                    if a[x] * b[y]:
                        for u, q in expr(k, 2 * i_ + x, 2 * j_ + y).items(): d[u] = d.get(u, 0.) + a[x] * b[y] * q
            for u, q in d.items():
                if q: r.append(w); c_.append(col.setdefault((*u, c), len(col))); v.append(q)
        nc = len(col); keys = [None] * nc
        for z, a in col.items(): keys[a] = z
        for w in unit: r.append(w); c_.append(nc); v.append(1.); keys.append(f['key'][w]); nc += 1
        P = sp.csr_matrix((np.array(v) / f['sc'][r], (r, c_)), (n1, nc)).tocsc()        # control values over the unknowns' scaling
        # completion inside each merged cell
        inn = {}
        for w in range(n1):
            if ins[w]: inn.setdefault(next(iter(tc[w])), []).append(w)
        tch = {}
        for w in sk:
            for a in tc[w]:
                if a in pos: tch.setdefault(a, []).append(w)
        lvs = {}
        for c in np.flatnonzero(mg): lvs.setdefault(int(cell[c]), []).append(int(c))
        root = {}; newnet = {}; dr, dc, dv = [], [], []; K, A = f['K'], f['A']; Pr = P.tocsr()
        for q, L in lvs.items():
            sub = {}
            for c in L: sub.setdefault(int(f['part'][c]), []).append(c)
            ar = {a: s.area[z].sum() for a, z in sub.items()}; gp = {}
            for a, z in sub.items(): gp.setdefault(int(part[z[0]]), []).append(a)
            keep = []
            for g, a in gp.items():
                rt = max(sorted(a), key=lambda x: ar[x]); newnet[g] = [f['netrow'][x] if 'netrow' in f else 3 * x for x in a]; keep += [x for x in newnet[g] if x != (f['netrow'][rt] if 'netrow' in f else 3 * rt)]
                if 'netrow' not in f: keep += [3 * x + t for x in a for t in (1, 2)]
                else: keep += [y for x in a for y in f['mom'].get(x, [])]
            S = np.array(inn.get(q, []), int); T = np.array(tch.get(q, []), int)
            if not len(S) or not len(T): continue
            G = Pr[T]; Q = np.unique(G.indices); G = G[:, Q].toarray(); AS = A[keep][:, S].toarray(); AT = A[keep][:, T].toarray() @ G; KST = K[S][:, T].toarray() @ G; KS = K[S][:, S].toarray(); N, R1, Y, rn = s.null(AS); x = np.zeros((len(S), len(Q))); L_ = s.root(N, KS)
            for _ in range(3):
                x -= Y @ sl.solve_triangular(R1, rn[:, None] * (AT + AS @ x), trans='T')
                if N.shape[1]: x -= L_ @ (L_.T @ (KST + KS @ x))
            x -= Y @ sl.solve_triangular(R1, rn[:, None] * (AT + AS @ x), trans='T')
            a, b = np.nonzero(x); dr.append(S[a]); dc.append(Q[b]); dv.append(x[a, b])
        P = P + sp.csc_matrix((np.concatenate(dv), (np.concatenate(dr), np.concatenate(dc))), (n1, nc)) if dv else P; P = sp.hstack([P, sp.csc_matrix((np.ones(len(raw)), (raw, np.arange(len(raw)))), (n1, len(raw)))]).tocsr(); keys += [f['key'][w] for w in raw]
        K2 = (P.T @ K @ P).tocsr(); d = 1 / np.sqrt(K2.diagonal()); sc2 = d.copy(); sc2[nc:] *= f['sc'][raw]; P = (P @ sp.diags(d)).tocsr(); K2 = sp.diags(d) @ K2 @ sp.diags(d); K2 = ((K2 + K2.T) / 2).tocsr()
        # rows of the level: one a connected part, and the raw leaves' own three
        rr, cc, vv = [], [], []; netrow = {}; mom = {}; m = 0; oldnet = lambda x: f['netrow'][x] if 'netrow' in f else 3 * x; oldmom = lambda x: f['mom'].get(x, []) if 'netrow' in f else [3 * x + 1, 3 * x + 2]; nw = []
        nf = f['net'] if 'netrow' not in f else f['netw']
        for g in sorted(set(int(a) for a in part)):
            olds = newnet.get(g) if mg[g] else [oldnet(int(f['part'][g]))]; w = []
            for x in olds: rr.append(m); cc.append(x); wt = f['w'][x] if 'w' in f else s.nrm[x]; vv.append(wt); w.append(wt)
            netrow[g] = m; nw.append(1.); m += 1
            if not mg[g]:
                y = oldmom(int(f['part'][g]))
                if y:
                    mom[g] = []
                    for x in y: rr.append(m); cc.append(x); vv.append(f['w'][x] if 'w' in f else s.nrm[x]); mom[g].append(m); m += 1
        A2 = (sp.csr_matrix((vv, (rr, cc)), (m, A.shape[0])) @ A @ P).tocsr(); P_ = P.tocsc(); cells = [set().union(*[tc[w] for w in P_.indices[P_.indptr[a]:P_.indptr[a + 1]] if not ins[w]] or [set()]) for a in range(P.shape[1])]
        l = dict(k=k, key=keys, sc=sc2, K=K2, A=A2, P=P, cells=cells, cell=cell, part=part, netrow=netrow, mom=mom, w=np.ones(m), netw=None, units=len(unit), ncell=len(pos))
        s.last = l
        # stars: the four cells round every vertex of level k whose cells hold finer leaves
        l['S'], l['Ls'], l['R'] = [], [], []; at = {q: a for a, q in pos.items()}; byc = {}
        for c in range(s.np_):
            if p.lv[c] == k: at[(int(p.li[c]), int(p.lj[c]))] = int(cell[c])
        for w, C in enumerate(cells):
            for a in C: byc.setdefault(a, []).append(w)
        lc = {}
        for c in range(s.np_): lc.setdefault(int(cell[c]), []).append(c)
        if k >= 0: V = [[(vi - a, vj - b) for a in (1, 0) for b in (1, 0)] for vi, vj in sorted({(i + a, j + b) for i, j in pos.values() for a in (0, 1) for b in (0, 1)}) if p.free(k, 2 * vi, 2 * vj)]; V = [[at[x] for x in z if x in at] for z in V]
        else: V = [sorted(set(int(a) for a in cell))]
        for z in V:
            zs = set(z); S = np.array(sorted({w for a in z for w in byc.get(a, []) if cells[w] <= zs}), int)
            if not len(S): continue
            L = [c for a in z for c in lc[a]]; pl = sorted({int(part[c]) for c in L}); U = Uni(pl); ls = set(L)
            for y in s.facesof(L):
                if y[0] in ls and y[1] in ls: U.j(int(part[y[0]]), int(part[y[1]]))
            pa = {}; [pa.__setitem__(int(part[c]), pa.get(int(part[c]), 0.) + s.area[c]) for c in L]; g = {}; [g.setdefault(U.f(x), []).append(x) for x in pl]; keep = [y for x in pl for y in mom.get(x, [])]
            for x in g.values(): rt = max(x, key=lambda y: pa[y]); keep += [netrow[y] for y in x if y != rt]
            AS = A2[keep][:, S].toarray(); KS = K2[S][:, S].toarray(); N, R1, Y, rn = s.null(AS)
            if not N.shape[1]: continue
            l['S'].append(S); l['Ls'].append(s.root(N, KS)); l['R'].append(z)
        return l
    def facesof(s, L):
        if not hasattr(s, 'fby'):
            s.fby = [[] for _ in range(s.np_)]
            for z in s.face: s.fby[z[0]].append(z)
        return [z for c in L for z in s.fby[c]]
    def null(s, A):
        """null space of full-rank rows A (rank = number of rows, by count): N, and Y, R with A Y scaled = R'"""
        m, n = A.shape
        if not m: return np.eye(n), np.zeros((0, 0)), np.zeros((n, 0)), np.zeros(0)
        assert m <= n, f'more rows than unknowns {m} {n}'
        rn = 1 / np.linalg.norm(A, axis=1); Q, R = np.linalg.qr((A * rn[:, None]).T, 'complete'); s.crow = min(s.crow, float(abs(np.diag(R)).min())); return Q[:, m:], R[:m], Q[:, :m], rn
    def root(s, N, K):
        """L with L L' = N (N'KN)^-1 N', factor taken twice"""
        if not N.shape[1]: return N
        L = N
        for t in range(2):
            G = L.T @ K @ L; d = 1 / np.sqrt(np.diag(G)); G = G * d[:, None] * d; C = np.linalg.cholesky((G + G.T) / 2)
            if t == 0: s.gst = min(s.gst, float(np.diag(C).min()) ** 2)
            L = sl.solve_triangular(C, (L * d).T, lower=True).T
        return L
    def pack(s, l):
        n = l['K'].shape[0]; r, c, v = [], [], []; off = 0; col = []; used = {}
        for S, L, R in zip(l['S'], l['Ls'], l['R']):
            r.append(np.repeat(S, L.shape[1])); c.append(np.tile(off + np.arange(L.shape[1]), len(S))); v.append(L.ravel()); q = 0
            while any(q in used.get(a, ()) for a in R): q += 1
            [used.setdefault(a, set()).add(q) for a in R]; col += [q] * L.shape[1]; off += L.shape[1]
        l['L'] = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (n, off)) if off else sp.csr_matrix((n, 0)); col = np.array(col); l['ncol'] = int(col.max()) + 1 if off else 0; l['Lq'] = [l['L'][:, np.flatnonzero(col == q)].tocsr() for q in range(l['ncol'])]; l['LqT'] = [a.T.tocsr() for a in l['Lq']]
        # rows of K each colour needs (its own unknowns only)
    # ---------------------------------------------- the recursion
    def recursion(s, nu, Kd, form='b'):
        s.rec = (nu, form); mu = lvl_least(nu, Kd, len(s.lv) - 1)[::-1]; s.mu = mu; s.rho = [roots(nu, mu[i]) for i in range(len(s.lv))]; s.visits = [0] * len(s.lv); s.t = [max(l['ncol'], 1) for l in s.lv]
    def cyc(s, i, r):
        l = s.lv[i]; s.visits[i] += 1
        if i == len(s.lv) - 1: return l['L'] @ (l['L'].T @ r) if s.use_c else 0 * r
        K = l['K']; z = np.zeros_like(r)
        def sm(z, order):
            if s.rec[1] == 'a': return z + l['L'] @ (l['L'].T @ (r - K @ z)) / s.t[i]
            for q in order: z = z + l['Lq'][q] @ (l['LqT'][q] @ (r - K @ z))
            return z
        z = sm(z, range(l['ncol'])); P = s.lv[i + 1]['P']; c = P.T @ (r - K @ z)
        if i + 1 == len(s.lv) - 1: e = s.cyc(i + 1, c)
        else:
            e = 0.; K1 = s.lv[i + 1]['K']
            for t, a in enumerate(s.rho[i + 1]): e = e + s.cyc(i + 1, c - K1 @ e if t else c) / a
        return sm(z + P @ e, range(l['ncol'] - 1, -1, -1))
    def M(s, r):
        if getattr(s, 'rec', None): return s.cyc(0, r)
        return super().M(r)
    def work(s):
        """one application in leaf sweeps (a pass over the leaf stars' factor = 1), stars and the coarsest factor apart"""
        n0 = s.lv[0]['L'].nnz; sz = [l['L'].nnz / n0 for l in s.lv]; nl = len(s.lv)
        if not getattr(s, 'rec', None): return dict(stars=sum(sz[:-1]), coarsest=sz[-1])
        nu = s.rec[0]; return dict(stars=sum(2 * nu ** i * sz[i] for i in range(nl - 1)), coarsest=nu ** (nl - 2) * sz[-1])
