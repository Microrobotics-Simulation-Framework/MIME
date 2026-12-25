"""cset.py: the set-up that holds no more than its result. Every root block, patch factor, transfer row and tree block is made, written to its final slot and freed, one cell or one patch at a time.
Same arithmetic, same order as lf.py, bx.py, mg.py and loc.py; what differs from them: the leaves' roots are turned to triangles when they are made (loc.py does it after the set-up), and all later parts are made from the turned ones.
Growing slots are extended in place (realloc), so no second copy of a finished part is ever made."""
import time, numpy as np, scipy.sparse as sp, scipy.linalg as sla
from numba import njit
from core import gauss
import fd, lf, bx, mg, loc
from fd import O3
from loc import Loc, Box, tri, tri80, packt, cum, i4
mark = lambda name: None                                          # set by the driver: called at named moments
grow = [lambda: None, lambda: None]                              # set by the meter: the tracer books an array extended in place as old and new together, the machine does not
class Grow:
    """an array that grows at its end, in place"""
    def __init__(s, dt, step=1 << 17): s.a = np.empty(step, dt); s.n = 0; s.step = step
    def room(s, k):
        if s.n + k > len(s.a): grow[0](); s.a.resize(s.n + k + s.step, refcheck=False); grow[1]()
        v = s.a[s.n:s.n + k]; s.n += k; return v
    def add(s, x): s.room(len(x))[:] = x
    def done(s): grow[0](); s.a.resize(s.n, refcheck=False); grow[1](); a = s.a; s.a = None; return a
@njit(cache=False)
def unpk(v, o, r, q):
    X = np.zeros((r, q))
    for j in range(q):
        for k in range(min(j + 1, r)): X[k, j] = v[o]; o += 1
    return X
@njit(cache=False)
def mm(A, B):
    """A B with the sums taken over ascending inner index (the order of a sparse product), zeros skipped"""
    C = np.zeros((A.shape[0], B.shape[1])); n = B.shape[1]; ix = np.empty(n, np.int64)
    for k in range(A.shape[1]):
        c = 0
        for j in range(n):
            if B[k, j] != 0.: ix[c] = j; c += 1
        if c == 0: continue
        for i in range(A.shape[0]):
            a = A[i, k]
            if a != 0.:
                for t in range(c): C[i, ix[t]] += a * B[k, ix[t]]
    return C
def rowsof(ip, r):
    """places of the entries of rows r of a csr matrix"""
    a, n = ip[r], ip[r + 1] - ip[r]; return np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum()), n
# ---------------------------------------------------------------- the leaves
def gather(S, lv, X):
    """rows of the leaves' own 27 nodes over the points (hanging ones by their parents): lf.Leaf's and bx.BLeaf.gather's matrix"""
    rows, cols, vals = [], [], []
    for K in range(S.L + 1):
        q = np.flatnonzero(lv == K)
        if len(q) == 0: continue
        A = (2 * X[q][:, None, :] + O3[None]).reshape(-1, 3); at = np.repeat(q, 27) * 27 + np.tile(np.arange(27), len(q)); hang = lf.surf(S, K, A) & (A % 2 != 0).any(1); ids = lf.canon(S, K, A[~hang])[0]; rows.append(at[~hang]); cols.append(ids); vals.append(np.ones(len(ids)))
        for i in np.flatnonzero(hang):
            opt = [[(c // 2, 1.0)] if c % 2 == 0 else [(2 * (c // 4) + j, lf.W1[c - 4 * (c // 4)][j]) for j in range(3)] for c in A[i]]
            P = np.array([[x[0], y[0], z[0]] for x in opt[0] for y in opt[1] for z in opt[2]], np.int64); w = np.array([x[1] * y[1] * z[1] for x in opt[0] for y in opt[1] for z in opt[2]])
            assert not (lf.surf(S, K - 1, P) & (P % 2 != 0).any(1)).any(), 'a hanging node whose parent hangs: not handled'
            ids = lf.canon(S, K - 1, P)[0]; rows.append(np.full(len(ids), at[i])); cols.append(ids); vals.append(w)
    rows, cols, vals = map(np.concatenate, (rows, cols, vals)); pts, ci = np.unique(cols, return_inverse=True)
    return pts, sp.kron(sp.csr_matrix((vals, (rows, ci.ravel())), (27 * len(lv), len(pts))), sp.identity(3)).tocsr()
CH = 32                                                           # leaves done together (scratch only)
class CLeaf(bx.BLeaf):
    """bx.BLeaf without any global list of the leaves' roots. sink(i, D): takes the root of leaf i (81 rows, csr over the unknowns) as soon as it is made."""
    def __init__(s, S, d, sink, kd=None, nq=8, ng=4):
        t0 = time.time(); s.S = S; s.box = 'box'; s.r = S.r; L = S.L; lv = np.array([K for K, x in S.leaf]); X = np.array([x for K, x in S.leaf], np.int64); assert (np.diff(lv) >= 0).all(); s.lv = lv; nl = len(lv); gx, gw = gauss(ng); fx, fw = gauss(4); d = np.asarray(d, float).copy()
        s.pts, Gm = gather(S, lv, X); s.npt = len(s.pts); cn = np.zeros(3 * s.npt)
        new = lambda nc: [np.empty((nc, 81, 81)), np.empty((nc, 4, 81)), np.empty((nc, 81)), np.empty((nc, 4)), np.empty((nc, 4)), np.empty(nc), np.empty(nc, np.int64), np.empty((nc, 3))]
        blk = lambda M, q, r_: (sp.bsr_matrix((M, np.arange(len(q)), np.arange(len(q) + 1)), shape=(r_ * len(q), 81 * len(q))) @ Gm[(81 * q[:, None] + np.arange(81)).ravel()]).tocsr()
        for K in range(L + 1):                                    # which unknowns live
            for q in np.array_split(np.flatnonzero(lv == K), max(1, (lv == K).sum() // CH)):
                if len(q): o = new(len(q)); fd.asm(X[q], 0, S.h0 / 2**K, S.org, S.C, S.R, d, np.array([S.lk[0]]), gx, gw, fx, fw, np.ones((len(q), 1, 27)), 0, *o); assert (o[6] > 0).all(); Z = blk(fd.strain_root(o[0]), q, 81); np.add.at(cn, Z.indices, Z.data**2); del o, Z
        s.act = act = np.flatnonzero(cn > 0); s.n = n = len(act); s.nzero = 3 * s.npt - n; s.nk = 81 * nl; mark('live')
        # the cells' coordinates on every level, as bx.BLeaf
        hk = S.h0 / 2.0**lv; hx, hw = gauss(max(4, ng)); qx, qw = gauss(nq); lo = np.empty((nl, 3)); hi = np.empty((nl, 3)); bx.extents(X, hk, S.org, S.C, S.R, gx, gw, hx, hw, lo, hi); s.lat = {}; kmin = 0; eye = {}
        while np.max(S.n[0]) / 2**(-kmin) > 2: kmin -= 1
        for k in range(kmin, L + 1):
            q = np.flatnonzero(lv >= k); key = X[q] >> (lv[q] - k)[:, None] if len(q) else X[q]; m = {}; hh = S.h0 / 2.0**k; cl = {}
            for e, x in zip(q, map(tuple, key.tolist())): m.setdefault(x, []).append(e)
            for x, es in m.items():
                xa = np.array(x); sh = lf.surf(S, k, 2 * xa[None] + O3) if k > 0 else np.zeros(27, bool)
                for nb in bx.NB:
                    if tuple((xa + nb).tolist()) in m: sh = sh | ((O3 == nb + 1) | (nb == 0)).all(1)
                x0 = S.org + hh * xa; a = lo[es].min(0); l = hi[es].max(0) - a; c = cl[x] = bx.Cell(x0, hh, a, l, sh); c.es = es
                if c.nf <= len(c.own): c.N = eye.setdefault(c.nf, c.N)                                  # one identity for all
            s.lat[k] = cl
        ownp = np.full((nl, 27), -1, np.int64); ee = np.empty((nl, 3, 2), np.int64); a = np.empty((nl, 3)); l = np.empty((nl, 3)); z = np.empty((nl, 3, 2)); deg = np.empty((nl, 3), np.int64); N = np.zeros((nl, 27, 27)); refd = np.zeros((nl, 6), np.int64); s.cell = []
        for i in range(nl):
            K = lv[i]; c = s.lat[K][tuple(X[i].tolist())]; s.cell.append(c); ownp[i, c.own] = np.arange(len(c.own)); ee[i] = c.e; a[i] = c.a; l[i] = c.l; z[i] = c.z; deg[i] = c.deg; N[i, :c.nf, :c.N.shape[1]] = c.N
            if K < L:
                for q in range(6): y = X[i].copy(); y[q // 2] += 2 * (q % 2) - 1; p = 2 * y - S.o[K + 1]; refd[i, q] = ((p >= 0) & (p < S.n[K + 1])).all()
        s.arg = (X, hk, S.org, S.C, S.R, float(S.lk[0]), gx, gw, hx, hw, qx, qw, ownp, ee, a, l, z, deg, N, refd, 2, 0); mark('cells')
        # first pass: roots handed on, rows and loads kept
        Be = np.empty((nl, 4, 81)); fe = np.empty((nl, 81)); ge = np.empty((nl, 4)); Mm = np.empty((nl, 4, 4)); e0 = np.empty(nl); vol = np.empty(nl); fl = np.zeros(nl); kk = np.zeros(n); pos = np.full(3 * s.npt, -1, np.int64); pos[act] = np.arange(n); s.ownu = []; Wo = []
        for i in range(nl): r_ = 81 * i + 3 * np.repeat(s.cell[i].own, 3) + np.tile(np.arange(3), len(s.cell[i].own)); s.ownu.append(pos[Gm.indices[Gm.indptr[r_]]] if len(r_) else r_)
        s.order = sink.order(s)
        for q in np.array_split(s.order, max(1, nl // CH)):
            m = len(q); o = (np.empty((m, 81, 81)), np.empty((m, 4, 81)), np.empty((m, 81)), np.empty((m, 4)), np.empty((m, 4, 4)), np.empty(m), np.empty(m), np.zeros(m))
            bx.asm2(X[q], hk[q], S.org, S.C, S.R, d, float(S.lk[0]), gx, gw, hx, hw, qx, qw, ownp[q], ee[q], a[q], l[q], z[q], deg[q], N[q], refd[q], 2, 0, *o); Be[q], fe[q], ge[q], Mm[q], e0[q], vol[q], fl[q] = o[1:]; R = fd.strain_root(o[0]); del o
            for t, i in enumerate(q):
                Z = blk(R[t:t + 1], np.array([i]), 81)[:, act]; np.add.at(kk, Z.indices, Z.data**2); sink.leaf(i, Z); c = s.cell[i]; r_ = 3 * np.repeat(c.own, 3) + np.tile(np.arange(3), len(c.own)); W = None
                if len(r_): Ro = R[t][:, r_]; sc = np.linalg.norm(Ro, axis=0); U, sv, Vt = np.linalg.svd(Ro / sc, full_matrices=False); W = Vt @ (Be[i][:, r_] / sc).T / sv[:, None]
                Wo.append((i, W))
            del R, Z
        assert (vol > 0).all(); kd = kk if kd is None else kd; mark('roots')
        # second pass: the rows' own scaling, for which the whole diagonal is needed
        M0 = Mm.copy(); Br = sp.bsr_matrix((Be, np.arange(nl), np.arange(nl + 1)), shape=(4 * nl, 81 * nl)) @ Gm; Br = Br.tocsr()[:, act]
        for i, W in Wo:
            Bi = Br[4 * i:4 * i + 4]; J = np.unique(Bi.indices); Wt = Bi[:, J].toarray().T / np.sqrt(kd[J])[:, None]
            if W is not None: Wt = np.vstack([W, Wt[~np.isin(J, s.ownu[i])]])
            cs = np.linalg.norm(Wt, axis=0); Rq = np.linalg.qr(Wt / cs, mode='r'); Mm[i] = sla.solve_triangular(Rq, np.diag(1 / cs), trans='T')
        del Br, Wo; s.Mm = Mm; S.Mp = None; Bs = np.einsum('cij,cjk->cik', Mm, Be); one = np.linalg.solve(Mm.transpose(0, 2, 1), np.tile(np.eye(4)[:, :1], (nl, 1, 1)))[:, :, 0].ravel(); s.oneraw = 1 / np.linalg.norm(one); S.one = one / np.linalg.norm(one)
        S.ge = S.proj(np.einsum('cij,cj->ci', Mm, ge).ravel()); S.e0 = float(e0.sum()); s.B = (sp.bsr_matrix((Bs, np.arange(nl), np.arange(nl + 1)), shape=(4 * nl, 81 * nl)) @ Gm).tocsr()[:, act]; s.B.eliminate_zeros(); s.Bt = s.B.T.tocsr(); s.Gact = Gm[:, act]; s.f = (Gm.T @ fe.ravel())[act]; s.kdiag = kd; s.vol = vol; s.D = s.Dt = None; s.t_box = time.time() - t0; mark('rows')
# ---------------------------------------------------------------- the levels
def factor(A, g, Q, tol, want_T, ndup):
    """mg.local after its gathering: A the patch's root rows, g its rows. Y, or T, ru-rows of the root times T"""
    n = A.shape[1]; dc = 1 / np.linalg.norm(A, axis=0); Aq, A = np.linalg.qr(A * dc) if want_T else (None, np.linalg.qr(A * dc, mode='r')); Ua, sa, Va = np.linalg.svd(A); kp = sa > mg.KCUT * sa[0] if mg.KCUT >= 0 else np.arange(len(sa)) < n - ndup; F = Va[kp].T / sa[kp]; M = (g if Q is None else Q @ g) * dc @ F; rn = np.linalg.norm(M, axis=1); sc = np.where(rn > 0, 1 / np.where(rn > 0, rn, 1), 0) if Q is None else np.ones(len(rn)); M = M * sc[:, None]
    U, sv, Vt = np.linalg.svd(M, full_matrices=True); rk = int((sv > tol * max(sv[0], 1e-300)).sum()) if len(sv) else 0
    if not want_T: return dc[:, None] * (F @ Vt[rk:].T), float(sa[kp].min() / sa[0])
    Ek = Aq @ Ua[:, kp]; w = Vt[:rk].T @ (U[:, :rk].T * sc / sv[:rk, None]); w = w if Q is None else w @ Q; return dc[:, None] * (F @ w), Ek @ w, rk
class CSet(mg.MG, Loc):
    """mg.MG's levels and loc.Loc's slots made together. l.lc[e]: level column numbers of cell e in its block's order; s.cv[e]: its version"""
    out = Loc.out; tree = Loc.tree; treeT = Loc.treeT; cycle = Loc.cycle; tol = 1e-10; extra = ()
    def __init__(s, S, d, turn='ext', kd=None, graph=False, gs=None):
        t0 = time.time(); s.prod = False; s.turn = turn; s.fresh = False; s.name = 'new'; s.S = S; s.patch = 'star'; s.every = False; s.null = 'drop'; s.splits = []; s.box = True; s.lev = []; s.nf = s.nr = 0; s._b = Grow(float); s._br = []; s._vc = []; s._vi = Grow(np.int32); s._vp = [0]; s.chk = dict(same_fail=0); s.nver_extra = 0; s.least = 1.
        s.Lf = CLeaf(S, d, s, kd); s.start_level(); mark('level')
        if graph: s.graph_factor(gs); mark('graph')
        while not s.step(): mark('merged %d' % s.l.M.K)
        s.close(); s.t = time.time() - t0; mark('done')
    # ---- the leaves come in, one root at a time, in the order of the finest mesh
    def order(s, Lf):
        S = s.S; s.Lf = Lf; l = s.l = Box(); M = l.M = mg.Mesh(S, S.L); lev = np.searchsorted(S.sz // 3, Lf.pts, side='right') - 1; key = np.empty(Lf.npt, np.int64)
        for k in range(S.L + 1):
            q = np.flatnonzero(lev == k)
            if len(q): A = np.array(np.unravel_index(Lf.pts[q] - S.sz[k] // 3, S.sh[k])).T - 1 + 2 * S.o[k]; key[q] = M.key(k, A)
        o = np.argsort(key); assert (key[o] == M.pts).all(), 'the leaf points differ'
        look = np.empty(Lf.npt, np.int64); look[o] = np.arange(Lf.npt); col = 3 * look[Lf.act // 3] + Lf.act % 3; s.perm = np.argsort(col); l.act = col[s.perm]; s.iperm = np.empty(len(s.perm), np.int64); s.iperm[s.perm] = np.arange(len(s.perm)); l.lc = []; s.cv = []
        leaf_of = np.empty(M.nc, np.int64); leaf_of[M.of_leaf] = np.arange(M.nc); s.leaf_of = leaf_of; s.n = l.n = len(s.perm); return leaf_of
    def leaf(s, i, Z):
        Z.eliminate_zeros(); Z = Z.tocoo(); j = s.iperm[Z.col]; q = np.unique(j); X = np.zeros((81, len(q))); X[Z.row, np.searchsorted(q, j)] = Z.data; s.cv.append(s.version(s.block(tri(X)), q)); s.l.lc.append(q)
    def block(s, X):
        r, q = X.shape; packt(np.ascontiguousarray(X), s._b.room(int(np.minimum(np.arange(q) + 1, r).sum()))); s._br.append(r); s._bp.append(s._b.n); return len(s._br) - 1
    _bp = property(lambda s: s.__dict__.setdefault('bp_', [0]))
    def version(s, e, ix): s._vc.append(e); s._vi.add(ix); s._vp.append(s._vi.n); return len(s._vc) - 1
    def root(s, v): e = s._vc[v]; return unpk(s._b.a, s._bp[e], s._br[e], s._vp[v + 1] - s._vp[v])
    def start_level(s):
        l = s.l; S = s.S; Lf = s.Lf; nl = l.M.nc; rowb = (4 * s.leaf_of[:, None] + np.arange(4)).ravel(); s.rowb = i4(rowb); vol = S.one[::4]**2; l.G = Lf.B.tocsc()[:, s.perm][rowb].tocsc(); l.grow = np.repeat(np.arange(nl), 4); l.gmean = np.tile([True, False, False, False], nl); l.vol = np.repeat(vol[s.leaf_of], 4); s.perm = i4(s.perm); s.iperm = None
        l.edge0 = mg.wet(S); l.edge = 4 * l.M.of_leaf[l.edge0]; l.adj = None; s.graph(l); l.sets = s.colsets(l.M, l.act); l.dup = np.zeros(nl, np.int64); s.fs = np.arange(s.n); s.nf = s.n; s.rs = np.arange(4 * nl); s.nr = 4 * nl; s.cv = np.array(s.cv); s.leafv = i4(s.cv); s.support()
    def support(s):
        l = s.l; l.G.eliminate_zeros(); l.G.sort_indices(); nc = l.M.nc; k = np.array([len(q) for q in l.lc]); l.Sr = sp.csr_matrix((np.ones(k.sum(), np.int8), np.concatenate(l.lc), np.r_[0, np.cumsum(k)]), (nc, l.n)); l.Sp = l.Sr.tocsc(); l.Sr.sort_indices(); l.Sp.sort_indices(); l.byc = np.split(np.argsort(l.grow, kind='stable'), np.cumsum(np.bincount(l.grow, minlength=nc))[:-1])
    # ---- one patch at a time
    def gather(s, cells, cols, rows):
        """dense root rows (cells ascending, rows without an entry left out) and dense rows of a patch"""
        l = s.l; n = len(cols); s.at[cols] = np.arange(n); P = []; m = 0
        for e in cells:
            j = s.at[l.lc[e]]; w = np.flatnonzero(j >= 0)
            if len(w) == 0: P.append(None); continue
            X = s.root(s.cv[e])[:, w]; u = np.flatnonzero((X != 0).any(1)); P.append((u, X[u], j[w])); m += len(u)
        A = np.zeros((max(m, n), n)); o = 0
        for p in P:
            if p: A[np.arange(o, o + len(p[0]))[:, None], p[2]] = p[1]; o += len(p[0])
        s.at[cols] = -1; G = l.G; k, m_ = rowsof(G.indptr, cols); g = np.zeros((len(rows), n)); i = np.searchsorted(rows, G.indices[k]); i[i == len(rows)] = 0; hit = rows[i] == G.indices[k]
        if (~hit & (G.data[k] != 0)).any(): raise ValueError('a row outside the patch')
        g[i[hit], np.repeat(np.arange(n), m_)[hit]] = G.data[k][hit]; return A, g, [None if p is None else p[0] for p in P], m
    def patches(s, q):
        l = s.l; fine = l.M.k == l.M.K; pp, cp, sq, sn = [0], [0], [0], []; pi, ci, sv = Grow(np.int32, 1 << 14), Grow(np.int32, 1 << 12), Grow(float); s.at = np.full(l.n, -1, np.int64)
        for t in s.sets(l):
            u = t in s.given; t = np.array(t)
            if l.M.K > 0 and not fine[t].any() and not u: continue
            cols = s.inside(l, t); rows = np.concatenate([l.byc[e] for e in t]); tq = s.means(l, rows); A, g, _, _ = s.gather(t, cols, rows); Y, least = factor(A, g, np.linalg.svd(tq)[2][len(tq):], s.tol, False, int(l.dup[t].sum())); s.least = min(s.least, least)
            if Y.shape[1]: s.keep(Y, sv, sq, sn); pi.add(s.fs[cols]); pp.append(pi.n); ci.add(s.cv[t]); cp.append(ci.n)
        q.pp, q.pi, q.cp, q.ci, q.sn, q.sq, q.sv = np.array(pp), pi.done(), np.array(cp), ci.done(), i4(sn), np.array(sq), sv.done()
    def keep(s, Y, sv, sq, sn):
        n, k = Y.shape
        if s.turn == 'full': sv.add(Y.ravel()); sn.append(-k)
        else: packt(np.ascontiguousarray((tri80 if s.turn == 'ext' else tri)(Y.T)), sv.room(n * k - k * (k - 1) // 2)); sn.append(k)
        sq.append(sv.n)
    def sets(s, l):
        """mg.MG.stars: the cell sets of the functions, those inside another one left out"""
        Z = {}
        for j in range(l.n): Z[tuple(l.Sp.indices[l.Sp.indptr[j]:l.Sp.indptr[j + 1]].tolist())] = 1
        s.given = {tuple(sorted(int(l.M.of_leaf[e]) for e in t)) for t in s.extra} if len(s.lev) == 1 else set()
        for t in s.given: Z[t] = 1
        kept = []; where = [[] for _ in range(l.M.nc)]
        for t in sorted(Z, key=len, reverse=True):
            f = set(t)
            if any(f <= kept[i][1] for i in where[t[0]]): continue
            for e in t: where[e].append(len(kept))
            kept.append((t, f))
        return sorted(t for t, f in kept)
    # ---- one level: its patches, then its merge, one coarse cell at a time
    def step(s):
        l = s.l; S = s.S; K = l.M.K; q = Box(); q.K = int(K); s.lev.append(q)
        if K <= -20 or l.M.nc == 1 or (K <= 0 and 2.**K * np.max(S.n[0]) <= 2): s.end(q); return True
        s.patches(q); mark('patches %d' % K); s.merge(l, q); return False
    def merge(s, l, q):
        S = s.S; M, Mc = l.M, mg.Mesh(S, l.M.K - 1); E, par = mg.interp(M, Mc); E = sp.kron(E, sp.identity(3)).tocsr()[l.act]; kids = np.split(np.argsort(par, kind='stable'), np.cumsum(np.bincount(par, minlength=Mc.nc))[:-1]); E = s.boxed(l, E, Mc, kids); E.sort_indices(); nE = E.shape[1]
        same = np.array([len(k) == 1 and M.k[k[0]] == Mc.k[c] for c, k in enumerate(kids)]); own = np.zeros(Mc.nc, np.int64); dup = np.zeros(Mc.nc, np.int64)
        for e, _, j in s.colsets(Mc, np.arange(nE)): own[e] = len(j)
        for k in [k for k in s.Lf.lat if k > Mc.K]: del s.Lf.lat[k]
        GE = (l.G.tocsr() @ E).tocsr(); GE.sort_indices(); rs, grow, gmean, vol = [], [], [], []; ng = 0; new = np.full(l.G.shape[0], -1); s.at = np.full(l.n, -1, np.int64); lc = [None] * Mc.nc; blk = np.full(Mc.nc, -1, np.int64); used = np.zeros(nE, bool); rR, cR, vR = [], [], []; done = np.zeros(l.n, bool); PP = []
        X = El = None; trp, tnp, tcp = [0], [0], [0]; tr, tn, tc = (Grow(np.int32, 1 << 12) for _ in range(3)); Tg, Wg = Grow(float, 1 << 15), Grow(float, 1 << 15); Gr = l.G.tocsr(); Gr.sort_indices()
        for e in range(Mc.nc):
            if same[e]:                                           # a cell taken over: each of its functions is one coarse function
                k = kids[e][0]; dup[e] = l.dup[k]; r = l.byc[k]; new[r] = ng + np.arange(len(r)); vol += list(l.vol[r]); rR += list(ng + np.arange(len(r))); cR += list(r); vR += [1.] * len(r); grow += [e] * len(r); gmean += list(l.gmean[r]); rs.append(s.rs[r]); ng += len(r); c = l.lc[k]; a = E.indptr[c]
                if (E.indptr[c + 1] - a != 1).any() or (E.data[a] != 1.).any(): raise ValueError('a cell taken over holds a function that is not one coarse function')
                lc[e] = E.indices[a].astype(np.int64); used[lc[e]] = True; continue
            ks = kids[e]; rows, t, Q = s.cons(l, ks); nt = len(t); ij = np.argwhere(t); new[rows[ij[:, 1]]] = ng + ij[:, 0]; rR += list(ng + ij[:, 0]); cR += list(rows[ij[:, 1]]); vR += list(t[ij[:, 0], ij[:, 1]]); vol += [l.vol[rows[x > 0]].sum() for x in t]; grow += [e] * nt; gmean += [True] * nt; rs.append(np.arange(s.nr, s.nr + nt)); s.nr += nt; tn.add(np.arange(s.nr - nt, s.nr)); tnp.append(tn.n); tr.add(s.rs[rows]); trp.append(tr.n); ng += nt
            if nt > 1: s.splits.append([int(M.K), nt - 1, len(s.means(l, rows, True)) - 1, len(ks)])
            ins = s.inside(l, ks)
            if own[e]: dup[e] = max(0, own[e] - (len(ins) - int(l.dup[ks].sum()) - len(rows) + nt))
            fc = np.unique(np.concatenate([l.lc[k] for k in ks])); place, m_ = rowsof(E.indptr, fc); cc = np.unique(np.concatenate([E.indices[place], GE.indices[rowsof(GE.indptr, rows)[0]]])); El = np.zeros((len(fc), len(cc))); El[np.repeat(np.arange(len(fc)), m_), np.searchsorted(cc, E.indices[place])] = E.data[place]
            X = np.empty((sum(s._br[s._vc[s.cv[k]]] for k in ks), len(cc))); o = 0; off = []
            for k in ks: R = s.root(s.cv[k]); w = np.argsort(l.lc[k]); X[o:o + len(R)] = mm(R[:, w], El[np.searchsorted(fc, l.lc[k][w])]); off.append(o); o += len(R)
            if len(rows) > nt and len(ins):
                A, g, u, m = s.gather(ks, ins, rows); T, TE, rk = factor(A, g, Q, s.tol, True, int(l.dup[ks].sum())); place, m_ = rowsof(GE.indptr, rows); Gl = np.zeros((len(rows), len(cc))); Gl[np.repeat(np.arange(len(rows)), m_), np.searchsorted(cc, GE.indices[place])] = GE.data[place]
                ru = np.concatenate([a + b for a, b in zip(off, u) if b is not None]); X[ru] -= mm(TE[:m], Gl); P = El[np.searchsorted(fc, ins)] - mm(T, Gl); done[ins] = True; a, b = np.nonzero(P); PP.append((ins, np.bincount(a, minlength=len(ins)), i4(cc[b]), P[a, b])); del A, TE, P
                Gd = np.zeros((len(rows), len(ins))); s.at[ins] = np.arange(len(ins)); place, m_ = rowsof(Gr.indptr, rows); j = s.at[Gr.indices[place]]; w = j >= 0; Gd[np.repeat(np.arange(len(rows)), m_)[w], j[w]] = Gr.data[place][w]; s.at[ins] = -1; W = t - (t @ Gd) @ T; tc.add(s.fs[ins])
            else: W = t
            tcp.append(tc.n); w = np.flatnonzero((X != 0).any(0)); X = X[:, w]; lc[e] = cc[w].astype(np.int64); used[lc[e]] = True; blk[e] = s.block(tri(X) if len(w) else X[:0])
        mark('merge %d' % l.M.K); q.trp, q.tnp, q.tcp = map(np.array, (trp, tnp, tcp)); q.tr, q.tn, q.tc, q.T, q.W = tr.done(), tn.done(), tc.done(), Tg.done(), Wg.done(); del GE, X, El
        # the transfer: rows of the functions inside merged cells as made above, all others as interpolated
        z = np.flatnonzero(used); num = np.full(nE, -1, np.int64); num[z] = np.arange(len(z)); rest = np.flatnonzero(~done); cnt = np.zeros(l.n, np.int64); place, m_ = rowsof(E.indptr, rest); v = E.data[place]; j = num[E.indices[place]]; w = (v != 0) & (j >= 0); PP.append((rest, np.bincount(np.repeat(np.arange(len(rest)), m_)[w], minlength=len(rest)), i4(j[w]), v[w])); del E, place, v, j, w
        for i in range(len(PP) - 1):
            f, m_, j, v = PP[i]; j = num[j]; w = j >= 0; a = np.repeat(np.arange(len(f)), m_); PP[i] = (f, np.bincount(a[w], minlength=len(f)), i4(j[w]), v[w]) if not w.all() else (f, m_, i4(j), v)
        for f, m_, _, _ in PP: cnt[f] = m_
        ip = np.r_[0, np.cumsum(cnt)]; ix = np.empty(ip[-1], np.int32); pv = np.empty(ip[-1])
        while PP: f, m_, j, v = PP.pop(); a = np.repeat(ip[f] - np.r_[0, np.cumsum(m_)[:-1]], m_) + np.arange(m_.sum()); ix[a] = j; pv[a] = v
        P = sp.csr_matrix((pv, ix, ip), (l.n, len(z))); del ix, pv, f, m_, j, v, a; GP = Gr @ P; Gn = (sp.csr_matrix((np.array(vR), (np.array(rR), np.array(cR))), (ng, l.G.shape[0])) @ GP).tocsc(); del GP, Gr, rR, cR, vR; mark('transfer %d' % l.M.K)
        # which functions and cells keep their slots (loc.Loc.push)
        rn = np.diff(P.indptr); cn = np.bincount(P.indices, minlength=P.shape[1]); one = np.flatnonzero(rn == 1); one = one[P.data[P.indptr[one]] == 1.]; c1 = P.indices[P.indptr[one]]; ch = np.zeros(M.nc, bool); ch[np.concatenate([kids[c] for c in np.flatnonzero(~same)])] = True; q.ch = i4(s.cv[ch]); Sk = one[cn[c1] == 1]; touch = np.zeros(l.n, bool); touch[np.concatenate([l.lc[e] for e in np.flatnonzero(ch)])] = True; Sk = Sk[~touch[Sk]]; Sc = P.indices[P.indptr[Sk]]
        gs = np.full(len(z), -1, np.int64); gs[Sc] = s.fs[Sk]; N = np.flatnonzero(gs < 0); gs[N] = np.arange(s.nf, s.nf + len(N)); s.nf += len(N); A = np.setdiff1d(np.arange(l.n), Sk); q.N = (int(gs[N[0]]), int(s.nf)) if len(N) else (0, 0); u = np.isin(A, one); U = A[u]; W = A[~u]; q.uf = i4(s.fs[U]); q.uc = i4(gs[P.indices[P.indptr[U]]]); nsk = len(Sk); X = P[W]; P = None; q.wf = i4(s.fs[W]); q.ip = i4(X.indptr); q.ic = i4(gs[X.indices]); q.iv = X.data; q.nA = len(A); q.nS = nsk; del X
        assert (q.uc >= q.N[0]).all() and (q.ic >= q.N[0]).all(); inv = np.full(s.nf, -1, np.int64); inv[s.fs[one]] = gs[c1]; cv = np.full(Mc.nc, -1, np.int64)
        for c in np.flatnonzero(same):
            v = s.cv[kids[c][0]]; ix = s._vi.a[s._vp[v]:s._vp[v + 1]].copy(); jx = inv[ix]; assert (jx >= 0).all()
            if (jx == ix).all(): cv[c] = v
            else: cv[c] = s.version(s._vc[v], jx); s.nver_extra += 1
        lc = [num[x] for x in lc]
        for c in np.flatnonzero(~same): cv[c] = s.version(blk[c], gs[lc[c]])
        n = Box(); n.M = Mc; n.act = z; n.n = len(z); n.dup = dup; n.lc = lc; n.sets = s.colsets(Mc, z); n.G = Gn; n.grow = np.array(grow); n.gmean = np.array(gmean); n.vol = np.array(vol); n.adj = None; e_ = new[l.edge]; assert (e_ >= 0).all(); n.edge = np.unique(np.sort(e_[e_[:, 0] != e_[:, 1]], 1), axis=0); s.graph(n); s.fs, s.rs, s.cv, s.l = gs, np.concatenate(rs), cv, n; s.at = None; s.support()
    def end(s, q):
        l = s.l; s.at = np.full(l.n, -1, np.int64); rows, t, Q = s.cons(l, np.arange(l.M.nc)); o = np.argsort(rows); assert (o == np.arange(len(o))).all(); A, g, _, _ = s.gather(np.arange(l.M.nc), np.arange(l.n), rows); T, _, rk = factor(A, g, Q, s.tol, True, int(l.dup.sum())); Y, least = factor(A, g, Q, s.tol, False, int(l.dup.sum())); s.least = min(s.least, least); sv = Grow(float, 1 << 12); sq, sn = [0], []; s.keep(Y, sv, sq, sn); q.pp, q.pi, q.cp, q.ci, q.sn, q.sq, q.sv = np.array([0, l.n]), i4(s.fs), np.array([0, l.M.nc]), i4(s.cv), i4(sn), np.array(sq), sv.done(); s.T0 = np.array(T); s.f0 = i4(s.fs); s.r0 = i4(s.rs)
    def close(s):
        s.bp = np.array(s._bp, np.int64); del s.bp_; s.bv = s._b.done(); s.br = i4(s._br); s.yp = cum(s._br); s.vc = i4(s._vc); s.vp = np.array(s._vp, np.int64); s.vi = s._vi.done(); s._b = s._br = s._vc = s._vi = s._vp = None; s.fs = s.rs = s.cv = s.l = s.at = s.leaf_of = None; s.pos = np.full(s.nf, -1, np.int32); s.g = (s.vc, s.vp, s.vi, s.bp, s.br, s.bv, s.yp); s.offsets(); s.Lf.lat = s.Lf.cell = None
    # ---- the graph start (gs.py), read off the slots
    def graph_factor(s, gs):
        l = s.l; Lf = s.Lf; ip = np.empty(s.n, np.int64); ip[s.perm] = np.arange(s.n); at = np.empty(l.M.nc, np.int64); at[s.leaf_of] = np.arange(l.M.nc)
        def own(i):
            e = at[i]; R = s.root(s.cv[e]); j = np.searchsorted(l.lc[e], ip[Lf.ownu[i]]); return R[:, j]
        s.gr = gs.Graph(Lf, s.S, own, l.edge0)
