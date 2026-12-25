"""tc.py: tiles of leaves with a coarse part whose flux unknowns are closed cycles of a graph, in whole numbers. No rank cut: every row is a cut sum of a forest of largest capacity,
at its own size, and the number of rows is known from the graph. Tiles are solved exactly by one sparse factor each. A tile's selected functions come from block iteration and are
checked by one symmetric factor (its signs are counted). The code prints a refusal by itself."""
import time, numpy as np, scipy.linalg as sl, scipy.sparse as sp
from pypardiso import PyPardisoSolver
from wdisc import WDisc
from facemap import FaceMap
from flowf import Forest
SHIFT, PREF = 1e-8, 0
FL = {}                                                                          # arithmetic, counted where it is done
def fl(k, v): FL[k] = FL.get(k, 0.) + float(v)
def steps(lo, hi, tol=1e-8): c = hi / lo; return int(np.ceil(np.arccosh(1 / tol) / np.arccosh((c + 1) / (c - 1))))
def comps(n, e):
    up = list(range(n))
    def f(i):
        while up[i] != i: up[i] = up[up[i]]; i = up[i]
        return i
    for a, b in e: up[f(a)] = f(b)
    r = {}; return np.array([r.setdefault(f(i), len(r)) for i in range(n)], int), len(r)

def pardiso(M, mt, perm=None):
    M = M.tocoo(); N = M.shape[0]; u = M.row <= M.col; r, c, v = np.r_[M.row[u], np.arange(N)], np.r_[M.col[u], np.arange(N)], np.r_[M.data[u], np.zeros(N)]
    o = np.lexsort((c, r)); r, c, v = r[o], c[o], v[o]; new = np.r_[True, (r[1:] != r[:-1]) | (c[1:] != c[:-1])]; i = np.cumsum(new) - 1; w = np.zeros(i[-1] + 1); np.add.at(w, i, v); r, c = r[new], c[new]; ip = np.zeros(N + 1, np.int64); np.add.at(ip, r + 1, 1); M = sp.csr_matrix((w, c, np.cumsum(ip)), (N, N)); s = PyPardisoSolver(mtype=mt)
    for a, b in {1: 1, 2: 2, 8: 1, 10: 13, 11: int(perm is None), 13: int(perm is None), 18: -1, 19: -1, 21: 1}.items(): s.set_iparm(a, b)
    if perm is not None: s.perm = perm.astype(np.int32); s.set_iparm(36, 1)
    return M, s
def reduced(R, G, Rg, Gg, d, what):
    """the least energy on the rows as a quadratic form of boundary values g and flow columns d: rows and boundary kept by a sparse factor of R'R alone (positive), the rows then by a dense one"""
    n, m, ng = R.shape[1], G.shape[0], Rg.shape[1]; K, Kg = (R.T @ R).tocsr(), (R.T @ Rg).tocsr(); fl('products', (np.diff(R.indptr).astype(float)**2).sum() + 2 * float((np.diff(R.indptr) * np.diff(Rg.indptr)).sum()) + (np.diff(Rg.indptr).astype(float)**2).sum())
    M, s = pardiso(sp.bmat([[K, G.T, Kg], [G, None, Gg], [Kg.T, Gg.T, Rg.T @ Rg]], format='csr'), -2, np.r_[np.zeros(n), np.ones(m + ng)]); s.set_phase(12); nb = m + ng; S = s._call_pardiso(M, np.zeros(nb**2)).reshape(nb, nb); S = np.triu(S) + np.triu(S, 1).T if not np.tril(S, -1).any() else np.tril(S) + np.tril(S, -1).T; fl(what, 1e6 * float(s.get_iparm(19))); moved = int(s.get_iparm(14)); s.free_memory(everything=True)
    L = np.linalg.cholesky(-S[:m, :m]); C = sl.solve_triangular(L, np.hstack([S[:m, m:], -d]), lower=True); fl('rows out', m**3 / 3 + m * m * C.shape[1] + m * C.shape[1]**2); A = C.T @ C; A[:ng, :ng] += S[m:, m:]; return A, float(np.diag(L).min() / np.diag(L).max()), moved
class KKT:
    """least energy |R x|^2 / 2 on the rows G x = given; one sparse symmetric indefinite factor; signs and moved pivots counted"""
    def __init__(p, R, G, what, ref=2, most=1e-10):
        p.n, p.m = R.shape[1], G.shape[0]; K = (R.T @ R).tocsr(); fl('products', (np.diff(R.tocsr().indptr).astype(float)**2).sum()); p.M, s = pardiso(sp.bmat([[K, G.T], [G, None]], format='csr'), -2); p.ps = s; i = p.M.indptr[p.n:-1]; assert (p.M.indices[i] == np.arange(p.n, p.n + p.m)).all(); M1 = p.M.copy(); M1.data[i] = -SHIFT; s.factorize(M1); s.set_iparm(8, ref if ref else -0); p.ref = ref      # rows get a small diagonal in the factor only; the solve is refined with the matrix itself
        p.nnz, p.pos, p.neg, p.moved = int(s.get_iparm(18)), int(s.get_iparm(22)), int(s.get_iparm(23)), int(s.get_iparm(14)); fl(what, 1e6 * float(s.get_iparm(19))); p.what = what; r = np.random.default_rng(1); f, g = r.standard_normal((p.n, 1)), r.standard_normal((p.m, 1)); b = np.vstack([f, g]); s.set_phase(33); x = s._call_pardiso(p.M, np.asfortranarray(b)); e = b - p.M @ x - sp.triu(p.M, 1).T @ x; p.off = float(np.linalg.norm(e) / np.linalg.norm(b)); p.bad = p.neg != p.m or not p.off < most; fl(what + ' solves', 4. * p.nnz * (1 + ref))
    def __call__(p, f, g=None, count=True):
        b = np.vstack([f, np.zeros((p.m, f.shape[1])) if g is None else g]); x = p.ps._call_pardiso(p.M, np.asfortranarray(b))
        if count: fl(p.what + ' solves', 4. * p.nnz * f.shape[1] * (1 + p.ref))
        return x[:p.n]
    def free(p): p.ps.free_memory(everything=True)

class Tiles:
    def __init__(s, rig, planes, tau=1.5, keep=1.35, old=None, dc=None):
        t0 = time.time(); FL.clear(); s.tau, s.keep = tau, keep; s.why = []; s.t = {}
        dc = s.dc = dc or WDisc(rig)
        if not hasattr(dc, 'F'): dc.assemble()
        s.fm = FaceMap(dc); fl('map', s.fm.fl); Sp = dc.sp; nl = s.nl = dc.nl; n = s.n = dc.n; s.t['system'] = time.time() - t0; t0 = time.time()
        # every group of functions orthonormal in energy; groups keep their leaves
        s.Du = dc.sparse_root(); s.off = np.cumsum([0] + [len(D) for D in dc.D]); I, J, V = [], [], []; s.Tg = []; s.least = 1.
        s.gs = [np.array(sorted(g.supp)) for g in Sp.g]; s.gd = [np.arange(3 * Sp.off[j], 3 * Sp.off[j + 1]) for j in range(len(Sp.g))]; pos = [{c: i for i, c in enumerate(cc.tolist())} for cc in dc.cols]
        for q, d in zip(s.gs, s.gd):
            A = np.concatenate([dc.D[c][:, [pos[c][x] for x in d.tolist()]] for c in q]); w = np.linalg.norm(A, axis=0); r = np.linalg.qr(A / w, mode='r'); _, e, Vt = np.linalg.svd(r); s.least = min(s.least, e[-1] / e[0]); T = (Vt.T / e) / w[:, None]; s.Tg.append(T); I.append(np.repeat(d, len(d))); J.append(np.tile(d, len(d))); V.append(T.ravel()); fl('basis', 2 * A.shape[0] * len(d)**2 + 12 * len(d)**3)
        s.T0 = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)); s.T0T = s.T0.T.tocsr(); s.R = (s.Du @ s.T0).tocsr(); s.RT = s.R.T.tocsr(); s.F = (dc.F @ s.T0).tocsr(); s.Bm = (dc.Bm @ s.T0).tocsr(); s.cap = np.sqrt(np.asarray(s.F.multiply(s.F).sum(1)).ravel())
        fl('basis', 2 * sum(sum(len(c) * D.shape[0] * 27 for _ in (0,)) for c, D in zip(dc.cols, dc.D)))
        sg = dc.sg > 0; s.pa, s.pb = np.where(sg, dc.pi[:, 0], dc.pi[:, 1]), np.where(sg, dc.pi[:, 1], dc.pi[:, 0]); s.pi = np.stack([s.pa, s.pb], 1); s.one = np.ones(len(s.pa))
        # tiles, faces, corners
        cen = np.array([l.x0 + .5 * l.h for l in dc.leaves]); ti = np.stack([np.searchsorted(planes, cen[:, d]) for d in range(3)], 1); s.txy = sorted(set(map(tuple, ti.tolist()))); at = {t: k for k, t in enumerate(s.txy)}; s.tl = np.array([at[tuple(t)] for t in ti.tolist()]); s.nt = len(s.txy); s.leafs = [np.flatnonzero(s.tl == t) for t in range(s.nt)]
        s.gt = [tuple(sorted(set(s.tl[q].tolist()))) for q in s.gs]; fc = {}
        for j, t in enumerate(s.gt):
            if len(t) == 2: fc.setdefault(t, []).append(j)
        s.fg = fc; s.fc = {k: np.concatenate([s.gd[j] for j in v]) for k, v in sorted(fc.items())}; s.co = [np.concatenate([s.gd[j] for j, t in enumerate(s.gt) if len(t) > 2 and a in t] + [np.zeros(0, int)]).astype(int) for a in range(s.nt)]
        s.by = [[] for _ in range(nl)]
        for j, q in enumerate(s.gs): [s.by[c].append(j) for c in q]
        s.pt = np.stack([s.tl[s.pa], s.tl[s.pb]], 1); s.inp = [np.flatnonzero((s.pt == t).all(1)) for t in range(s.nt)]
        s.faces(); s.graph(); s.tiles(old); s.t['setup'] = time.time() - t0; t0 = time.time(); s.coarse(); s.patches(); s.t['rest'] = time.time() - t0; s.k0 = int(s.onleaf.max()); s.lo = 1 / tau; s.N = steps(s.lo, s.k0)
    def inside(s, cs):
        m = set(int(c) for c in cs); js = sorted({j for c in m for j in s.by[c] if m.issuperset(s.gs[j].tolist())}); return np.concatenate([s.gd[j] for j in js] + [np.zeros(0, int)]).astype(int)
    def rr(s, cs): return np.concatenate([np.arange(s.off[c], s.off[c + 1]) for c in cs])
    def rows(s, cs, F):
        """the rows of a set of leaves: cut sums of its own forest, each at its own size on the functions F; the three moments a leaf. -> forest, parts, sizes, rows on all functions"""
        cs = np.asarray(cs); lo = np.full(s.nl, -1); lo[cs] = np.arange(len(cs)); ps = np.flatnonzero((lo[s.pa] >= 0) & (lo[s.pb] >= 0)); fo = Forest(len(cs), np.stack([lo[s.pa[ps]], lo[s.pb[ps]]], 1).reshape(-1, 2), np.ones(len(ps)), s.cap[ps]); Zf = (fo.Z @ s.F[ps]).tocsr() if len(fo.t) else sp.csr_matrix((0, s.n)); b = s.Bm[(3 * cs[:, None] + np.arange(3)).ravel()]
        G = sp.vstack([Zf, b]).tocsr(); X = G[:, F]; w = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
        if not (w > 0).all(): s.why.append('a row without a function that can meet it'); w = np.where(w > 0, w, 1)
        return fo, lo, w, (sp.diags(1 / w) @ G).tocsr()
    def demand(s, fo, lo, w, parts, Y):
        """flows Y (parts x columns, along each part) through the outer parts of a leaf set -> what each cut sum must be; whole numbers times one size a column, so zeros stay zeros"""
        d = np.zeros((len(w), Y.shape[1]))
        if not Y.shape[1] or not len(parts): return d
        g = np.zeros((fo.nl, Y.shape[1])); a, b = lo[s.pa[parts]], lo[s.pb[parts]]; np.add.at(g, a[a >= 0], -Y[a >= 0]); np.add.at(g, b[b >= 0], Y[b >= 0]); y, left = fo.route(g); d[:len(fo.t)] = y[fo.t] / w[:len(fo.t), None]; r = [i for i in range(fo.nl) if fo.par[i] < 0]; assert not left[r].any() if len(r) else True, 'a flow that does not close'; return d
    # ---- faces between tiles ----
    def faces(s):
        s.K = {}; s.phi = []                                                     # phi: (face, part, tile rooms filled later)
        for k, f in s.fc.items():
            ps = np.flatnonzero((np.sort(s.pt, 1) == k).all(1)); q = s.F[ps][:, f].toarray() / s.cap[ps][:, None] if len(ps) else np.zeros((0, len(f))); q = q / np.linalg.norm(q, axis=1)[:, None] if len(ps) else q; nq = np.sqrt(np.asarray(s.F[ps][:, f].multiply(s.F[ps][:, f]).sum(1)).ravel()) if len(ps) else np.zeros(0); m = len(ps)
            Q, R = np.linalg.qr(q.T, mode='complete') if m else (np.eye(len(f)), np.zeros((len(f), 0))); fl('faces', 4 * len(f)**2 * m); C = np.linalg.solve(R[:m], np.eye(m)).T if m else np.zeros((0, 0)); s.flo = min(getattr(s, 'flo', 1.), float(1 / np.linalg.norm(C, 2)) if m else 1.); C = Q[:, :m] @ C     # C: q C = 1, unit flow a size nq
            lv = {t: np.unique(np.concatenate([s.gs[j][s.tl[s.gs[j]] == t] for j in s.fg[k]])) for t in k}; room = {}
            for t in k: lo = np.full(s.nl, -1); lo[lv[t]] = np.arange(len(lv[t])); e = [(lo[a], lo[b]) for a, b in s.pi[s.inp[t]] if lo[a] >= 0 and lo[b] >= 0]; c, _ = comps(len(lv[t]), e); room[t] = dict(zip(lv[t].tolist(), c.tolist()))
            gr = {}
            for i, p in enumerate(ps): a, b = (s.pa[p], s.pb[p]) if s.tl[s.pa[p]] == k[0] else (s.pb[p], s.pa[p]); gr.setdefault((room[k[0]][a], room[k[1]][b]), []).append(i)
            Dv, Dy = [], []
            for v in gr.values():
                i0 = v[int(np.argmax(nq[v]))]; s.phi.append((k, int(ps[i0]), C[:, i0] / nq[i0]))
                for i in v:
                    if i != i0:                                                  # the same net flow through another part; the way across is routed inside the tile
                        r = nq[i] / nq[i0]; Dv.append(C[:, i] - r * _sgn(s, ps[i], ps[i0], k) * C[:, i0]); y = np.zeros(m); y[i] = nq[i]; y[i0] = -nq[i] * _sgn(s, ps[i], ps[i0], k); Dy.append(y)
            nd = len(Dv); s.K[k] = dict(f=f, ps=ps, q=q, nq=nq, C=C, H=Q, m=m, lv=lv, Z=np.hstack([Q[:, m:]] + ([np.array(Dv).T] if nd else [])), Y=np.hstack([np.zeros((m, len(f) - m)), np.array(Dy).T if nd else np.zeros((m, 0))]), nd=nd)
    def graph(s):
        """rooms (joined leaves inside one tile) and the flux unknowns between them; closed cycles on the forest of largest capacity: whole numbers, their count known"""
        s.room = np.zeros(s.nl, int); nr = 0
        for t in range(s.nt): lo = np.full(s.nl, -1); lo[s.leafs[t]] = np.arange(len(s.leafs[t])); c, m = comps(len(s.leafs[t]), [(lo[a], lo[b]) for a, b in s.pi[s.inp[t]]]); s.room[s.leafs[t]] = c + nr; nr += m
        ph = [p for _, p, _ in s.phi]; cp = np.array([s.cap[p] for p in ph]); e = np.stack([s.room[s.pa[ph]], s.room[s.pb[ph]]], 1) if ph else np.zeros((0, 2), int); fo = Forest(nr, e, np.ones(len(e)), cp); s.cyc = []
        for f in range(len(e)):
            if fo.pos[f] < 0: s.cyc.append([(f, 1.)] + [(int(q), float(w)) for q, w in fo.way(e[f, 1], e[f, 0])])
        _, ns = comps(s.nl, s.pi); s.count = dict(rooms=nr, sets=ns, fluxes=len(e), balances=nr - ns, cycles=len(s.cyc), bridges=int(len(e) - len({q for c in s.cyc for q, _ in c})))
        if len(s.cyc) != len(e) - (nr - ns): s.why.append('a balance is missing')
        s.ccap = [cp[c[0][0]] for c in s.cyc]
    # ---- tiles ----
    def tiles(s, old):
        s.S = {}; s.T = []; s.sel = []; s.info = []
        for k, q in s.K.items():
            for t in k:
                lv = q['lv'][t]; F = s.inside(lv); fo, lo, w, G = s.rows(lv, F); r = s.rr(lv); Rl = s.R[r]; f = q['f']; Rf, Rg = Rl[:, F].tocsr(), Rl[:, f].toarray() @ q['Z']; fl('strips', 2 * Rl.nnz * q['Z'].shape[1])
                if len(F): p = KKT(Rf, G[:, F], 'strips'); d = s.demand(fo, lo, w, q['ps'], q['Y']); E = p(-(Rf.T @ Rg), d - G[:, f] @ q['Z']); p.free(); s.bad(p, 'strip'); W = Rf @ E + Rg
                else: E = np.zeros((0, Rg.shape[1])); W = Rg
                s.S[k, t] = dict(lv=lv, F=F, E=E, W=W, r={int(c): slice(a, b) for c, a, b in zip(lv, np.cumsum([0] + [s.off[c + 1] - s.off[c] for c in lv]), np.cumsum([s.off[c + 1] - s.off[c] for c in lv]))}); s.S[k, t]['S'] = W.T @ W; fl('strips', 2 * Rf.nnz * E.shape[1] + W.shape[0] * W.shape[1]**2)
        for t in range(s.nt): s.tile(t, old)
    def bad(s, p, what):
        if p.bad: s.why.append('%s: %d rows of %d seen, solves off by %.0e' % (what, p.neg, p.m, p.off))
        s.offs = getattr(s, 'offs', {}); s.offs[what] = max(s.offs.get(what, 0.), p.off); s.moved = getattr(s, 'moved', 0) + (p.moved > 0)
    def tile(s, t, old):
        cs = s.leafs[t]; F = s.inside(cs); co = s.co[t]; fs = [k for k in s.K if t in k]; fo, lo, w, G = s.rows(cs, F); R = s.R[s.rr(cs)]; Rf = R[:, F].tocsr(); g = np.concatenate([co] + [s.K[k]['f'] for k in fs]).astype(int); nc = len(co); ng = len(g); T = dict(F=F, co=co, fs=fs, cs=cs, fo=fo, lo=lo, w=w)
        # columns of boundary data with a flow: differences inside a face, cycles
        outer = np.concatenate([s.K[k]['ps'] for k in fs] + [np.zeros(0, int)]).astype(int); po = {int(p): i for i, p in enumerate(outer)}; Yd, ic, Yc = [], [], []; a = 0
        for k in fs: q = s.K[k]; y = np.zeros((len(outer), q['nd'])); y[a:a + q['m']] = q['Y'][:, len(q['f']) - q['m']:]; Yd.append(y); a += q['m']
        for c, cy in enumerate(s.cyc):
            y = np.zeros(len(outer)); hit = [(f, v) for f, v in cy if s.phi[f][1] in po]
            for f, v in hit: y[po[s.phi[f][1]]] = v * s.ccap[c]
            if hit: ic.append(c); Yc.append(y)
        nd = sum(y.shape[1] for y in Yd); Y = np.hstack(Yd + ([np.array(Yc).T] if ic else []) + [np.zeros((len(outer), 0))]); d = s.demand(fo, lo, w, outer, Y); Rg = R[:, g].tocsr()
        ny = Y.shape[1]; S, T['rc'], mv = reduced(Rf, G[:, F].tocsr(), Rg, G[:, g].tocsr(), d, 'tile reduced')
        if mv: s.why.append('tile reduced: %d pivots moved' % mv)
        # to flux-free corners, face coordinates, cycles
        X = np.zeros((ng, nc + sum(len(s.K[k]['Z'][0]) for k in fs) + len(ic))); X[:nc, :nc] = np.eye(nc); a = nc; b = nc; W = []; ia = []; Ls = []
        for k in fs:
            q = s.K[k]; m = len(q['f']); z = q['Z'].shape[1]
            if q['m'] and nc: X[a:a + m, :nc] = -q['C'] @ (s.F[q['ps']][:, co].toarray() / q['nq'][:, None])
            X[a:a + m, b:b + z] = q['Z']; ia.append((b - nc, b - nc + z)); a += m; b += z
        fa = {}; a = nc
        for k in fs: fa[k] = a; a += len(s.K[k]['f'])
        for j, c in enumerate(ic):
            for f, v in s.cyc[c]:
                k, p0, x = s.phi[f]
                if k in fa: X[fa[k]:fa[k] + len(x), b + j] += v * s.ccap[c] * x
        U = np.zeros((ny, X.shape[1])); a = 0
        for k, (i, j) in zip(fs, ia): e = s.K[k]['nd']; U[a:a + e, nc + j - e:nc + j] = np.eye(e); a += e
        U[nd:, b:] = np.eye(len(ic)); XX = np.vstack([X, U]); A = XX.T @ (S @ XX); A = (A + A.T) / 2; fl('change of face values', 8 * ng * sum(len(s.K[k]['f']) * (s.K[k]['m'] + s.K[k]['nd'] + nc * 0) for k in fs) + 4 * ng * nc * max(sum(s.K[k]['m'] for k in fs), 1) / 6)
        na = b - nc; Af = A[nc:b, nc:b]                                          # tile energy of face values, corners and flows at zero
        # least over corners and the flows that close; independent flows picked in whole numbers, cheapest first
        pick = []; H = np.zeros((len(ic), len(s.phi)))
        for j, c in enumerate(ic):
            for f, v in s.cyc[c]:
                if s.phi[f][1] in po: H[j, f] = v
        for j in np.argsort([A[b + j, b + j] / s.ccap[c]**2 for j, c in enumerate(ic)]):
            if np.linalg.matrix_rank(H[pick + [j]]) == len(pick) + 1: pick.append(j)
        fx = list(range(nc)) + [b + j for j in pick]; An = Af
        if fx: D = 1 / np.sqrt(A[fx, fx]); L = np.linalg.cholesky((A[np.ix_(fx, fx)] * D).T * D); C = sl.solve_triangular(L, (A[fx, nc:b].T * D).T, lower=True); An = Af - C.T @ C; fl('least over fixed', len(fx)**3 / 3 + len(fx)**2 * na + len(fx) * na**2)
        # energy of the pieces: outer strips, and what the strips inside the tile have over the tile's own least energy
        B = np.zeros((na, na)); In = np.zeros((na, na)); ta = s.tau / (s.tau - 1)
        for k, (i, j) in zip(fs, ia):
            o = k[0] if k[1] == t else k[1]; B[i:j, i:j] += .25 * s.S[k, o]['S']; q = s.S[k, t]; In[i:j, i:j] += q['S']
            for k2, (i2, j2) in zip(fs, ia):
                if i2 > i:
                    q2 = s.S[k2, t]
                    for c in q['r'].keys() & q2['r'].keys(): M = q['W'][q['r'][c]].T @ q2['W'][q2['r'][c]]; In[i:j, i2:j2] += M; In[i2:j2, i:j] += M.T; fl('pieces', 2 * (q['r'][c].stop - q['r'][c].start) * M.size)
        B += .25 * Af + .25 * ta * (In - Af); dg = 1 / np.sqrt(np.diag(An) + np.diag(B)); An, B = (An * dg).T * dg, (B * dg).T * dg; An, B = (An + An.T) / 2, (B + B.T) / 2; T.update(ia=ia, na=na, ic=ic, X=X, d=d, nd=nd, g=g, nc=nc, b=b)
        V, i = s.select(t, An, B, old, T, dg); s.sel.append(V); i.update(na=na, rooms=len(set(s.room[cs]))); s.info.append(i)
        # the functions themselves
        p = KKT(Rf, G[:, F], 'tile'); s.bad(p, 'tile'); cols = np.hstack([X[:, :nc], X[:, b:], X[:, nc:b] @ V]); dd = np.hstack([np.zeros((len(w), nc)), d[:, nd:], d[:, :nd] @ np.vstack([V[j - s.K[k]['nd']:j] for k, (_, j) in zip(fs, ia)] + [np.zeros((0, V.shape[1]))])]); T['H'] = p(-(Rf.T @ (Rg @ cols)), dd - G[:, g] @ cols); p.free(); T['V'] = V; s.T.append(T)
    def carry(s, old, t, T):
        """the last pose's functions by the names of the functions -> face values here (net flows dropped)"""
        m = old.txy.index(s.txy[t]) if s.txy[t] in old.txy else None
        if m is None: return np.zeros((T['na'], 0))
        if not hasattr(old, 'name'): old.name = {(g.kl, tuple(g.Ac.tolist()), tuple(map(tuple, g.own.tolist()))): j for j, g in enumerate(old.dc.sp.g)}
        Vo = old.sel[m]; To = old.T[m]; x = np.zeros((s.n, Vo.shape[1])); ov = np.zeros((s.n if old is s else old.n, Vo.shape[1]))
        for k, (a, b) in zip(To['fs'], To['ia']): ov[old.K[k]['f']] = old.K[k]['Z'] @ Vo[a:b]
        out = np.zeros((T['na'], Vo.shape[1]))
        for k, (a, b) in zip(T['fs'], T['ia']):
            q = s.K[k]
            for j in s.fg[k]:
                g = s.dc.sp.g[j]; i = old.name.get((g.kl, tuple(g.Ac.tolist()), tuple(map(tuple, g.own.tolist()))))
                if i is not None and len(old.gd[i]) == len(s.gd[j]): x[s.gd[j]] = np.linalg.solve(s.Tg[j], old.Tg[i] @ ov[old.gd[i]])
            v = x[q['f']]; nz = len(q['f']) - q['m']; out[a:a + nz] = q['Z'][:, :nz].T @ (v - q['C'] @ (q['q'] @ v))
        return out
    def select(s, t, A, B, old, T, dg):
        """face values whose pieces cost over tau: block iteration on B against C = A + B (positive also where a tile feels a function by rounding only), then ONE Cholesky factor says whether any is left"""
        na = len(A); C = A + B; o = dict(rounds=0, tries=0, ok=False); mk = s.keep / (1 + s.keep)
        try: L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError: s.why.append('tile %d: energy of its face values not positive to rounding' % t); return np.zeros((na, 0)), o
        fl('choose', na**3 / 3); r = np.random.default_rng(t); X = s.carry(old, t, T) / dg[:, None] if old is not None else np.zeros((na, 0)); X = X[:, np.linalg.norm(X, axis=0) > 0]; o['carried'] = X.shape[1]; X = np.hstack([X, r.standard_normal((na, 8 if X.shape[1] else min(40, na)))]); sol = lambda M: sl.cho_solve((L, True), M)
        def rr(M):
            M = M / np.linalg.norm(M, axis=0); w, Q = np.linalg.eigh(M.T @ (C @ M)); k = w > 1e-13 * w[-1]; M = M @ (Q[:, k] / np.sqrt(w[k])); BM = B @ M; w, Q = np.linalg.eigh(M.T @ BM); fl('choose', 4 * na * na * M.shape[1] + 8 * na * M.shape[1]**2); return w[::-1], M @ Q[:, ::-1], BM @ Q[:, ::-1]
        w, X, BX = rr(X)
        for tr in range(6):
            for it in range(2 if o['carried'] else 3):
                Y = sol(BX); fl('choose', 2 * na * na * Y.shape[1]); Y = Y - X * w; nw = int((w > .9 * mk).sum()) + 16; w, X, BX = rr(np.hstack([X, Y])); X, BX, w = X[:, :nw], BX[:, :nw], w[:nw]; o['rounds'] += 1
            V = X[:, w > mk]; o['tries'] += 1
            if s.sure(A, B, C, V, BX[:, w > mk]): o['ok'] = True; break
            X = np.hstack([X, r.standard_normal((na, 8))]); w, X, BX = rr(X)
        if not o['ok']: s.why.append('tile %d: the check of its number says no' % t)
        o['sel'] = V.shape[1]; return dg[:, None] * V, o
    ETA = 1e-10                                                                  # rounding allowance of the check; it moves the promised least value by under 1e-8 of itself
    def sure(s, A, B, C, V, BV):
        """with P the C-orthogonal projection on V: is tau A - (1 - P)'B(1 - P) + eta C positive? One Cholesky factor; a yes is a proof up to rounding"""
        n, m = V.shape; Y = C @ V; H = BV @ Y.T; M = (s.tau + s.ETA) * A - (1 - s.ETA) * B + H + H.T - Y @ ((V.T @ BV) @ Y.T); fl('check', 2 * n * n * m * 3 + n**3 / 3)
        try: np.linalg.cholesky(M); return True
        except np.linalg.LinAlgError: return False
    # ---- coarse part and patches ----
    def coarse(s):
        I, J, V = [], [], []
        def put(u, v, j):
            m = len(j)
            if m and len(u): I.append(np.repeat(u, m)); J.append(np.tile(j, len(u))); V.append(v.ravel())
        cn = np.full(s.n, -1); al = np.unique(np.concatenate(s.co)) if s.nt else []; cn[al] = np.arange(len(al)); nc = len(al); put(al, np.eye(nc), np.arange(nc)); m = nc + len(s.cyc)
        for k, q in s.K.items():
            X = s.F[q['ps']][:, al].tocsc(); j = np.flatnonzero(np.diff(X.indptr)) if q['m'] else np.zeros(0, int)
            if len(j): put(q['f'], -q['C'] @ (X[:, j].toarray() / q['nq'][:, None]), j)
        xc = {}
        for c, cy in enumerate(s.cyc):
            for f, v in cy: k, _, x = s.phi[f]; put(s.K[k]['f'], (v * s.ccap[c] * x)[:, None], np.array([nc + c]))
        s.nfix = m; s.no = []
        for t, T in enumerate(s.T):
            jf = np.r_[cn[T['co']], nc + np.array(T['ic'], int)]; H = T['H']; a = len(jf); put(T['F'], H[:, :a], jf); v = T['V']; j = np.arange(m, m + v.shape[1]); m += v.shape[1]; s.no.append(j); lo = np.full(s.n, -1); lo[T['F']] = np.arange(len(T['F'])); z = H[:, a:].copy()
            for k, (p, q) in zip(T['fs'], T['ia']): e = s.S[k, t]; z[lo[e['F']]] -= .5 * e['E'] @ v[p:q]; o = s.S[k, k[0] if k[1] == t else k[1]]; put(o['F'], .5 * o['E'] @ v[p:q], j); put(s.K[k]['f'], .5 * s.K[k]['Z'] @ v[p:q], j); fl('functions', 4 * (e['E'].size + o['E'].size) * v.shape[1] / max(v.shape[0], 1) * (q - p) / max(q - p, 1))
            put(T['F'], z, j); del T['H']
        V = np.concatenate(V); s.C = sp.csr_matrix((V, (np.concatenate(I), np.concatenate(J))), (s.n, m)); s.C.eliminate_zeros(); s.CT = s.C.T.tocsr(); s.m = m; E = np.zeros((m, m))
        for i in range(s.nl):
            M = (s.R[s.off[i]:s.off[i + 1]] @ s.C).tocsc(); j = np.flatnonzero(np.diff(M.indptr)); M = M[:, j].toarray(); E[np.ix_(j, j)] += M.T @ M; fl('coarse matrix', 2 * 81 * 81 * len(j) + 81 * len(j)**2)
        s.dg = 1 / np.sqrt(np.diag(E)); E = (E * s.dg).T * s.dg; s.Ec = E; fl('coarse factor', m**3 / 3)
        try: s.Lc = np.linalg.cholesky(E); s.cpiv = float(np.diag(s.Lc).min()**2)
        except np.linalg.LinAlgError: s.why.append('coarse matrix not positive to rounding'); w, Q = np.linalg.eigh(E); s.cpiv = float(w[0]); k = w > 1e-12 * w[-1]; s.Lc = None; s.Qc = Q[:, k] / np.sqrt(w[k])
    def Q(s, r):
        y = s.dg[:, None] * (s.CT @ r); y = sl.cho_solve((s.Lc, True), y) if s.Lc is not None else s.Qc @ (s.Qc.T @ y); return s.C @ (s.dg[:, None] * y)
    def patches(s):
        s.P = []; s.onleaf = np.zeros(s.nl, int)
        for t, T in enumerate(s.T):
            cs = np.unique(np.concatenate([T['cs']] + [s.S[k, k[0] if k[1] == t else k[1]]['lv'] for k in T['fs']])); s.onleaf[cs] += 1; F = s.inside(cs); _, _, w, G = s.rows(cs, F); p = KKT(s.R[s.rr(cs)][:, F].tocsr(), G[:, F], 'patch', PREF, 1e-5); s.bad(p, 'patch'); s.P.append((F, p))
        for q in s.S.values(): q.pop('W', None); q.pop('S', None)
    def E(s, r):
        x = np.zeros_like(r)
        for F, p in s.P: x[F] += p(r[F], count=False)
        return x
    # ---- vectors: u in the leaf system's own functions; r a residual there ----
    def Ku(s, x): return s.Du.T @ (s.Du @ x)
    def M(s, r):
        r = s.T0T @ r; z = s.Q(r); y = s.E(r - s.RT @ (s.R @ z)); y = z + y - s.Q(s.RT @ (s.R @ y)); return s.fm.back(s.T0 @ y)
    def en(s, x): return np.linalg.norm(s.Du @ x, axis=0)
    def solve(s, b, N=None, tol=1e-8):
        """the promised number of steps from zero; b: forces. -> answer, bound of the error in the energy, refusals"""
        a, h = s.lo, s.k0; N = N or s.N; rest = s.fm.rest; f = rest(b); t = (h + a) / 2; de = (h - a) / 2; s1 = t / de; rho = 1 / s1; x = np.zeros_like(f); r = f.copy(); d = s.M(r) / t
        for _ in range(N): x = x + d; r = rest(b - s.Ku(x)); rn = 1 / (2 * s1 - rho); z = s.M(r); d = rn * rho * d + 2 * rn / de * z; rho = rn
        r = rest(b - s.Ku(x)); e = np.sqrt(np.abs((r * s.M(r)).sum(0)) / a) / np.maximum(s.en(x), 1e-300); why = list(s.why)
        rw = s.fm.rows(s.fm.res((np.zeros((s.F.shape[0], x.shape[1])), np.zeros((s.Bm.shape[0], x.shape[1]))), x)) / np.maximum(s.en(x), 1e-300)
        if not (e < 3 * tol).all(): why.append('bound of the error %.1e after %d steps' % (e.max(), N))
        if not (rw < tol).all(): why.append('a row off by %.1e of its own size' % rw.max())
        return x, e, rw, why
    def memory(s):
        """numbers kept, in vectors of the unknowns"""
        n = s.n; cs = lambda M: 1.5 * M.nnz; o = dict(patches=1.05 * sum(p.nnz for _, p in s.P) / n, coarse_functions=cs(s.C) / n, coarse_factor=s.m**2 / 2 / n, roots=sum(D.size / 2 for D in s.dc.D) / n, map=(cs(s.F) + cs(s.Bm) + cs(s.fm.C) + cs(s.fm.Q)) / n, basis=sum(T.size for T in s.Tg) / n); o['all'] = sum(o.values()); return o
def _sgn(s, p, q, k): return 1. if (s.tl[s.pa[p]] == k[0]) == (s.tl[s.pa[q]] == k[0]) else -1.
