"""tc.py: tiles of leaves with a coarse part whose flux unknowns are closed cycles of a graph, in whole numbers. No rank cut: every row is a cut sum of a forest of largest capacity,
at its own size, and the number of rows is known from the graph. Tiles are solved exactly by one sparse factor each. A tile's selected functions come from block iteration and are
checked by one symmetric factor (its signs are counted). The code prints a refusal by itself."""
import time, numpy as np, scipy.linalg as sl, scipy.sparse as sp
from pypardiso import PyPardisoSolver
from wdisc import WDisc
from facemap import FaceMap
from flowf import Forest
import plan, sparsechol
SHIFT = 1e-8
PLANT = [False]
LOSE = [0]                                                                       # controls: 1 each group of a leaf's own functions freed of the moments alone (the form before the repair); 2 one function left out
class Refusal(Exception): pass
def chol(M, what):
    """a Cholesky factor, or a refusal that says what was not positive"""
    try: return np.linalg.cholesky(M)
    except np.linalg.LinAlgError: raise Refusal(what)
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
    L = np.linalg.cholesky(-S[:m, :m]); C = sl.solve_triangular(L, np.hstack([S[:m, m:], -d]), lower=True); fl('rows out', m**3 / 3 + m * m * C.shape[1] + m * C.shape[1]**2); A = C.T @ C; A[:ng, :ng] += S[m:, m:]; return A, float(np.diag(L).min() / np.diag(L).max()) if m else 1., moved
class KKT:
    """least energy |R x|^2 / 2 on the rows G x = given; one sparse symmetric indefinite factor; signs and moved pivots counted"""
    def __init__(p, R, G, what, ref=0, most=1e-5):
        p.n, p.m = R.shape[1], G.shape[0]; K = (R.T @ R).tocsr(); fl('products', (np.diff(R.tocsr().indptr).astype(float)**2).sum()); p.M, s = pardiso(sp.bmat([[K, G.T], [G, None]], format='csr'), -2); p.ps = s; i = p.M.indptr[p.n:-1]; assert (p.M.indices[i] == np.arange(p.n, p.n + p.m)).all(); M1 = p.M.copy(); M1.data[i] = -SHIFT; s.factorize(M1); s.set_iparm(8, 0); p.ref = ref; p.X = (p.M + sp.triu(p.M, 1).T).tocsr() if ref else None      # rows get a small diagonal in the factor only; what it leaves in the rows, 1e-8 of a function's size, is put back in every step; ref solves more would take it to rounding
        p.nnz, p.pos, p.neg, p.moved = int(s.get_iparm(18)), int(s.get_iparm(22)), int(s.get_iparm(23)), int(s.get_iparm(14)); fl(what, 1e6 * float(s.get_iparm(19))); p.what = what; r = np.random.default_rng(1); f, g = r.standard_normal((p.n, 1)), r.standard_normal((p.m, 1)); b = np.vstack([f, g]); s.set_phase(33); x = p.raw(b); e = b - p.M @ x - sp.triu(p.M, 1).T @ x; p.off = float(np.linalg.norm(e) / np.linalg.norm(b)); p.bad = p.neg != p.m or not p.off < most; fl(what + ' solves', 4. * p.nnz * (1 + ref))
    def __call__(p, f, g=None, count=True):
        b = np.vstack([f, np.zeros((p.m, f.shape[1])) if g is None else g]); x = p.raw(b)
        if count: fl(p.what + ' solves', 4. * p.nnz * f.shape[1] * (1 + p.ref))
        return x[:p.n]
    def raw(p, b):
        x = p.ps._call_pardiso(p.M, np.asfortranarray(b))
        for _ in range(p.ref): x = x + p.ps._call_pardiso(p.M, np.asfortranarray(b - p.X @ x))
        return x
    def free(p): p.ps.free_memory(everything=True)

def build(rig, dc=None, most=3):
    """the form on the cheapest planes; where it refuses at its set-up, on the next set with no direction in common, at most `most` sets; the work of all is counted"""
    tried = []; said = []; work = {}; P = None; s = None
    for i in range(most):
        k = Kept(); k.dc, k.old = dc, s
        try: s = Tiles(rig, P, dc=dc, hold=k); bad = s.short() + s.gw
        except Refusal as E: s = None; bad = [str(E)]
        for a, b in FL.items(): work[a] = work.get(a, 0.) + b
        FL.clear(); FL.update(work); dc = k.dc; k0 = k if i == 0 else k0; tried.append(k.planes)
        if not bad: break
        said.append(bad[0]); P = plan.other(k0, tried)
        if P is None: break
        if i < most - 1 and s is not None: [p.free() for _, p in s.P]; s = None
    if s is None: raise Refusal('; then '.join(said))
    s.said = said; s.asked = getattr(k0, 'asked', 0); s.guess = getattr(k0, 'guess', 0.); return s
class Kept: pass
class Tiles:
    def __init__(s, rig, planes=None, tau=1.5, keep=1.35, old=None, dc=None, hold=None):
        t0 = time.time(); FL.clear(); s.tau, s.keep = tau, keep; s.why = []; s.t = {}
        dc = s.dc = dc or WDisc(rig)
        if not hasattr(dc, 'F'): dc.assemble()
        s.fm = FaceMap(dc); fl('map', s.fm.fl); Sp = dc.sp; nl = s.nl = dc.nl; n = s.n = dc.n; s.t['system'] = time.time() - t0; t0 = time.time()
        # every group of functions orthonormal in energy; groups keep their leaves
        s.Du = dc.sparse_root(); s.off = np.cumsum([0] + [len(D) for D in dc.D]); I, J, V = [], [], []; s.Tg = []; s.least = 1.
        s.gs = [np.array(sorted(g.supp)) for g in Sp.g]; s.gd = [np.arange(3 * Sp.off[j], 3 * Sp.off[j + 1]) for j in range(len(Sp.g))]; pos = [{c: i for i, c in enumerate(cc.tolist())} for cc in dc.cols]; s.pos = pos
        # first every function is freed of the leaf's three moments by the leaf's own functions (exact, inside the leaf); then each group is made orthonormal in energy
        Qo = [dc.Q[c[len(c) - k:]][:, 3 * i:3 * i + 3].toarray() for i, (c, k) in enumerate(zip(dc.cols, dc.no))]; Bi = [dc.Bm[3 * i:3 * i + 3][:, c].toarray() for i, c in enumerate(dc.cols)]; s.nz = 0; gd = []; Rb = []; ow = {}
        for j, q in enumerate(s.gs):
            if len(q) == 1: ow.setdefault(q[0], []).append(j)
        s.more = sum(len(v) - 1 for v in ow.values()); s.rank = True
        for j, (q, d) in enumerate(zip(s.gs, s.gd)):
            A = []; L = []; own = len(q) == 1
            if own and LOSE[0] != 1:                                             # all groups of a leaf's own functions together: only three combinations a leaf have a moment
                if j != ow[q[0]][0]: s.Tg.append(np.zeros((len(d), 0))); gd.append(np.zeros(0, int)); continue
                d = np.concatenate([s.gd[i] for i in ow[q[0]]])
            if own:                                                              # a leaf's own functions: those without a moment
                c = q[0]; at = [pos[c][x] for x in d.tolist()]; w0 = np.linalg.norm(dc.D[c][:, at], axis=0); hh = Bi[c][:, at] / w0; N0 = np.linalg.qr(hh.T, mode='complete')[0][:, 3 + (LOSE[0] == 2 and c == int(np.argmax(dc.no))):] / w0[:, None]; A = dc.D[c][:, at] @ N0
            else:
                for c in q: at = [pos[c][x] for x in d.tolist()]; k = dc.no[c]; X = Qo[c] @ Bi[c][:, at]; L.append((c, X)); A.append(dc.D[c][:, at] - dc.D[c][:, len(dc.cols[c]) - k:] @ X); fl('basis', 2 * len(dc.D[c]) * k * len(d) + 6 * k * len(d))
                A = np.concatenate(A); N0 = np.eye(len(d))
            m = A.shape[1]; s.Tg.append(np.zeros((len(d), 0))); gd.append(np.arange(s.nz, s.nz + m)); s.nz += m
            if not m: continue
            w = np.linalg.norm(A, axis=0); r = np.linalg.qr(A / w, mode='r'); _, e, Vt = np.linalg.svd(r); s.least = min(s.least, e[-1] / e[0]); s.rank &= bool(e[-1] > 1e-15 * len(w) * e[0]); T = N0 @ ((Vt.T / e) / w[:, None]); s.Tg[j] = T; fl('basis', 2 * A.shape[0] * m**2 + 12 * m**3 + 2 * A.shape[0] * m * m)
            z = gd[j]; I.append(np.repeat(d, m)); J.append(np.tile(z, len(d))); V.append(T.ravel())
            for c, X in L: o = dc.cols[c][len(dc.cols[c]) - dc.no[c]:]; I.append(np.repeat(o, m)); J.append(np.tile(z, len(o))); V.append(-(X @ T).ravel())
        s.gu, s.gd = s.gd, gd; nn = s.nz
        s.T0 = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, nn)); s.T0.sum_duplicates(); s.T0T = s.T0.T.tocsr(); s.R = (s.Du @ s.T0).tocsr(); s.F = (dc.F @ s.T0).tocsr(); s.F.data[abs(s.F.data) < 0] = 0; s.cap = np.sqrt(np.asarray(s.F.multiply(s.F).sum(1)).ravel()); s.moment = float(abs(dc.Bm @ s.T0).max())
        I, J, V = [], [], []; k0 = 0                                             # leaf roots to triangles
        s.R.sort_indices()
        for c in range(nl): M = s.R[s.off[c]:s.off[c + 1]]; j = np.unique(M.indices); M = M[:, j].toarray(); m = min(M.shape); M = np.linalg.qr(M, mode='r') if len(M) > 1 else M; fl('basis', 2 * len(j)**3); a, b = np.nonzero(M); I.append(a + k0); J.append(j[b]); V.append(M[a, b]); Rb.append(k0); k0 += len(M)
        s.off = np.array(Rb + [k0]); s.R = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (k0, nn)); s.RT = s.R.T.tocsr()
        # the map by faces in the new functions: carriers of the forest's parts, read and put back
        I, J, V = [], [], []
        for q, d, z, T in zip(s.gs, s.gu, s.gd, s.Tg):
            if len(q) > 1: X = np.linalg.inv(T); I.append(np.repeat(z, len(d))); J.append(np.tile(d, len(z))); V.append(X.ravel())
        fo = s.fm.fo; s.Cz = (sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (nn, n)) @ s.fm.C).tocsr(); s.CzT = s.Cz.T.tocsr(); w = s.cap[fo.t]; s.Fz = (sp.diags(1 / w) @ fo.Z @ s.F).tocsr(); s.FzT = s.Fz.T.tocsr(); s.Cz = (s.Cz @ sp.diags(w)).tocsr(); s.CzT = s.Cz.T.tocsr(); s.maperr = float(abs(s.Fz @ s.Cz - sp.identity(len(w))).max()) if len(w) else 0.
        sg = dc.sg > 0; s.pa, s.pb = np.where(sg, dc.pi[:, 0], dc.pi[:, 1]), np.where(sg, dc.pi[:, 1], dc.pi[:, 0]); s.pi = np.stack([s.pa, s.pb], 1); s.one = np.ones(len(s.pa))
        # tiles, faces, corners
        cen = np.array([l.x0 + .5 * l.h for l in dc.leaves]); planes = s.planes = plan.choose(s, rig, cen) if planes is None else plan.three(planes)
        if hold is not None: hold.planes = planes; hold.dc = dc; hold.seen, hold.asked, hold.guess = getattr(s, 'seen', {}), getattr(s, 'asked', 0), getattr(s, 'guess', 0.)
        fl('planes', getattr(s, 'asked', 0) * 60. * len(s.gs)); s.hits = plan.hits(rig, planes)
        if s.hits: raise Refusal('a finer region lies with a face on a tile plane and reaches from one plane to the next: the flows through that face cannot be set part by part; choose other planes')
        ti = np.stack([np.searchsorted(planes[d], cen[:, d]) for d in range(3)], 1); s.txy = sorted(set(map(tuple, ti.tolist()))); at = {t: k for k, t in enumerate(s.txy)}; s.tl = np.array([at[tuple(t)] for t in ti.tolist()]); s.nt = len(s.txy); s.leafs = [np.flatnonzero(s.tl == t) for t in range(s.nt)]
        s.gt = [tuple(sorted(set(s.tl[q].tolist()))) for q in s.gs]; fc = {}
        for j, t in enumerate(s.gt):
            if len(t) == 2: fc.setdefault(t, []).append(j)
        s.fg = fc; s.fc = {k: np.concatenate([s.gd[j] for j in v]) for k, v in sorted(fc.items())}; s.co = [np.concatenate([s.gd[j] for j, t in enumerate(s.gt) if len(t) > 2 and a in t] + [np.zeros(0, int)]).astype(int) for a in range(s.nt)]
        s.by = [[] for _ in range(nl)]
        for j, q in enumerate(s.gs): [s.by[c].append(j) for c in q]
        s.pt = np.stack([s.tl[s.pa], s.tl[s.pb]], 1); s.inp = [np.flatnonzero((s.pt == t).all(1)) for t in range(s.nt)]
        s.faces(); s.graph(); s.tiles(old); s.t['setup'] = time.time() - t0; t0 = time.time(); s.coarse(); s.patches(); s.t['rest'] = time.time() - t0; s.k0 = int(s.onleaf.max()); s.lo = 1 / tau; s.N = steps(s.lo, s.k0); s.guard()
    def inside(s, cs):
        m = set(int(c) for c in cs); js = sorted({j for c in m for j in s.by[c] if m.issuperset(s.gs[j].tolist())}); return np.concatenate([s.gd[j] for j in js] + [np.zeros(0, int)]).astype(int)
    def rr(s, cs): return np.concatenate([np.arange(s.off[c], s.off[c + 1]) for c in cs])
    def wide(s, cs, t):
        """a strip of tile t: where two of its leaves are joined only by parts that no function inside the strip can feed (surfaces of several regions in one plane), the leaves of the smallest group that can are added"""
        cs = np.asarray(cs); home = set(s.leafs[t].tolist())
        while True:
            lo = np.full(s.nl, -1); lo[cs] = np.arange(len(cs)); ps = np.flatnonzero((lo[s.pa] >= 0) & (lo[s.pb] >= 0)); F = s.inside(cs); X = s.F[ps][:, F]; fed = np.asarray(X.multiply(X).sum(1)).ravel() > 0; e = np.stack([lo[s.pa[ps]], lo[s.pb[ps]]], 1); c, _ = comps(len(cs), e[fed].tolist()); cut = ps[(c[e[:, 0]] != c[e[:, 1]])]
            if not len(cut): return cs
            m = set(cs.tolist()); best = None
            for p in cut.tolist():
                for j in set(s.by[s.pa[p]]) & set(s.by[s.pb[p]]):
                    g = set(s.gs[j].tolist())
                    if g <= home and not g <= m and s.F[p][:, s.gd[j]].nnz: best = min(best, (len(g - m), j)) if best else (len(g - m), j)
            if best is None: return cs
            s.widened = getattr(s, 'widened', 0) + 1; cs = np.array(sorted(m | set(s.gs[best[1]].tolist())))
    def rows(s, cs, F):
        """the rows of a set of leaves: cut sums of its own forest, each at its own size on the functions F -> forest, parts, sizes, rows on all functions"""
        cs = np.asarray(cs); lo = np.full(s.nl, -1); lo[cs] = np.arange(len(cs)); ps = np.flatnonzero((lo[s.pa] >= 0) & (lo[s.pb] >= 0)); fo = Forest(len(cs), np.stack([lo[s.pa[ps]], lo[s.pb[ps]]], 1).reshape(-1, 2), np.ones(len(ps)), s.cap[ps]); Zf = (fo.Z @ s.F[ps]).tocsr() if len(fo.t) else sp.csr_matrix((0, s.nz)); G = Zf; X = G[:, F]; w = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
        if not (w > 0).all(): s.why.append('a row without a function that can meet it'); w = np.where(w > 0, w, 1)
        return fo, lo, w, (sp.diags(1 / w) @ G).tocsr()
    def demand(s, fo, lo, w, parts, Y):
        """flows Y (parts x columns, along each part) through the outer parts of a leaf set -> what each cut sum must be; whole numbers times one size a column, so zeros stay zeros"""
        d = np.zeros((len(w), Y.shape[1]))
        if not Y.shape[1] or not len(parts): return d
        g = np.zeros((fo.nl, Y.shape[1])); a, b = lo[s.pa[parts]], lo[s.pb[parts]]; np.add.at(g, a[a >= 0], -Y[a >= 0]); np.add.at(g, b[b >= 0], Y[b >= 0]); y, left = fo.route(g); d[:len(fo.t)] = y[fo.t] / w[:len(fo.t), None]; r = [i for i in range(fo.nl) if fo.par[i] < 0]; assert not left[r].any() if len(r) else True, 'a flow that does not close'; return d
    # ---- faces between tiles ----
    def faces(s):
        s.K = {}; s.phi1 = []; s.phi = []                                                     # phi: (face, part, tile rooms filled later)
        for k, f in s.fc.items():
            ps = np.flatnonzero((np.sort(s.pt, 1) == k).all(1)); q = s.F[ps][:, f].toarray() / s.cap[ps][:, None] if len(ps) else np.zeros((0, len(f))); q = q / np.linalg.norm(q, axis=1)[:, None] if len(ps) else q; nq = np.sqrt(np.asarray(s.F[ps][:, f].multiply(s.F[ps][:, f]).sum(1)).ravel()) if len(ps) else np.zeros(0); m = len(ps)
            h_, tau_ = np.linalg.qr(q.T, mode='raw') if m else (np.zeros((0, len(f))), np.zeros(0)); h_ = np.asfortranarray(h_.T); Q = sl.lapack.dormqr('L', 'N', h_, tau_, np.eye(len(f)), 64 * len(f))[0] if m else np.eye(len(f)); R = np.triu(h_[:m]) if m else np.zeros((0, 0)); fl('faces', 4 * len(f)**2 * m); C = np.linalg.solve(R, np.eye(m)).T if m else np.zeros((0, 0)); C1 = C; s.flo = min(getattr(s, 'flo', 1.), float(1 / np.linalg.norm(C, 2)) if m else 1.); C = Q[:, :m] @ C     # C: q C = 1, unit flow a size nq
            lv = {t: np.unique(np.concatenate([s.gs[j][s.tl[s.gs[j]] == t] for j in s.fg[k]])) for t in k}; lv = {t: s.wide(c, t) for t, c in lv.items()}; room = {}
            for t in k: lo = np.full(s.nl, -1); lo[lv[t]] = np.arange(len(lv[t])); e = [(lo[a], lo[b]) for a, b in s.pi[s.inp[t]] if lo[a] >= 0 and lo[b] >= 0]; c, _ = comps(len(lv[t]), e); room[t] = dict(zip(lv[t].tolist(), c.tolist()))
            gr = {}
            for i, p in enumerate(ps): a, b = (s.pa[p], s.pb[p]) if s.tl[s.pa[p]] == k[0] else (s.pb[p], s.pa[p]); gr.setdefault((room[k[0]][a], room[k[1]][b]), []).append(i)
            Dv, Dy, di = [], [], []
            for v in gr.values():
                i0 = v[int(np.argmax(nq[v]))]; s.phi.append((k, int(ps[i0]), C[:, i0] / nq[i0])); s.phi1.append(C1[:, i0] / nq[i0])
                for i in v:
                    if i != i0:                                                  # the same net flow through another part; the way across is routed inside the tile
                        r = nq[i] / nq[i0]; Dv.append(C[:, i] - r * _sgn(s, ps[i], ps[i0], k) * C[:, i0]); y = np.zeros(m); y[i] = nq[i]; y[i0] = -nq[i] * _sgn(s, ps[i], ps[i0], k); Dy.append(y); di.append(i)
            nd = len(Dv); s.K[k] = dict(di=di, h=h_, tau=tau_, C1=C1, f=f, ps=ps, q=q, nq=nq, C=C, H=Q, m=m, lv=lv, Z=np.hstack([Q[:, m:]] + ([np.array(Dv).T] if nd else [])), Y=np.hstack([np.zeros((m, len(f) - m)), np.array(Dy).T if nd else np.zeros((m, 0))]), nd=nd, D1=(Q[:, :m].T @ np.array(Dv).T) if nd else np.zeros((m, 0)))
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
        U[nd:, b:] = np.eye(len(ic)); XX = np.vstack([X, U])
        for sd in (0, 1):                                                        # both sides: the faces' reflectors, then what is left is sparse
            for k in fs:
                q = s.K[k]
                if q['m']: i = slice(fa[k], fa[k] + len(q['f'])); S[i] = sl.lapack.dormqr('L', 'T', q['h'], q['tau'], np.asfortranarray(S[i]), 64 * S.shape[1])[0]; fl('change of face values', 4 * len(q['f']) * q['m'] * S.shape[1])
            S = S.T
        X1 = np.zeros_like(XX); X1[:nc, :nc] = np.eye(nc); X1[ng:] = U
        for k, (p0, p1) in zip(fs, ia):
            q = s.K[k]; m, i, nz = q['m'], fa[k], len(q['f']) - q['m']; X1[i + m:i + m + nz, nc + p0:nc + p0 + nz] = np.eye(nz); X1[i:i + m, nc + p0 + nz:nc + p1] = q['D1']
            if m and nc: X1[i:i + m, :nc] = -q['C1'] @ (s.F[q['ps']][:, co].toarray() / q['nq'][:, None])
        for j, c in enumerate(ic):
            for f, v in s.cyc[c]:
                k, p0, x = s.phi[f]
                if k in fa: X1[fa[k]:fa[k] + s.K[k]['m'], b + j] += v * s.ccap[c] * s.phi1[f]
        X1 = sp.csr_matrix(X1).T.tocsr(); A = X1 @ (X1 @ S).T; fl('change of face values', 4 * X1.nnz * len(S)); A = (A + A.T) / 2
        na = b - nc; Af = A[nc:b, nc:b]                                          # tile energy of face values, corners and flows at zero
        # least over corners and the flows that close; independent flows picked in whole numbers, cheapest first
        pick = []; H = np.zeros((len(ic), len(s.phi)))
        for j, c in enumerate(ic):
            for f, v in s.cyc[c]:
                if s.phi[f][1] in po: H[j, f] = v
        for j in np.argsort([A[b + j, b + j] / s.ccap[c]**2 for j, c in enumerate(ic)]):
            if np.linalg.matrix_rank(H[pick + [j]]) == len(pick) + 1: pick.append(j)
        fx = list(range(nc)) + [b + j for j in pick]; An = Af
        if fx: Q = A[np.ix_(fx, fx)]; Q[np.diag_indices(len(fx))] += s.ETA * np.r_[np.ones(nc), np.diag(Q)[nc:]]; D = 1 / np.sqrt(np.diag(Q)); L = chol((Q * D).T * D, 'tile %d: energy of its corner values and flows not positive to rounding' % t)     # a corner function may be felt by rounding only: the same allowance as in the check
        if fx: C = sl.solve_triangular(L, (A[fx, nc:b].T * D).T, lower=True); An = Af - C.T @ C; fl('least over fixed', len(fx)**3 / 3 + len(fx)**2 * na + len(fx) * na**2)
        # energy of the pieces: outer strips, and what the strips inside the tile have over the tile's own least energy
        B = np.zeros((na, na)); In = np.zeros((na, na)); ta = s.tau / (s.tau - 1)
        for k, (i, j) in zip(fs, ia):
            o = k[0] if k[1] == t else k[1]; B[i:j, i:j] += .25 * s.S[k, o]['S']; q = s.S[k, t]; In[i:j, i:j] += q['S']
            for k2, (i2, j2) in zip(fs, ia):
                if i2 > i:
                    q2 = s.S[k2, t]
                    for c in q['r'].keys() & q2['r'].keys(): M = q['W'][q['r'][c]].T @ q2['W'][q2['r'][c]]; In[i:j, i2:j2] += M; In[i2:j2, i:j] += M.T; fl('pieces', 2 * (q['r'][c].stop - q['r'][c].start) * M.size)
        B += .25 * Af + .25 * ta * (In - Af); dg = 1 / np.sqrt(np.diag(An) + np.diag(B)); An, B = (An * dg).T * dg, (B * dg).T * dg; An, B = (An + An.T) / 2, (B + B.T) / 2; T.update(ia=ia, na=na, ic=ic, X=X, d=d, nd=nd, g=g, nc=nc, b=b)
        p = KKT(Rf, G[:, F], 'tile'); s.bad(p, 'tile')
        def raw(y, least=True):
            """the same energies of face values y read from fields: least tile energy over corners and flows, and the energy of the pieces, as Gram matrices of fields; no difference of large numbers but in the strips' excess"""
            c = -sl.solve_triangular(L, C @ y, lower=True, trans='T') * D[:, None] if fx else np.zeros((0, y.shape[1])); ci, yc = c[:nc], np.zeros((len(ic), y.shape[1])); yc[pick] = c[nc:]
            du = np.vstack([y[j - s.K[k]['nd']:j] for k, (_, j) in zip(fs, ia)] + [np.zeros((0, y.shape[1]))]); W0 = []
            for q, dd in ((X[:, nc:b] @ y + X[:, :nc] @ ci + X[:, b:] @ yc, d[:, :nd] @ du + d[:, nd:] @ yc), (X[:, nc:b] @ y, d[:, :nd] @ du))[:1 if least else 2]: h = p(-(Rf.T @ (Rg @ q)), dd - G[:, g] @ q); W0.append(Rf @ h + Rg @ q)
            if least: fl('check', 4 * Rf.nnz * y.shape[1] + W0[0].shape[0] * y.shape[1]**2); return W0[0].T @ W0[0]
            W0 = W0[::-1]
            Wi = np.zeros_like(W0[0]); at = np.cumsum([0] + [s.off[c_ + 1] - s.off[c_] for c_ in cs]); a_ = {int(c_): i_ for i_, c_ in enumerate(cs)}; O = 0.
            for k, (i, j) in zip(fs, ia):
                Z = s.S[k, k[0] if k[1] == t else k[1]]['W'] @ y[i:j]; O = O + .25 * Z.T @ Z; Z = s.S[k, t]['W'] @ y[i:j]
                for c_, sl_ in s.S[k, t]['r'].items(): Wi[at[a_[c_]]:at[a_[c_] + 1]] += Z[sl_]
            return W0[1].T @ W0[1], O + .25 * W0[0].T @ W0[0] + .25 * ta * (Wi - W0[0]).T @ (Wi - W0[0])      # the strips' field less the least field: its own energy, since the least field is orthogonal to what is left
        s.raw = lambda y, least=True: raw(dg[:, None] * y, least)
        V, i = s.select(t, An, B, old, T, dg); s.sel.append(V); i.update(na=na, rooms=len(set(s.room[cs]))); s.info.append(i)
        # the functions themselves
        cols = np.hstack([X[:, :nc], X[:, b:], X[:, nc:b] @ V]); dd = np.hstack([np.zeros((len(w), nc)), d[:, nd:], d[:, :nd] @ np.vstack([V[j - s.K[k]['nd']:j] for k, (_, j) in zip(fs, ia)] + [np.zeros((0, V.shape[1]))])]); T['H'] = p(-(Rf.T @ (Rg @ cols)), dd - G[:, g] @ cols); p.free(); T['V'] = V; s.T.append(T)
    def carry(s, old, t, T):
        """the last pose's functions by the names of the functions -> face values here (net flows dropped)"""
        m = old.txy.index(s.txy[t]) if s.txy[t] in old.txy else None
        if m is None: return np.zeros((T['na'], 0))
        if not hasattr(old, 'name'): old.name = {(g.kl, tuple(g.Ac.tolist()), tuple(map(tuple, g.own.tolist()))): j for j, g in enumerate(old.dc.sp.g)}
        Vo = old.sel[m]; To = old.T[m]; x = np.zeros((s.nz, Vo.shape[1])); ov = np.zeros((old.nz, Vo.shape[1]))
        for k, (a, b) in zip(To['fs'], To['ia']): ov[old.K[k]['f']] = old.K[k]['Z'] @ Vo[a:b]
        out = np.zeros((T['na'], Vo.shape[1]))
        for k, (a, b) in zip(T['fs'], T['ia']):
            q = s.K[k]
            for j in s.fg[k]:
                g = s.dc.sp.g[j]; i = old.name.get((g.kl, tuple(g.Ac.tolist()), tuple(map(tuple, g.own.tolist()))))
                if i is not None and len(old.gd[i]) == len(s.gd[j]): x[s.gd[j]] = np.linalg.solve(s.Tg[j], old.Tg[i] @ ov[old.gd[i]])
            v = x[q['f']]; nz = len(q['f']) - q['m']; y = q['q'] @ v; out[a:a + nz] = q['Z'][:, :nz].T @ (v - q['C'] @ y); out[a + nz:b] = y[q['di']]
        return out
    def select(s, t, A, B, old, T, dg):
        """face values whose pieces cost over tau: those of the last pose if they pass, else the eigenvectors of B against C = A + B (positive also where a tile feels a function by rounding only), then ONE Cholesky factor says whether any is left"""
        na = len(A); C = A + B; o = dict(rounds=0, tries=0, ok=False); mk = s.keep / (1 + s.keep)
        X = s.carry(old, t, T) / dg[:, None] if old is not None else np.zeros((na, 0)); X = X[:, np.linalg.norm(X, axis=0) > 0]; o['carried'] = X.shape[1]; r = np.random.default_rng(t)
        if o['carried']:                                                         # the last pose's functions, asked first: if the check says yes nothing else is needed
            CX = C @ X; w, Q = np.linalg.eigh(X.T @ CX / np.outer(z := np.sqrt((X * CX).sum(0)), z)); k = w > 1e-8; Q = Q[:, k] / np.sqrt(w[k]) / z[:, None]; X = X @ Q; BX = B @ X; w, Q = np.linalg.eigh(X.T @ BX); k = w > .53; V = X @ Q[:, k]; o['tries'] = 1; o['ok'] = s.sure(A, B, C, V, BX @ Q[:, k], C @ V); fl('choose', 6 * na * na * X.shape[1] + 10 * na * X.shape[1]**2)
            if o['ok']: o['sel'] = V.shape[1]; return dg[:, None] * V, o
        tol = .1; more = 0                                                     # vectors by Lanczos steps; whether they are enough only the check says
        while True:
            try: w, V, k = sparsechol.top(B, C, mk, t, fl, tol=tol, more=more)
            except np.linalg.LinAlgError: raise Refusal('tile %d: energy of its face values not positive to rounding' % t)
            BV, CV = B @ V, C @ V; fl('choose', 4 * na * na * V.shape[1]); o['tries'] += 1; o['ok'] = s.sure(A, B, C, V, BV, CV); o['steps'] = k
            if o['ok'] or o['tries'] > 3 or k >= na: break
            tol /= 10; more += 1
        if PLANT[0] and len(w) and w[-1] > .605: keep = dict(FL); o['plant'] = not s.sure(A, B, C, V[:, :-1], BV[:, :-1], CV[:, :-1]); FL.clear(); FL.update(keep)      # control: the function needed most is left out; the check must say no
        o['rounds'] = o['tries']
        if not o['ok']: s.why.append('tile %d: the check of its number says no' % t)
        o['sel'] = V.shape[1]; return dg[:, None] * V, o
    ETA = 1e-10                                                                  # rounding allowance of the check; it moves the promised least value by under 1e-8 of itself
    def sure(s, A, B, C, V, BV, CV):
        """is tau A - (1 - P)'B(1 - P) >= 0, P the C-orthogonal projection on V? Judged on the part V leaves over, with the tile's energy least over V as well: on V itself the statement is only that an energy is not negative,
        and there its size may lie under rounding. One Cholesky factor; the matrix is lifted on V and lowered by its own rounding (size n u trace), so a yes is a proof for the matrices as stored. The tile's energies of the chosen ones, however small, are read from fields"""
        n, m = V.shape
        if m:
            GC = V.T @ CV; GA = s.raw(V); AV = CV - BV; K = AV - CV @ (GC - V.T @ BV); d = np.diag(GA).copy()      # K: tile energy between V and what is left; zero for exact eigenvectors
            if not (d > 0).all(): return False
            try: LA = np.linalg.cholesky((GA / np.sqrt(d)).T / np.sqrt(d))
            except np.linalg.LinAlgError: return False
            Y = sl.solve_triangular(LA, (K / np.sqrt(d)).T, lower=True).T; D = s.tau * AV - BV; Z = D - .5 * CV @ (V.T @ D); H = Z @ CV.T; M = s.tau * A - B - H - H.T + CV @ CV.T - 2 * s.tau * Y @ Y.T; fl('check', 2 * n * n * m + 2 * n * n * m + 6 * n * m * m)      # twice the term, for the rounding of small energies
        else: M = s.tau * A - B
        fl('check', n**3 / 3); M = (M + M.T) / 2; e = n * np.finfo(float).eps * np.trace(C); M[np.diag_indices(n)] -= e
        try: L = np.linalg.cholesky(M); s.low = getattr(s, 'low', []) + [float(np.diag(L).min()**2 / e)]; return True
        except np.linalg.LinAlgError: return False
    # ---- coarse part and patches ----
    def coarse(s):
        I, J, V = [], [], []
        def put(u, v, j):
            m = len(j)
            if m and len(u): I.append(np.repeat(u, m)); J.append(np.tile(j, len(u))); V.append(v.ravel())
        cn = np.full(s.nz, -1); al = np.unique(np.concatenate(s.co)) if s.nt else []; cn[al] = np.arange(len(al)); nc = len(al); put(al, np.eye(nc), np.arange(nc)); m = nc + len(s.cyc)
        for k, q in s.K.items():
            X = s.F[q['ps']][:, al].tocsc(); j = np.flatnonzero(np.diff(X.indptr)) if q['m'] else np.zeros(0, int)
            if len(j): put(q['f'], -q['C'] @ (X[:, j].toarray() / q['nq'][:, None]), j)
        xc = {}
        for c, cy in enumerate(s.cyc):
            for f, v in cy: k, _, x = s.phi[f]; put(s.K[k]['f'], (v * s.ccap[c] * x)[:, None], np.array([nc + c]))
        s.nfix = m; s.no = []; kinds = {}; lab = np.zeros(nc, int)
        for j, t in enumerate(s.gt):
            if len(t) > 2: lab[cn[s.gd[j]]] = kinds.setdefault(t, len(kinds))
        lab = lab.tolist() + [kinds.setdefault(tuple(sorted({u for f, _ in cy for u in s.phi[f][0]})), len(kinds)) for cy in s.cyc]
        for t, T in enumerate(s.T):
            jf = np.r_[cn[T['co']], nc + np.array(T['ic'], int)]; H = T['H']; a = len(jf); put(T['F'], H[:, :a], jf); v = T['V']; j = np.arange(m, m + v.shape[1]); m += v.shape[1]; s.no.append(j); lab += [kinds.setdefault((t,), len(kinds))] * len(j); lo = np.full(s.nz, -1); lo[T['F']] = np.arange(len(T['F'])); z = H[:, a:].copy()
            for k, (p, q) in zip(T['fs'], T['ia']): e = s.S[k, t]; z[lo[e['F']]] -= .5 * e['E'] @ v[p:q]; o = s.S[k, k[0] if k[1] == t else k[1]]; put(o['F'], .5 * o['E'] @ v[p:q], j); put(s.K[k]['f'], .5 * s.K[k]['Z'] @ v[p:q], j); fl('functions', 4 * (e['E'].size + o['E'].size) * v.shape[1] / max(v.shape[0], 1) * (q - p) / max(q - p, 1))
            put(T['F'], z, j); del T['H']
        V = np.concatenate(V); s.C = sp.csr_matrix((V, (np.concatenate(I), np.concatenate(J))), (s.nz, m)); s.C.eliminate_zeros(); s.CT = s.C.T.tocsr(); s.m = m; s.lab = np.array(lab, int); E = np.zeros((m, m))
        for i in range(s.nl):
            M = (s.R[s.off[i]:s.off[i + 1]] @ s.C).tocsc(); j = np.flatnonzero(np.diff(M.indptr)); M = M[:, j].toarray(); E[np.ix_(j, j)] += M.T @ M; fl('coarse matrix', s.off[i + 1] - s.off[i] and (s.off[i + 1] - s.off[i])**2 * len(j) + (s.off[i + 1] - s.off[i]) * len(j)**2)
        s.dg = 1 / np.sqrt(np.diag(E)); E = (E * s.dg).T * s.dg; s.Ec = E
        
        try: s.Lc = sparsechol.Blocks(E, s.lab)
        except np.linalg.LinAlgError: raise Refusal('coarse matrix not positive to rounding')
        s.cpiv = s.Lc.piv; fl('coarse factor', s.Lc.ops)
        if s.cpiv < s.ETA: s.why.append('coarse matrix: a pivot of %.0e, under the allowance of the check' % s.cpiv)
    def Q(s, r):
        y = s.dg[:, None] * (s.CT @ r); y = s.Lc(y); return s.C @ (s.dg[:, None] * y)
    def patches(s):
        s.P = []; s.onleaf = np.zeros(s.nl, int)
        for t, T in enumerate(s.T):
            cs = np.unique(np.concatenate([T['cs']] + [s.S[k, k[0] if k[1] == t else k[1]]['lv'] for k in T['fs']])); s.onleaf[cs] += 1; F = s.inside(cs); _, _, w, G = s.rows(cs, F); p = KKT(s.R[s.rr(cs)][:, F].tocsr(), G[:, F], 'patch'); s.bad(p, 'patch'); s.P.append((F, p))
        for q in s.S.values(): q.pop('W', None); q.pop('S', None)
    def E(s, r):
        x = np.zeros_like(r)
        for F, p in s.P: x[F] += p(r[F], count=False)
        return x
    # ---- vectors in the new functions; u = T0 z in the leaf system's own ----
    def Kz(s, x): return s.RT @ (s.R @ x)
    def rest(s, f):
        """the forces of the rows taken off: they do no work, but their size would leak rounding"""
        for _ in range(2): f = f - s.FzT @ (s.CzT @ f)
        return f
    def back(s, x):
        for _ in range(2): x = x - s.Cz @ (s.Fz @ x)
        return x
    def M(s, r): z = s.Q(r); y = s.E(r - s.Kz(z)); return s.back(z + y - s.Q(s.Kz(y)))
    def en(s, x): return np.linalg.norm(s.R @ x, axis=0)
    def short(s):
        c = {}
        for w in s.why: k = w.split(':')[0].rstrip('0123456789 '); c.setdefault(k, []).append(w)
        return [v[0] + (' (and %d like it)' % (len(v) - 1) if len(v) > 1 else '') for v in c.values()]
    def guard(s):
        """does the form's space hold every function of the assembled system that meets the moments, and do the tiles cover it? whole numbers, compared with the assembled system only"""
        dc = s.dc; Bm, F = dc.Bm, dc.F; q = dc.Q; one = float(abs(Bm @ q - sp.identity(Bm.shape[0])).max()); need = Bm.shape[1] - Bm.shape[0]; cov = np.zeros(s.nz, int)     # Bm Q = 1: the moment rows are independent, so what meets them has dimension need
        for T in s.T: cov[T['F']] += 1
        for f in s.fc.values(): cov[f] += 1
        cov[np.unique(np.concatenate(s.co))] += 1; _, ns = comps(dc.nl, dc.pi); s.spare = dict(need=need, have=s.nz, rows=F.shape[0], cuts=s.Fz.shape[0], cuts_need=dc.nl - ns, once=bool((cov == 1).all()), rank=s.rank, own=one, moment=s.moment); s.gw = []
        if s.nz != need: s.gw.append('functions: %d needed, %d kept' % (need, s.nz))
        if not s.rank or np.diff(s.T0.tocsc().indptr).min() == 0: s.gw.append('kept functions: not independent')
        if not (cov == 1).all(): s.gw.append('cover: %d functions not in exactly one piece' % (cov != 1).sum())
        if s.Fz.shape[0] != dc.nl - ns: s.gw.append('cuts: %d needed, %d kept' % (dc.nl - ns, s.Fz.shape[0]))
        if not max(one, s.moment) < 1e-8: s.gw.append('moments: kept functions off by %.0e' % max(one, s.moment))
        # one block a group of the assembled system's own functions, for the witness
        I, J, V = [], [], []
        for g, d in zip(s.gs, s.gu):
            P = [dc.D[c][:, [s.pos[c][x] for x in d.tolist()]] for c in g]; A = np.concatenate(P); w = np.linalg.norm(A, axis=0); _, e, Vt = np.linalg.svd(np.linalg.qr(A / w, mode='r')); X = (Vt.T / e) / w[:, None]; X = X @ X.T; I.append(np.repeat(d, len(d))); J.append(np.tile(d, len(d))); V.append(X.ravel())
        s.Wb = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (s.n, s.n)); s.DuT = s.Du.T.tocsr()
    def witness(s, r):
        """r: what is left of the forces on the assembled system. A field of that system that meets all rows, made without the form's functions; the work of r on it over its size is never more than the true error"""
        v = s.fm.back(s.Wb @ s.fm.rest(r)); return np.abs((r * v).sum(0)) / np.maximum(np.linalg.norm(s.Du @ v, axis=0), 1e-300)
    def solve(s, b, N=None, tol=1e-8):
        """the promised number of steps from zero; b: forces on the leaf system's functions. -> answer there, bound of its error in the energy, size of the worst row, refusals"""
        a, h = s.lo, s.k0; N = N or s.N; b0 = b; b = s.rest(s.T0T @ b); t = (h + a) / 2; de = (h - a) / 2; s1 = t / de; rho = 1 / s1; x = np.zeros_like(b); r = b.copy(); d = s.M(r) / t
        for _ in range(N): x = x + d; r = s.rest(b - s.Kz(x)); rn = 1 / (2 * s1 - rho); z = s.M(r); d = rn * rho * d + 2 * rn / de * z; rho = rn
        u = s.T0 @ x; Eu = s.Du @ u; e0 = np.maximum(np.linalg.norm(Eu, axis=0), 1e-300); s.inner = np.sqrt(np.abs((r * z).sum(0)) / a) / np.maximum(s.en(x), 1e-300)      # inner: the bound as it was, inside the form's own functions
        rf = b0 - s.DuT @ Eu; r = s.rest(s.T0T @ rf); z = s.M(r); e = np.sqrt(np.abs((r * z).sum(0)) / a) / e0; rw = np.maximum(np.linalg.norm(s.Fz @ x, axis=0), s.fm.rows(s.fm.res((np.zeros((s.dc.F.shape[0], u.shape[1])), np.zeros((s.dc.Bm.shape[0], u.shape[1]))), u))) / e0; s.wit = s.witness(rf) / e0; why = s.short() + s.gw
        if not (s.wit <= e).all(): why.append('an error of at least %.1e is seen on the full system, over the bound' % s.wit.max())
        if not (e < 3 * tol).all(): why.append('bound of the error %.1e after %d steps' % (e.max(), N))
        if not (rw < tol).all(): why.append('a row off by %.1e of its own size' % rw.max())
        print('PROMISE %d steps, error under %.1e' % (N, e.max()) if not why else 'REFUSED: ' + '; '.join(why), flush=True); return s.T0 @ x, e, rw, why
    def step_work(s):
        """numbers touched by one step: patches, coarse part twice, energy three times, map"""
        return dict(patches=4 * sum(p.nnz for _, p in s.P), coarse=2 * (4 * s.C.nnz + 4 * s.Lc.nnz), energy=3 * 4 * s.R.nnz, map=16 * (s.Fz.nnz + s.Cz.nnz))
    def memory(s):
        """numbers kept through the steps, in vectors of the leaf system's unknowns; an index counts a half"""
        n = s.n; cs = lambda M: 1.5 * M.nnz; o = dict(patches=1.05 * sum(p.nnz for _, p in s.P) / n, coarse_functions=cs(s.C) / n, coarse_factor=s.Lc.nnz / n, roots=1.05 * s.R.nnz / n, map=(cs(s.Fz) + cs(s.Cz)) / n, basis=cs(s.T0) / n); o['all'] = sum(o.values()); return o
def _sgn(s, p, q, k): return 1. if (s.tl[s.pa[p]] == k[0]) == (s.tl[s.pa[q]] == k[0]) else -1.
