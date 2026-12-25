"""cnt.py out.jsonl case.. [key=val ..]: tiles of leaves with a local coarse part in the volume rows, 3-D; local solves exact or by cycles.
keys: H (4 or 5), tau, dep (1, 2), lam (0: off; slow vectors of a tile's cycle under lam made coarse), arms (letters, see ARMS), kmax"""
import sys, json, time, itertools, numpy as np, scipy.linalg as sl, scipy.sparse as sp
import geom, disc, boxrig, levels, graph
CUT = RCUT = 1e-10
def steps(lo, hi, tol=1e-8):
    c = hi / lo; return int(np.ceil(np.arccosh(1 / tol) / np.arccosh((c + 1) / (c - 1)))) if c > 1 + 1e-12 else 1

def case(cid, H):
    k, *z = cid.split(':'); z = [float(v) for v in z]
    if H == 2: lo, hi, pl = np.array([-3.6, -3.4, -3.7]), np.array([3.7, 3.6, 3.3]), (-2, 0, 2)
    elif H in (3, 4): lo, hi, pl = np.array([-5.6, -5.4, -5.7]), np.array([5.7, 5.6, 5.3]), (-2, 2) if H == 4 else (-3, 0, 3)
    else: lo, hi, pl = np.array([-7.6, -7.4, -7.7]), np.array([7.7, 7.6, 7.3]), (-3, 3)
    p = pl[-1]; F = 99.
    if k == 'plain': B = []
    elif k == 'body': B = [((-2.63, -1.37, -1.21), (1.41, 2.58, 1.33))]
    elif k == 'cube': B = [((-1.37, -1.21, -1.33), (1.41, 1.28, 1 - z[0] if z else 1.17))]
    elif k == 'sheet': B = [((-3.4, -3.3, -1.45), (3.37, 3.45, 1 - z[0]))]
    elif k == 'sheett': B = [((-3.4, -3.3, -1.45), (3.37, 3.45, p - z[0]))]
    elif k == 'film': B = [((-2.63, -2.37, lo[2] + z[0]), (2.41, 2.58, -0.4))]
    elif k == 'film2': B = [((-2.63, -2.37, -1.9), (2.41, 2.58, .37)), ((-2.33, -2.67, .37 + z[0]), (2.61, 2.28, 2.45))]
    elif k in ('throat', 'throatt'):
        x = 0. if k == 'throat' else float(p); y, l = .1, z[0]; a, b = x - .7, x + .7
        B = [((a, -F, -F), (b, y, F)), ((a, y + l, -F), (b, F, F)), ((a, y, -F), (b, y + l, y)), ((a, y, y + l), (b, y + l, F))]
    elif k == 'ball':
        r = np.random.default_rng(int(z[1])); d = r.standard_normal(3); d /= np.linalg.norm(d); return geom.Rig(r.uniform(-.5, .5, 3), d, 4 - z[0], h=1.0, L=0), (-3, 3)
    return boxrig.BoxRig(B, 0, None, 1.0, lo, hi), pl

def local(A, G, t, dirs=1e-11):
    """roots A (rows x n), rows G (rows x n), t closing rows: Y (energy-orthonormal, in the rows), T (least-energy restoring), record"""
    n = A.shape[1]; rec = dict(n=n, cut=0, short=0, smin=1., sv=1.)
    if n == 0: return np.zeros((0, 0)), np.zeros((0, G.shape[0])), rec
    if len(A) < n: A = np.vstack([A, np.zeros((n - len(A), n))])
    c = np.linalg.norm(A, axis=0); c = 1 / np.where(c > 0, c, 1); R = np.linalg.qr(A * c, mode='r'); rc = sl.lapack.dtrcon(R)[0]
    if rc > dirs: F = c[:, None] * sl.solve_triangular(R, np.eye(n)); rec['smin'] = float(rc)
    else: _, s, Vt = np.linalg.svd(R); k = s > CUT * s[0]; F = c[:, None] * (Vt[k].T / s[k]); rec.update(cut=int((~k).sum()), smin=float(s[k][-1] / s[0]))
    Q = levels.complement(t) if len(t) else np.eye(G.shape[0])
    if len(Q) == 0: return F, np.zeros((n, G.shape[0])), rec
    J = (Q @ G) @ F; q, r, piv = sl.qr(J.T, pivoting=True); d = abs(np.diag(r)); rk = int((d > RCUT * d[0]).sum()) if len(d) and d[0] > 0 else 0
    rec.update(short=len(Q) - rk, sv=float(d[rk - 1] / d[0]) if rk else 0., drop=float(d[rk] / d[0]) if rk < len(d) else 0.)
    Qp = Q[piv]; T = F @ (q[:, :rk] @ sl.solve_triangular(r[:rk, :rk], Qp[:rk], trans='T')) if rk else np.zeros((n, G.shape[0]))
    return F @ q[:, rk:], T, rec

class Tiles:
    def __init__(s, cid, H=4, tau=2., dep=1):
        s.H, s.tau, s.dep = H, tau, dep; rig, pl = case(cid, H); dc = s.dc = disc.Disc(rig); dc.assemble(); s.sv = levels.Solver(dc, log=lambda *a: None); l = s.l = s.sv.lv[0]; n = s.n = dc.n; nl = s.nl = len(dc.leaves)
        s.sc = 1 / np.sqrt(dc.diag); s.R = sp.csr_matrix((np.concatenate([(D * s.sc[c]).ravel() for D, c in zip(l.D, l.cols)]), (np.concatenate([np.repeat(np.arange(l.off[i], l.off[i + 1]), len(c)) for i, c in enumerate(l.cols)]), np.concatenate([np.tile(c, len(D)) for D, c in zip(l.D, l.cols)]))), (l.off[-1], n)); s.RT = s.R.T.tocsr()
        s.G = (l.G @ sp.diags(s.sc)).tocsr(); nr = np.sqrt(np.asarray(s.G.multiply(s.G).sum(1)).ravel()); s.Gn = (sp.diags(1 / np.where(nr > 0, nr, 1)) @ s.G).tocsr()
        cen = np.array([lf.x0 + .5 for lf in dc.leaves]); ti = np.stack([np.searchsorted(pl, cen[:, d]) for d in range(3)], 1); s.txy = sorted(set(map(tuple, ti.tolist()))); tid = {t: k for k, t in enumerate(s.txy)}; s.tl = np.array([tid[tuple(t)] for t in ti.tolist()]); s.nt = len(s.txy); s.mid = tid.get((1, 1, 1))
        Sc = l.S.tocsc(); Sc.sort_indices(); s.lof = [Sc.indices[Sc.indptr[u]:Sc.indptr[u + 1]] for u in range(n)]; ts = [tuple(sorted(set(s.tl[a].tolist()))) for a in s.lof]; s.ts = ts; s.ntu = np.array([len(t) for t in ts])
        s.corner = np.flatnonzero(s.ntu >= 3); fc = {}
        for u in np.flatnonzero(s.ntu == 2): fc.setdefault(ts[u], []).append(u)
        s.fc = {k: np.array(v) for k, v in sorted(fc.items())}; s.info = []; s.graph_fail = None
        try: s.gr = graph.Graph(dc, l.G)
        except graph.Failed as x: s.gr = None; s.graph_fail = str(x)       # the by-cell map has no factor at a nearly closed channel: go on without reading the multiplier
        s.strips(); s.tiles()
    def rr(s, cs): o = s.l.off; return np.concatenate([np.arange(o[c], o[c + 1]) for c in cs])
    def rw(s, cs): return np.concatenate([np.asarray(s.l.crow[c]) for c in cs])
    def loc(s, cs):
        cs = [int(c) for c in cs]; F = s.l.inside(cs); r, w = s.rr(cs), s.rw(cs); t, _ = s.l.closing(w); Rr, Gr = s.R[r], s.G[w]; Y, T, rec = local(Rr[:, F].toarray(), Gr[:, F].toarray(), t); return F, Y, T, rec, t, Rr, Gr
    def ext(s, F, Y, T, Rr, Gr, g):
        """least-energy extension of the values on g into F, in the rows"""
        if len(F) == 0: return np.zeros((0, len(g)))
        RG = Rr[:, g].toarray(); X = -T @ Gr[:, g].toarray(); RF = Rr[:, F]; return X - Y @ (Y.T @ (RF.T @ (RG + RF @ X)))
    def strips(s):
        s.S = {}; s.Z = {}; s.Qb = {}; s.flux = {}; bad = 0; svs = []
        for k, g in s.fc.items():
            ph = []
            for t in k:
                lv = {int(c) for u in g for c in s.lof[u] if s.tl[c] == t}
                for _ in range(s.dep - 1): lv |= {int(c) for c0 in lv for u in s.l.cols[c0] for c in s.lof[u] if s.tl[c] == t}
                lv = sorted(lv); F, Y, T, rec, tc, Rr, Gr = s.loc(lv); bad += rec['short']; f = tc @ Gr[:, g].toarray() if len(tc) else np.zeros((0, len(g))); ph.append(f)
                s.S[k, t] = dict(lv=lv, F=F, Y=Y, T=T, Rr=Rr, Gr=Gr)
            f = np.vstack(ph); nf = np.linalg.norm(f, axis=1); f = f[nf > 1e-13]; f = f / np.linalg.norm(f, axis=1)[:, None]
            if len(f): _, sv, Vt = np.linalg.svd(f); r = int((sv > 1e-8 * sv[0]).sum()); svs.append((float(sv[r - 1] / sv[0]), float(sv[r] / sv[0]) if r < len(sv) else 0.))
            else: Vt = np.eye(len(g)); r = 0
            s.Qb[k] = Vt[:r].T; s.Z[k] = Vt[r:].T
            for t in k:
                q = s.S[k, t]; q['E'] = s.ext(q['F'], q['Y'], q['T'], q['Rr'], q['Gr'], g) @ s.Z[k]; W = q['Rr'][:, q['F']] @ q['E'] + q['Rr'][:, g] @ s.Z[k]; q['W'] = W; del q['T'], q['Rr'], q['Gr']
        s.strip_short = bad; s.flux_gap = [min((a for a, _ in svs), default=None), max((b for _, b in svs), default=None)]
        # numbers of the fixed coarse unknowns: corners, then fluxes
        s.nf = len(s.corner); s.cn = np.full(s.n, -1); s.cn[s.corner] = np.arange(s.nf); s.fn = {}
        for k in s.fc: m = s.Qb[k].shape[1]; s.fn[k] = np.arange(s.nf, s.nf + m); s.nf += m
    def tiles(s):
        s.T = []; Cons = []; s.sel = []; tau = s.tau
        for t in range(s.nt):
            cs = np.flatnonzero(s.tl == t); F, Y, T, rec, tc, Rr, Gr = s.loc(cs); allu = np.unique(np.concatenate([s.l.cols[c] for c in cs])); co = allu[s.ntu[allu] >= 3]; fs = [k for k in s.fc if t in k]; G = np.concatenate([co] + [s.fc[k] for k in fs]).astype(int)
            X = s.ext(F, Y, T, Rr, Gr, G); W = Rr[:, F] @ X + Rr[:, G].toarray(); nc = len(co); p = nc; Ha, Wa, z, ia = [], [], [], []; loF = np.full(s.n, -1); loF[F] = np.arange(len(F)); Hb, Wb, ib = [X[:, :nc]], [W[:, :nc]], [s.cn[co]]; a0 = 0; gb = [np.zeros((0, 0))]
            cr = [(tc @ Gr[:, co].toarray())] if len(tc) else [np.zeros((0, nc))]
            for k in fs:
                g = s.fc[k]; m = len(g); Zk, Qk = s.Z[k], s.Qb[k]; Ha.append(X[:, p:p + m] @ Zk); Wa.append(W[:, p:p + m] @ Zk); zz = Ha[-1].copy(); q = s.S[k, t]; zz[loF[q['F']]] -= q['E']; z.append(.5 * zz); ia.append((a0, a0 + Zk.shape[1])); a0 += Zk.shape[1]
                Hb.append(X[:, p:p + m] @ Qk); Wb.append(W[:, p:p + m] @ Qk); ib.append(s.fn[k]); cr.append((tc @ Gr[:, g].toarray()) @ Qk if len(tc) else np.zeros((0, Qk.shape[1]))); p += m
            Ha, Wa, z, Hb, Wb, ib, cr = np.hstack(Ha + [np.zeros((len(F), 0))]), np.hstack(Wa + [np.zeros((len(W), 0))]), np.hstack(z + [np.zeros((len(F), 0))]), np.hstack(Hb), np.hstack(Wb), np.concatenate(ib).astype(int), np.hstack(cr)
            for r in cr:
                if np.linalg.norm(r) > 1e-13: x = np.zeros(s.nf); x[ib] = r / np.linalg.norm(r); Cons.append(x)
            # eigenproblem on the face values; the tile energy minimised over corners and fluxes that the tile's rows allow
            if len(cr) and np.linalg.norm(cr) > 1e-13: _, sv, Vt = np.linalg.svd(cr); r = int((sv > 1e-10 * sv[0]).sum()); Nt = Vt[r:].T
            else: Nt = np.eye(len(ib))
            Wn = Wb @ Nt; nrm = np.linalg.norm(Wn, axis=0); q_, r_, _ = sl.qr(Wn / np.where(nrm > 0, nrm, 1), mode='economic', pivoting=True) if Wn.shape[1] else (np.zeros((len(W), 0)), np.zeros((0, 0)), 0); d = abs(np.diag(r_)); q_ = q_[:, :int((d > 1e-12 * d[0]).sum())] if len(d) else q_
            A1 = Wa - q_ @ (q_.T @ Wa); A1 -= q_ @ (q_.T @ A1); Rz = Rr[:, F] @ z
            So = [Wa] + [np.zeros((s.S[k, o]['W'].shape[0], a0)) for k in fs for o in k if o != t]; i = 0
            for (a, b), k in zip(ia, fs):
                o = k[0] if k[1] == t else k[1]; i += 1; So[i][:, a:b] = s.S[k, o]['W']
            qr = lambda M: np.linalg.qr(M, mode='r') if len(M) > M.shape[1] else M
            So = qr(np.vstack(So)); A2 = np.vstack([.5 * So, np.sqrt(tau / (tau - 1)) * qr(Rz)]); A1 = qr(A1); U, sg, Vt = np.linalg.svd(np.vstack([A1, A2]), full_matrices=False); keep = sg > 1e-13 * sg[0] if len(sg) else sg > 0
            _, t2, Zt = np.linalg.svd(U[len(A1):, keep], full_matrices=False); th = np.minimum(t2 ** 2, 1.); lamb = th / np.maximum(1 - th, 1e-300); kp = lamb > tau
            Sv = np.hstack([(Vt[keep].T / sg[keep]) @ Zt.T[:, kp], Vt[~keep].T]) if a0 else np.zeros((0, 0)); Sv = Sv / np.maximum(np.linalg.norm(Sv, axis=0), 1e-300)
            s.sel.append(Sv); cond = 1.
            try: Li = sl.solve_triangular(So, np.eye(a0)) if len(So) == a0 else None
            except Exception: Li = None
            if Li is None or not np.isfinite(Li).all(): U, sg, Vt = np.linalg.svd(So, full_matrices=False); k_ = sg > 1e-13 * sg[0]; Li = Vt[k_].T / sg[k_]
            cells = sorted(cs.tolist() + [c for k in fs for c in s.S[k, k[0] if k[1] == t else k[1]]['lv']])
            s.T.append(dict(F=F, Y=Y, fs=fs, ia=ia, Ha=Ha, z=z, Hb=Hb, ib=ib, Li=Li, cells=cells, co=co, na=a0, nu=len(F) + sum(len(s.fc[k]) for k in fs) / 2 + len(co) / 4, cs=cs))
            s.info.append(dict(rec, leaves=len(cs), nk=Y.shape[1], na=a0, sel=int(kp.sum()), small=int((~keep).sum()), lam=float(lamb.max()) if len(lamb) else 0., nxt=float(lamb[~kp].max()) if (~kp).any() else 0., sets=len(tc), corner=len(co)))
        s.Cons = np.array(Cons).reshape(-1, s.nf); s.onleaf = np.zeros(s.nl, int)
        for T in s.T: s.onleaf[np.array(T['cells'])] += 1
    # ---- vectors on patches (unit-scaled unknowns) ----
    def lift(s, t, V, half=False):
        """columns V of face values (flux-free coordinates) -> list of (unknowns, values): energy-harmonic on the patch, or the piece of the splitting"""
        T = s.T[t]; o = [(T['F'], .5 * T['Ha'] @ V + T['z'] @ V if half else T['Ha'] @ V)]; f = .5 if half else 1.
        for k, (a, b) in zip(T['fs'], T['ia']): q = s.S[k, k[0] if k[1] == t else k[1]]; o += [(s.fc[k], f * s.Z[k] @ V[a:b]), (q['F'], f * q['E'] @ V[a:b])]
        return o
    def exact(s, r):
        x = np.zeros_like(r)
        for t, T in enumerate(s.T):
            F, Y = T['F'], T['Y']; x[F] += Y @ (Y.T @ r[F]); ra = T['Ha'].T @ r[F]
            for k, (a, b) in zip(T['fs'], T['ia']): q = s.S[k, k[0] if k[1] == t else k[1]]; f = q['F']; x[f] += q['Y'] @ (q['Y'].T @ r[f]); ra[a:b] += s.Z[k].T @ r[s.fc[k]] + q['E'].T @ r[f]
            for u, v in s.lift(t, T['Li'] @ (T['Li'].T @ ra)): x[u] += v
        return x
    # ---- coarse part ----
    def coarse(s, sel=True, extra=None):
        """columns: fixed (corners, fluxes) then pieces of the selected vectors, then extra vectors; dense factor of the coarse energy on the solvable ones"""
        I, J, V = [], [], []
        def put(u, v, j): m = len(j); I.append(np.repeat(u, m)); J.append(np.tile(j, len(u))); V.append(v.ravel())
        put(s.corner, np.eye(len(s.corner)), np.arange(len(s.corner))) if len(s.corner) else None
        for k in s.fc: put(s.fc[k], s.Qb[k], s.fn[k])
        for T in s.T: put(T['F'], T['Hb'], T['ib'])
        m = s.nf; own = []
        for t, Sv in enumerate(s.sel):
            if sel and Sv.shape[1]:
                j = np.arange(m, m + Sv.shape[1]); m += Sv.shape[1]
                for u, v in s.lift(t, Sv, True): put(u, v, j)
            if extra is not None and extra[t].shape[1]: j = np.arange(m, m + extra[t].shape[1]); m += extra[t].shape[1]; nz = np.flatnonzero(abs(extra[t]).max(1) > 0); put(nz, extra[t][nz], j)
        V = np.concatenate(V); ok = V != 0; C = sp.csr_matrix((V[ok], (np.concatenate(I)[ok], np.concatenate(J)[ok])), (s.n, m))
        if len(s.Cons): _, sv, Vt = np.linalg.svd(s.Cons); r = int((sv > 1e-10 * sv[0]).sum()); N0 = Vt[r:].T; s.cgap = (float(sv[r - 1] / sv[0]), float(sv[r] / sv[0]) if r < len(sv) else 0., r)
        else: N0 = np.eye(s.nf); s.cgap = None
        Nz = sp.block_diag([sp.csr_matrix(N0), sp.identity(m - s.nf)]).tocsr() if m > s.nf else sp.csr_matrix(N0)
        E = []                                                    # the coarse energy by its root: a triangle a tile, stacked, never the product
        for t in range(s.nt):
            M = (s.R[s.rr(np.flatnonzero(s.tl == t))] @ C).tocsc(); j = np.flatnonzero(np.diff(M.indptr)); M = M[:, j].toarray(); M = np.linalg.qr(M, mode='r') if len(M) > len(j) else M; E.append(M @ Nz[j].toarray())
        d = np.sqrt(sum((M ** 2).sum(0) for M in E)); d = 1 / np.where(d > 0, d, 1); L_ = np.zeros((0, len(d)))
        for a in range(0, len(E), 6): L_ = np.linalg.qr(np.vstack([L_] + [M * d for M in E[a:a + 6]]), mode='r')
        _, w, U = np.linalg.svd(L_); U = U.T; k = w > 1e-10 * w[0]; w = w ** 2; Fc = Nz @ (d[:, None] * U[:, k] / np.sqrt(w[k])); CT = C.T.tocsr()
        o = dict(dim=int(k.sum()), cols=int(m), solv=int(m - s.nf + N0.shape[1]), cut=int((~k).sum()), wmin=float(w[k][0]), rows=float(abs(s.Gn @ (C @ (Nz @ np.random.default_rng(3).standard_normal((Nz.shape[1], 2))))).max()), nnz=int(C.nnz))
        return (lambda r: C @ (Fc @ (Fc.T @ (CT @ r)))), o
    def K(s, x):
        """energy times x, less the rows' multiplier read by the graph map (it changes nothing in the rows, but its size would leak rounding)"""
        one = x.ndim == 1; r = s.RT @ (s.R @ (x[:, None] if one else x)); w = (r.T / s.sc).T; r = r - s.G.T @ s.dc.pj(s.gr.read(w)) if s.gr else r; return r[:, 0] if one else r
    def back(s, x):
        """a correction put back in the rows by the graph map"""
        return x - (s.gr.T(s.G @ x).T / s.sc).T if s.gr else x

class Cyc:
    """the stored cycle's stars and transfers that lie wholly in a set of leaves"""
    def __init__(c, s, cells, rim=1):
        c.s = s; sv = s.sv; c.lv = []; m = np.zeros(sv.lv[0].n, bool); m[sv.lv[0].inside(list(cells))] = True; c.star = 0; c.rim = 0; c.rimnum = 0
        for i, l in enumerate(sv.lv):
            if not m.any(): break
            st, cut = [], []
            for q in sv.patch[i]:
                a = m[q[0]]
                if a.all(): st.append((q[0], q))
                elif rim and a.any() and i < len(sv.P): cut.append(q[0][a])
            has = {}                                                      # stars cut by the rim: what of them lies in the set gets its own exact solve
            for C, _ in st: f = frozenset(C.tolist()); [has.setdefault(u, []).append(f) for u in f]
            for C in sorted(cut, key=lambda C: -len(C)):
                f = frozenset(C.tolist())
                if any(f <= g for g in has.get(int(C[0]), ())): continue
                [has.setdefault(u, []).append(f) for u in f]; cs = np.flatnonzero(np.asarray(l.S[:, C].sum(1)).ravel()).tolist(); rows = [r for a in cs for r in l.crow[a]]; t, _ = l.closing(rows); Y, _, parts, _ = l.local(C, cs, rows, levels.complement(t))
                if Y.shape[1]: st.append((C, (C, Y, parts))); c.rim += 1; c.rimnum += Y.size
            st = [q for _, q in st]
            if not st: break
            cl = sorted({int(a) for q in st for a, _, _ in q[2]}); c.star += len(st); P = None
            if i < len(sv.P):
                Pi = sv.P[i].tocsc(); out = np.asarray((abs(Pi).T @ (~m).astype(float))).ravel() if Pi.nnz else np.zeros(Pi.shape[1]); m2 = (out == 0) & (np.diff(Pi.indptr) > 0); P = (Pi @ sp.diags(m2.astype(float))).tocsr(); P.eliminate_zeros()
                cp = np.flatnonzero(np.asarray(l.S @ m.astype(float)).ravel() > 0); cl = sorted(set(cl) | set(cp.tolist()))
            rows = sum(l.D[a].shape[0] for a in cl); off = {}; p = 0
            for a in cl: off[a] = slice(p, p + l.D[a].shape[0]); p += l.D[a].shape[0]
            us = np.unique(np.concatenate([l.cols[a] for a in cl])); pos = np.full(l.n, -1); pos[us] = np.arange(len(us)); c.lv.append(dict(l=l, n=len(us), us=us, D=[(l.D[a], pos[l.cols[a]], off[a]) for a in cl], rows=p, P=P, m=m, st=[(pos[C], Y, [(l.D[a][:, lc], off[a], pc) for a, lc, pc in parts]) for C, Y, parts in st]))
            if P is None: break
            m = m2
        for i in range(len(c.lv) - 1): a, b = c.lv[i], c.lv[i + 1]; a['Pl'] = a['P'][a['us']][:, b['us']]; a['PlT'] = a['Pl'].T.tocsr()
        c.us = c.lv[0]['us']; c.m = np.zeros(sv.lv[0].n, bool)
        c.work = sum(sum(Y.size * 4 + 4 * sum(A.size for A, _, _ in p) for _, Y, p in L['st']) for L in c.lv)
    def __call__(c, b, i=0):
        L = c.lv[i]; x = np.zeros_like(b); y = np.zeros((L['rows'], b.shape[1]))
        def sweep(st):
            for C, Y, parts in st:
                r = b[C]
                for A, o, pc in parts: r[pc] -= A.T @ y[o]
                dx = Y @ (Y.T @ r); x[C] += dx
                for A, o, pc in parts: y[o] += A @ dx[pc]
        sweep(L['st'])
        if i + 1 < len(c.lv):
            r = b.copy()
            for D, q, o in L['D']: np.subtract.at(r, q, D.T @ y[o])
            x += L['Pl'] @ c(L['PlT'] @ r, i + 1)
            for D, q, o in L['D']: y[o] = D @ x[q]
        sweep(L['st'][::-1]); return x
    def rand(c, rng, k):
        """random fields in the rows: equal energy on every star of every level"""
        x = np.zeros((c.lv[-1]['n'], k))
        for i in range(len(c.lv) - 1, -1, -1):
            for C, Y, _ in c.lv[i]['st']: x[C] += Y @ rng.standard_normal((Y.shape[1], k))
            if i: x = c.lv[i - 1]['Pl'] @ x
        return c.us, (x.T / c.s.sc[c.us]).T
    def solve(c, r, m):
        """m cycles on the unit-scaled residual r (whole length) -> (unknowns, values)"""
        u, sc = c.us, c.s.sc[c.us]; b = (r[u].T / sc).T; ms = c.lv[0]['m'][u]; b = np.where(ms[:, None], b, 0); x = c(b)
        for _ in range(m - 1):
            q = b.copy()
            for D, p, o in c.lv[0]['D']: np.subtract.at(q, p, D.T @ (D @ x[p]))
            q[~ms] = 0; x += c(q)
        return u, (x.T / sc).T

def krylov(s, c, bl=6, it=8, seed=0, lam=0., X0=None):
    """ends of one cycle against the energy on a patch: Rayleigh-Ritz on a block Krylov space; slow vectors under lam"""
    rng = np.random.default_rng(seed); n = s.n; V = []; AV = []; W = np.zeros((n, bl)); u, v = c.rand(rng, bl); W[u] = v; Tm = []
    if X0 is not None: AX0 = s.K(X0); W = W - X0 @ (AX0.T @ W)
    for j in range(it):
        AW = s.K(W); bl0 = W.shape[1]
        for pas in range(3):     # unit columns, projection, then only directions that keep 1e-5 of their length; three passes
            if not W.shape[1]: break
            if pas == 0: d = 1 / np.sqrt(np.maximum((W * AW).sum(0), 1e-300)); W, AW = W * d, AW * d
            if V: Va, Aa = np.hstack(V), np.hstack(AV); h = Aa.T @ W; W = W - Va @ h; AW = AW - Aa @ h
            g = W.T @ AW; w, Q = np.linalg.eigh((g + g.T) / 2); k = w > (1e-7 if pas == 0 else .01); Q = Q[:, k] / np.sqrt(w[k]); W, AW = W @ Q, AW @ Q
        nk = W.shape[1]
        if nk < 1: break
        V.append(W); AV.append(AW); u, v = c.solve(AW, 1); W = np.zeros((n, W.shape[1])); W[u] = v; W = W - X0 @ (AX0.T @ W) if X0 is not None else W; Tm.append(W)
    Va, Aa, TV = np.hstack(V), np.hstack(AV), np.hstack(Tm); M = Aa.T @ TV; M = (M + M.T) / 2; w, Q = np.linalg.eigh(M); k = w < lam; X = Va @ Q[:, k]; res = None
    if k.any(): R = TV @ Q[:, k] - X * w[k]; res = float(np.sqrt(np.maximum((R * s.K(R)).sum(0), 0)).max())
    return float(w[0]), float(w[-1]), X, w[k], res

def pcg(s, M, xs, kmax=80, tol=1e-10, keep=False, cert=None):
    """conjugate gradients to a known answer; steps to 1e-8 in the energy, ends of the spectrum (Lanczos), slowest vector"""
    b = s.K(xs); x = np.zeros_like(xs); r = b.copy(); e0 = xs @ b; al, be, Vs, Rs = [], [], [], []; rzo = None; hit = None; d = None; hist = []; crt = None
    for k in range(1, kmax + 1):
        z = s.back(M(r[:, None]))[:, 0]; rz = r @ z
        if not rz > 0 or not np.isfinite(rz): break
        Vs.append(z / np.sqrt(rz)); Rs.append(r / np.sqrt(rz))
        if d is not None: be.append(rz / rzo); d = z + be[-1] * d
        else: d = z
        Kd = s.K(d); al.append(rz / (d @ Kd)); x = x + al[-1] * d; r = r - al[-1] * Kd; rzo = rz; r = r - np.array(Rs).T @ (np.array(Vs) @ r); e = x - xs; er = float(np.sqrt(abs(e @ s.K(e)) / e0)); hist.append(er)
        if er < 1e-8 and hit is None: hit = k
        if cert is not None and hit == k: crt = float(np.sqrt((r @ cert[0](r[:, None])[:, 0]) / cert[1] / e0) / er)
        if hit and k > hit and er > .7 * hist[-2]: al.pop(); be.pop(); hist.pop(); break      # at its rounding floor: the last step is not used
        if er < tol: break
    n = len(al)
    if n == 0: return dict(lo=0., hi=0., steps=None, ran=0, err=1., rows=0., cert_over_true=None), xs
    T = np.diag([1 / al[i] + (be[i - 1] / al[i - 1] if i else 0) for i in range(n)])
    for i in range(n - 1): T[i, i + 1] = T[i + 1, i] = np.sqrt(be[i]) / al[i]
    w, Q = np.linalg.eigh(T); o = dict(lo=float(w[0]), hi=float(w[-1]), steps=hit, ran=n, err=hist[-1], rows=float(abs(s.Gn @ x).max() / abs(x).max()), cert_over_true=crt)
    v = np.array(Vs[:n]).T @ (Q[:, 0] * (-1.) ** np.arange(n)) if keep else None
    return o, v
def cheb(s, M, a, b, N, xs):
    f = s.K(xs); e0 = xs @ f; th = (b + a) / 2; de = (b - a) / 2; s1 = th / de; rho = 1 / s1; x = np.zeros_like(xs); r = f.copy(); d = s.back(M(r[:, None]))[:, 0] / th
    for k in range(N): x = x + d; r = r - s.K(d); rn = 1 / (2 * s1 - rho); d = rn * rho * d + 2 * rn / de * s.back(M(r[:, None]))[:, 0]; rho = rn
    e = x - xs; return float(np.sqrt(abs(e @ s.K(e)) / e0))

def go(out, cid, H=4, tau=2., dep=1, lam=0., arms='E,Ea,E0,1,1a,2,3,G,T', kmax=80, seed=1, bl=6, it=8):
    t0 = time.time(); H, dep, kmax = int(H), int(dep), int(kmax); s = Tiles(cid, H, tau, dep); n = s.n; tim = [round(time.time() - t0)]; arms = arms.split(','); l = s.l
    vols = np.array([lf.vol for lf in s.dc.leaves]); o = dict(case=cid, graph_fail=s.graph_fail, seed=seed, H=H, tau=tau, dep=dep, lam=lam, n=n, leaves=s.nl, tiles=s.nt, volmin=float(vols.min()), corner=len(s.corner), fluxes=s.nf - len(s.corner), k0=int(s.onleaf.max()), info=s.info, mid=s.mid, strip_short=s.strip_short, flux_gap=s.flux_gap, nsel=[S.shape[1] for S in s.sel], tau_ok=float(max(i['nxt'] for i in s.info)))
    m = s.T[s.mid] if s.mid is not None else s.T[0]; o['mid_share'] = dict(unknowns=m['nu'], kernel=m['nu'] - 4 * len(m['cs']) + s.info[s.mid or 0]['sets'], corner=sum(1 / s.ntu[u] for u in m['co']), flux=sum(s.Qb[k].shape[1] for k in m['fs']) / 2, sel=s.sel[s.mid or 0].shape[1])
    # numbers kept: today's solver, exact tile solves, coarse functions stored whole
    by = s.sv.bytes(); o['num'] = dict(today={k: int(v) for k, v in by.items()}, exact=int(sum(T['Y'].size + T['Ha'].size + T['Li'].size for T in s.T) + sum(q['Y'].size + q['E'].size for q in s.S.values())), ftrace=int(sum(S.size for S in s.sel)))
    rng = np.random.default_rng(int(seed)); need = any(a in 'E,Ea,E0,1,1a,2,3,G,1s,2s,Gs'.split(',') for a in arms); Q0, c0 = s.coarse(); Q1 = Q0; o['coarse'] = c0; o['cgap'] = s.cgap; o['num']['coarse_fn'] = c0['nnz']; tim.append(round(time.time() - t0))
    hyb = lambda Q, M1: (lambda r: (lambda z: (lambda y: z + y - Q(s.K(y)))(M1(r - s.K(z))))(Q(r)))
    add = lambda Q, M1: (lambda r: Q(r) + M1(r))
    # control: a field in the rows = coarse part + pieces
    xs = s.exact(rng.standard_normal((n, 1))) + Q0(rng.standard_normal((n, 1))); xs /= np.sqrt(xs[:, 0] @ s.K(xs)[:, 0]); o['rows_x'] = float(abs(s.Gn @ xs).max() / abs(xs).max()); w = xs.copy()
    for T in s.T:
        for k in T['fs']: w[s.fc[k]] = s.Z[k] @ (s.Z[k].T @ xs[s.fc[k]])
    w[s.corner] = 0; acc = np.zeros_like(w)
    for t, T in enumerate(s.T):
        a = np.vstack([s.Z[k].T @ xs[s.fc[k]] for k in T['fs']] + [np.zeros((0, 1))]); fx = np.vstack([xs[T['co']]] + [s.Qb[k].T @ xs[s.fc[k]] for k in T['fs']])
        w[T['F']] = xs[T['F']] - T['Hb'] @ fx; bub = w[T['F']] - T['Ha'] @ a
        for u, v in s.lift(t, a, True): acc[u] += v
        acc[T['F']] += bub
    o['rebuild'] = float(np.linalg.norm(acc - w) / np.linalg.norm(w))
    if any(a[0] in '123T' for a in arms):
        cy = [Cyc(s, T['cells']) for T in s.T]; o['stars'] = [c.star for c in cy]; o['stars_all'] = sum(len(p) for p in s.sv.patch); o['work_tile'] = sum(c.work for c in cy); o['rim'] = [sum(c.rim for c in cy), sum(c.rimnum for c in cy) / n]; cg_ = Cyc(s, range(s.nl)); o['work_global'] = cg_.work; q = []; ex = []; sl_ = []; rounds = []
        for t, c in enumerate(cy):
            lo, hi, X, wl, res = krylov(s, c, int(bl), int(it), 0, lam)
            if lam and len(wl) and lo < lam:      # a second, larger look where slow vectors exist
                lo, hi, X, wl, res = krylov(s, c, 24, 10, 1, lam); rounds.append(1)
                for sd in range(2, 8):          # look again from other fields, away from what is already coarse, until a whole look finds nothing under lam
                    if not X.shape[1]: break
                    l2, _, X2, w2, _ = krylov(s, c, 24, 8, sd, lam, X)
                    if not len(w2): break
                    rounds[-1] += 1; X = np.hstack([X, X2]); wl = np.concatenate([wl, w2])
                    for _ in range(2): g = X.T @ s.K(X); w_, Q_ = np.linalg.eigh((g + g.T) / 2); kk = w_ > 1e-10; X = X @ (Q_[:, kk] / np.sqrt(w_[kk]))
                else: rounds[-1] = -rounds[-1]
            q.append(lo); ex.append(X); sl_.append([len(wl), res])
        o.update(cyc_lo=q, cyc_hi=hi, slow=sl_, rounds=rounds); tim.append(round(time.time() - t0))
    def Mc(m):
        def f(r):
            x = np.zeros_like(r)
            for c in cy: u, v = c.solve(r, m); x[u] += v
            return x
        return f
    glob = lambda r: (s.sv.cycle((r.T / s.sc).T).T / s.sc).T
    if lam and any(X.shape[1] for X in ex): Q1, c1 = s.coarse(True, ex); o['coarse_s'] = c1
    elif lam: Q1 = Q0; o['coarse_s'] = c0
    xs = s.back(s.exact(rng.standard_normal((n, 1))))                        # the answer the arms are asked for: no part of it made from the coarse functions
    if 'E0' in arms or 'G0' in arms: Qn, cn = s.coarse(False); o['coarse_none'] = cn
    qw = min(q) if any(a[0] in '123T' for a in arms) else 1.; qr = max(qw, lam); k0 = o['k0']
    for a in arms:
        ta = time.time()
        M, lo, hi = {'E': lambda: (hyb(Q0, s.exact), 1 / tau, k0), 'Ea': lambda: (add(Q0, s.exact), .092, k0 + 1), 'E0': lambda: (hyb(Qn, s.exact), 1 / tau, k0), 'G': lambda: (hyb(Q0, glob), None, 1.), 'G0': lambda: (hyb(Qn, glob), None, 1.), 'T': lambda: (glob, None, 1.),
                     '1': lambda: (hyb(Q0, Mc(1)), qw / tau, k0), '1a': lambda: (add(Q0, Mc(1)), None, k0 + 1), '2': lambda: (hyb(Q0, Mc(2)), (1 - (1 - qw) ** 2) / tau, k0), '3': lambda: (hyb(Q0, Mc(3)), (1 - (1 - qw) ** 3) / tau, k0),
                     '1s': lambda: (hyb(Q1, Mc(1)), qr / tau, k0), '2s': lambda: (hyb(Q1, Mc(2)), (1 - (1 - qr) ** 2) / tau, k0),
                     '3s': lambda: (hyb(Q1, Mc(3)), (1 - (1 - qr) ** 3) / tau, k0), 'Gs': lambda: (hyb(Q1, glob), None, 1.)}[a]()
        try:
            r, v = pcg(s, M, xs[:, 0], kmax, keep=True, cert=(None if a[0] not in 'GT1' or qr <= 0 or not any(b[0] in '123T' for b in arms) else (hyb(Q1 if lam else Q0, Mc(1)), qr / tau))); N = steps(lo, hi) if lo else None; r.update(plo=lo, phi=hi, N=N, Nseen=steps(r['lo'], r['hi']) if r['lo'] > 0 else None)
            v = v / np.sqrt(v @ s.K(v)); r['hard'] = pcg(s, M, xs[:, 0] / np.sqrt(xs[:, 0] @ s.K(xs[:, 0])) + v, kmax, tol=9e-9)[0]['steps']     # the slowest vector added at the same energy
            if lo and N <= 90 and a in ('E', '1', '2', '1s', '2s', '3', '3s'): r['cheb'] = cheb(s, M, lo, hi, N, xs[:, 0] / np.sqrt(xs[:, 0] @ s.K(xs[:, 0])) + v)
        except Exception as e: import traceback; traceback.print_exc(); r = dict(error=repr(e)[:200])
        r['sec'] = round(time.time() - ta); o['arm_' + a] = r; print(cid, H, a, {k: (round(v, 5) if isinstance(v, float) and abs(v) > 1e-4 else v) for k, v in r.items()}, flush=True)
    o['sec'] = tim + [round(time.time() - t0)]; open(out, 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')
    print({k: o[k] for k in ('case', 'n', 'leaves', 'tiles', 'k0', 'corner', 'fluxes', 'nsel', 'mid_share', 'coarse', 'cgap', 'rebuild', 'rows_x', 'strip_short', 'flux_gap', 'tau_ok', 'sec')}, [round(v, 3) for v in o.get('cyc_lo', [])], o.get('slow'), o.get('coarse_s'), flush=True)
if __name__ == '__main__':
    kw = {}; ps = []
    for a in sys.argv[2:]:
        if '=' in a: k, v = a.split('='); kw[k] = v if k == 'arms' else float(v)
        else: ps.append(a)
    for a in ps:
        try: go(sys.argv[1], a, **kw)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=a, error=repr(E)[:300], **kw)) + '\n')
