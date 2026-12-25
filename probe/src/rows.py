"""rows.py out.jsonl case pose.. [key=val ..]: a coarse space chosen by local eigenproblems, built in the rows themselves.
Tiles of leaves without overlap; weights 0 or 1 on the shared unknowns; pieces put back in the rows by tile-local maps.
keys: tau, Hc (tile leaves), y1 (1: bottom tile row = one leaf row), modes (E: least-energy put-back, T: graph-map put-back,
none: no selected function), rt (relative rank cut of the set-up's singular value decompositions), ex (1: dense spectrum)."""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl
import rigsys, levsys

def chunks(lo, hi, H):   # copied from ../ecatt/sel.py
    k = max(1, round((hi - lo) / H)); e = [lo + round(i * (hi - lo) / k) for i in range(k + 1)]; return list(zip(e[:-1], e[1:]))
def steps(lo, hi, tol=1e-8):   # copied from ../ecatt/sel.py
    c = hi / lo; return int(np.ceil(np.arccosh(1 / tol) / np.arccosh((c + 1) / (c - 1)))) if c > 1 + 1e-12 else 1
def cg(A, M, tol=1e-8, seed=1, kmax=3000):   # copied from ../ecatt/sel.py
    rng = np.random.default_rng(seed); xs = M @ (A @ rng.standard_normal(len(A))); b = A @ xs; x = np.zeros(len(A)); r = b.copy(); z = M @ r; p = z.copy(); e0 = xs @ b; rz = r @ z
    for k in range(1, kmax + 1):
        Ap = A @ p; al = rz / (p @ Ap); x += al * p; r -= al * Ap; e = x - xs
        if e @ (A @ e) <= tol ** 2 * e0: return k
        z = M @ r; rz, old = r @ z, rz; p = z + rz / old * p
    return -1

def cheb(A, M, a, b, N, xs, more=(1, 3)):
    """fixed Chebyshev on [a, b], zero start (after ../ecatt/sel.py, the answer xs given): energy error over the answer's energy after N and 3N steps"""
    f = A @ xs; e0 = xs @ f; th = (b + a) / 2; de = (b - a) / 2; s1 = th / de; rho = 1 / s1; x = np.zeros(len(A)); r = f.copy(); d = M @ r / th; out = []
    for k in range(1, max(more) * N + 1):
        x += d; r -= A @ d; rn = 1 / (2 * s1 - rho); d = rn * rho * d + 2 * rn / de * (M @ r); rho = rn
        if k in [j * N for j in more]: e = x - xs; out.append(float(np.sqrt(e @ (A @ e) / e0)))
    return out

class Gap:
    """rank of a matrix by its singular values at a relative cut; the gap on both sides is kept"""
    def __init__(s, rt): s.rt = rt; s.kept = np.inf; s.drop = 0.; s.n = 0
    def svd(s, M, full=True):
        if M.shape[0] == 0 or M.shape[1] == 0: return np.zeros((M.shape[0], M.shape[0])), np.zeros(0), np.eye(M.shape[1]), 0
        U, S, Vt = np.linalg.svd(M, full_matrices=full); r = int((S > s.rt * S[0]).sum()) if S[0] > 0 else 0; s.n += 1
        if r: s.kept = min(s.kept, S[r - 1] / S[0])
        if r < len(S): s.drop = max(s.drop, S[r] / S[0])
        return U, S, Vt, r
    def rep(s): return [float(s.kept), float(s.drop), s.n]

class Rows:
    def __init__(s, q, Hc=6, y1=0, rt=1e-10):
        s.q = q; n = s.n = q.n; B = q.B.tocsr(); nrm = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); assert (nrm > 0).all(); B = (sp.diags(1 / nrm) @ B).tocsr(); s.B = B; nl = len(q.lf); nr = s.nr = B.shape[0] // nl; assert B.shape[0] == nr * nl, (B.shape, nl); s.rw = lambda lv: (nr * np.asarray(lv)[:, None] + np.arange(nr)).ravel()
        for c, l in enumerate(q.lf):   # rows local to a leaf
            cols = np.unique(B[nr * c:nr * c + nr].indices); assert np.isin(cols, l['dof']).all(), 'a row reads outside its leaf'
        ij = np.array([l['cen'] if 'cen' in l and 'lv' in l else tuple(v + .5 for v in l['ij']) for l in q.lf], float); lo = np.floor(ij.min(0) + 1e-9).astype(int); hi = np.ceil(ij.max(0) - 1e-9).astype(int); nd = ij.shape[1]
        ch = [chunks(lo[d], hi[d], Hc) for d in range(nd)]
        if y1: ch[1] = [(lo[1], lo[1] + y1)] + chunks(lo[1] + y1, hi[1], Hc)
        s.cy = ch[1]; ti = np.stack([np.searchsorted([a for a, _ in ch[d]], ij[:, d], side='right') - 1 for d in range(nd)], 1); tiles = sorted(set(map(tuple, ti.tolist()))); tid = {t: k for k, t in enumerate(tiles)}; s.txy = tiles; tl = np.array([tid[tuple(t)] for t in ti.tolist()]); s.nt = nt = len(tiles)
        ts = [set() for _ in range(n)]
        for c, l in enumerate(q.lf):
            for u in l['dof']: ts[u].add(int(tl[c]))
        assert all(ts), 'an unknown in no leaf'
        ent = {}
        for u in range(n):
            if len(ts[u]) > 1: ent.setdefault(tuple(sorted(ts[u])), []).append(u)
        s.edges = {k: np.array(v) for k, v in ent.items() if len(k) == 2}; s.corner = np.array(sorted(u for k, v in ent.items() if len(k) > 2 for u in v), int)
        s.gT = Gap(rt); s.gP = Gap(rt); s.gV = Gap(rt); s.gG = Gap(rt); s.T = []; s.cons = []   # constraints: (unknowns, vector, kind)
        for u in s.corner: s.cons.append((np.array([u]), np.ones(1), 'corner'))
        for t in range(nt):
            lv = np.flatnonzero(tl == t); c = np.array(sorted({int(u) for k in lv for u in q.lf[k]['dof']})); loc = np.full(n, -1); loc[c] = np.arange(len(c)); rows = s.rw(lv); Bt = B[rows][:, c].toarray(); Kt = np.zeros((len(c), len(c)))
            for k in lv: d = loc[q.lf[k]['dof']]; R = q.lf[k]['R']; Kt[np.ix_(d, d)] += R.T @ R
            Rst = np.zeros((sum(q.lf[k]['R'].shape[0] for k in lv), len(c))); r0 = 0
            for k in lv: R = q.lf[k]['R']; Rst[r0:r0 + R.shape[0], loc[q.lf[k]['dof']]] = R; r0 += R.shape[0]
            Fn = np.linalg.qr(Rst, mode='r') if Rst.shape[0] > Rst.shape[1] else Rst; del Rst
            isint = np.array([len(ts[u]) == 1 for u in c]); I = np.flatnonzero(isint); G = np.flatnonzero(~isint); U, S, Vt, r = s.gT.svd(Bt[:, I]); Nl = U[:, r:]; Y = Vt[r:].T
            Tm = -(Vt[:r].T / S[:r]) @ (U[:, :r].T @ Bt[:, G])                    # the tile's graph map: shared values -> least-norm interior values that meet the rows
            AII = Y.T @ Kt[np.ix_(I, I)] @ Y; AII = (AII + AII.T) / 2
            try: cf = sl.cho_factor(AII); bub = lambda W, Y=Y, cf=cf, Kt=Kt, I=I: Y @ sl.cho_solve(cf, Y.T @ (Kt[I] @ W))
            except Exception: pi = np.linalg.pinv(AII, hermitian=True); bub = lambda W, Y=Y, pi=pi, Kt=Kt, I=I: Y @ (pi @ (Y.T @ (Kt[I] @ W))); s.bad = getattr(s, 'bad', 0) + 1
            eg = [k for k in s.edges if t in k]; assert eg, 'a tile with no edge'
            F = Nl.T @ Bt[:, G]                                                   # one functional for each left null vector of the interior rows
            for k in eg:
                gl = loc[s.edges[k]]; pos = np.searchsorted(G, gl)
                for f in F: s.cons.append((s.edges[k], f[pos].copy(), 'flux'))
            s.T.append(dict(Fn=Fn, c=c, loc=loc, lv=lv, rows=rows, Bt=Bt, Kt=Kt, I=I, G=G, Tm=Tm, bub=bub, eg=eg, ne=len(eg), nnull=Nl.shape[1], Y=Y))
        s.nprimal = len(s.cons); s.P = []
        pat = sorted(s.edges); colr = {}
        for k in pat: used = {colr[o] for o in colr if set(o) & set(k)}; colr[k] = min(x for x in range(99) if x not in used)
        s.Nc = 1 + max(colr.values()); s.pat = pat
    def ext(s, t, k, form):
        """tile t, edge k: closure-sized matrix E (columns = the edge's unknowns): values on the edge, zeros on the other shared unknowns, inside by the put-back"""
        T = s.T[t]; gl = T['loc'][s.edges[k]]; pos = np.searchsorted(T['G'], gl); E = np.zeros((len(T['c']), len(gl))); E[gl, np.arange(len(gl))] = 1.; E[T['I']] = T['Tm'][:, pos]
        if form == 'E': E[T['I']] -= T['bub'](E)
        return E, gl
    def piece(s, t, k, form):
        """tile t's part of P_g as a closure x closure matrix: the edge's extension plus a share of what is left inside"""
        T = s.T[t]; nc = len(T['c']); R = np.eye(nc); Pk = None
        for o in T['eg']:
            E, gl = s.ext(t, o, form); R[:, gl] -= E
            if o == k: Pk = np.zeros((nc, nc)); Pk[:, gl] = E
        R[T['G']] = 0.                                                            # what is left lives inside (exactly so on the constrained space)
        return Pk + R / T['ne']
    def setup(s, form, tau, select=True, plant=1.):
        """local eigenproblems of every tile pair; returns the selected functionals and the pieces"""
        out = []; info = []
        for k in s.pat:
            i, j = k; Ti, Tj = s.T[i], s.T[j]; c = np.union1d(Ti['c'], Tj['c']); loc = np.full(s.n, -1); loc[c] = np.arange(len(c)); li, lj = loc[Ti['c']], loc[Tj['c']]; nc = len(c)
            Bg = np.zeros((len(Ti['rows']) + len(Tj['rows']), nc)); Bg[:len(Ti['rows'])][:, li] = Ti['Bt']; Bg[len(Ti['rows']):][:, lj] = Tj['Bt']
            cs = [(loc[u], f) for u, f, _ in s.cons[:s.nprimal] if (loc[u] >= 0).all()]; Cg = np.zeros((len(cs), nc))
            for a, (u, f) in enumerate(cs): Cg[a, u] = f
            _, _, Vt, r = s.gP.svd(np.vstack([Bg, Cg])); X = Vt[r:].T                                  # the pair's in-rows fields that meet the fixed constraints
            Pg = np.zeros((nc, nc)); Pi = s.piece(i, k, form); Pj = s.piece(j, k, form); Pg[np.ix_(li, li)] = Pi; Pg[np.ix_(lj, lj)] = Pj      # the edge's own rows and columns agree in both
            Ki = np.zeros((nc, nc)); Kj = np.zeros((nc, nc)); Ki[np.ix_(li, li)] = Ti['Kt']; Kj[np.ix_(lj, lj)] = Tj['Kt']; PX = Pg @ X; G = PX.T @ (Ki + Kj) @ PX; N = X.T @ (Ki / Ti['ne'] + Kj / Tj['ne']) @ X; G = (G + G.T) / 2; N = (N + N.T) / 2
            w, V = np.linalg.eigh(N + G); keep = w > 1e-12 * w[-1]; Wh = V[:, keep] / np.sqrt(w[keep]); th, Z = np.linalg.eigh(Wh.T @ G @ Wh); lam = th / np.maximum(1 - th, 1e-300); kp = np.flatnonzero(lam * plant > tau) if select else np.zeros(0, int)
            L = (Wh @ Z[:, kp]).T @ (N + G) @ X.T                                 # functionals on the pair's unknowns
            for f in L: out.append((c, f, 'sel'))
            rest = np.delete(lam, kp); info.append(dict(k=k, dim=X.shape[1], kept=len(kp), inf=int((th > 1 - 1e-9).sum()), nxt=float(rest.max()) if len(rest) else 0., dropped=int((~keep).sum())))
            info[-1]['P'] = (c, c, Pg, Ki + Kj)
        return out, info
    def spaces(s):
        return [(np.concatenate([s.T[i]['c'][s.T[i]['I']], s.T[j]['c'][s.T[j]['I']], s.edges[(i, j)]]), np.concatenate([s.T[i]['rows'], s.T[j]['rows']])) for i, j in s.pat]

class Ring(Rows):
    """one piece a tile: the tile, its edges at weight 1/2, and the edges' put-back in the first leaves of the neighbours"""
    def __init__(s, q, Hc=6, y1=0, rt=1e-10):
        Rows.__init__(s, q, Hc, y1, rt); s.fac = 1; n = s.n; B = s.B; q = s.q; s.cons = [c for c in s.cons if c[2] == 'corner']; s.gS = Gap(rt); s.S = {}; s.Nf = {}; lof = q.leaves_of
        tl = np.zeros(len(q.lf), int)
        for t, T in enumerate(s.T): tl[T['lv']] = t
        for k in s.pat:
            g = s.edges[k]
            for t in k:
                lv = np.array(sorted({c for u in g for c in lof[u] if tl[c] == t})); ins = set(lv.tolist()); F = np.array(sorted({int(u) for c in lv for u in q.lf[c]['dof'] if all(x in ins for x in lof[u])}), int); rows = s.rw(lv)
                BF = B[rows][:, F].toarray(); Bg = B[rows][:, g].toarray(); U, S, Vt, r = s.gS.svd(BF); Nl = U[:, r:]; Y = Vt[r:].T; Tm = -(Vt[:r].T / S[:r]) @ (U[:, :r].T @ Bg)
                for f in Nl.T @ Bg: s.cons.append((g, f.copy(), 'flux')); s.Nf.setdefault(k, []).append(f.copy())
                a = np.concatenate([F, g]); loc = np.full(n, -1); loc[a] = np.arange(len(a)); Ks = np.zeros((len(a), len(a)))
                for c in lv: d = loc[q.lf[c]['dof']]; R = q.lf[c]['R'][:, d >= 0]; d = d[d >= 0]; Ks[np.ix_(d, d)] += R.T @ R
                Rst = np.zeros((sum(q.lf[c]['R'].shape[0] for c in lv), len(a))); r0 = 0
                for c in lv: d = loc[q.lf[c]['dof']]; R = q.lf[c]['R']; Rst[r0:r0 + R.shape[0], d[d >= 0]] = R[:, d >= 0]; r0 += R.shape[0]
                Rs = np.linalg.qr(Rst, mode='r') if Rst.shape[0] > Rst.shape[1] else Rst; del Rst
                nF = len(F); AY = Y.T @ Ks[:nF, :nF] @ Y; Em = Tm - Y @ np.linalg.lstsq((AY + AY.T) / 2, Y.T @ (Ks[:nF, :nF] @ Tm + Ks[:nF, nF:]), rcond=None)[0] if Y.shape[1] else Tm
                s.S[(k, t)] = dict(lv=lv, F=F, rows=rows, T=Tm, E=Em, Ks=Ks, Rs=Rs, nnull=Nl.shape[1])
        s.nprimal = len(s.cons); lset = []
        for t, T in enumerate(s.T): lset.append(set(T['lv'].tolist()) | {int(c) for k in T['eg'] for c in s.S[(k, k[0] if k[1] == t else k[1])]['lv']})
        col = [sum((v % 2) << d for d, v in enumerate(t)) for t in s.txy]                            # colours by lattice position; kept only if no two of a colour share a leaf
        if any(col[o] == col[t] and lset[o] & lset[t] for t in range(s.nt) for o in range(t)):
            col = []
            for t in range(s.nt): used = {col[o] for o in range(t) if lset[o] & lset[t]}; col.append(min(x for x in range(99) if x not in used))
        s.Nc = 1 + max(col)
    def setup(s, form, tau, select=True, plant=1.):
        out = []; info = []; n = s.n
        for t, T in enumerate(s.T):
            c = T['c']; oth = [(k, k[0] if k[1] == t else k[1]) for k in T['eg']]; po = np.concatenate([c] + [s.S[x]['F'] for x in oth]); assert len(set(po.tolist())) == len(po); loc = np.full(n, -1); loc[po] = np.arange(len(po)); nc = len(c)
            Pm = np.zeros((len(po), nc)); Pm[:nc] = np.eye(nc); Kp = np.zeros((len(po), len(po))); Kp[:nc, :nc] = T['Kt']
            for k, o in oth:
                g = s.edges[k]; gl = T['loc'][g]; Si = s.S[(k, t)]; So = s.S[(k, o)]; key = 'E' if form == 'E' else 'T'
                Pm[np.ix_(T['loc'][Si['F']], gl)] -= .5 * Si[key]; Pm[gl, gl] -= .5; Pm[np.ix_(loc[So['F']], gl)] += .5 * So[key]
                a = loc[np.concatenate([So['F'], g])]; Kp[np.ix_(a, a)] += So['Ks']
            Pm[T['loc'][s.corner[np.isin(s.corner, c)]]] = 0.
            cs = [(T['loc'][u], f) for u, f, _ in s.cons[:s.nprimal] if (T['loc'][u] >= 0).all()]; Cg = np.zeros((len(cs), nc))
            for a, (u, f) in enumerate(cs): Cg[a, u] = f
            _, _, Vt, r = s.gP.svd(np.vstack([T['Bt'], Cg])); X = Vt[r:].T
            PX = Pm @ X
            if not s.fac:                                                             # first form (kept beside): the two energies as formed matrices, directions under 1e-12 of the largest left out
                G = PX.T @ Kp @ PX; N = X.T @ T['Kt'] @ X; G = (G + G.T) / 2; N = (N + N.T) / 2
                w, V = np.linalg.eigh(N + G); keep = w > 1e-12 * w[-1]; Wh = V[:, keep] / np.sqrt(w[keep]); th, Z = np.linalg.eigh(Wh.T @ G @ Wh); lam = th / np.maximum(1 - th, 1e-300); kp = np.flatnonzero(lam * plant > tau) if select else np.zeros(0, int)
                L = (Wh @ Z[:, kp]).T @ (N + G) @ X.T
            else:                                                                     # the energies by their square roots, never formed: singular values of the stacked roots
                A2 = np.vstack([T['Fn'] @ PX[:nc]] + [s.S[x]['Rs'] @ PX[loc[np.concatenate([s.S[x]['F'], s.edges[x[0]]])]] for x in oth]); A1 = T['Fn'] @ X
                U, sg, Vt = np.linalg.svd(np.vstack([A1, A2]), full_matrices=False); keep = sg > 1e-13 * sg[0]; U2 = U[len(A1):, keep]; _, t2, Zt = np.linalg.svd(U2, full_matrices=False); th = np.minimum(t2 ** 2, 1.); Z = Zt.T; lam = th / np.maximum(1 - th, 1e-300); kp = np.flatnonzero(lam * plant > tau) if select else np.zeros(0, int)
                L = np.vstack([(Z[:, kp].T * sg[keep]) @ Vt[keep] @ X.T, Vt[~keep] @ X.T])   # directions under the cut are made coarse too (one too many never hurts)
                lam = np.sort(lam)[::-1]
            for f in L: out.append((c, f, 'sel'))
            rest = np.delete(lam, kp); info.append(dict(k=t, dim=X.shape[1], kept=len(kp), inf=int((th > 1 - 1e-9).sum()), nxt=float(rest.max()) if len(rest) else 0., dropped=int((~keep).sum()), lam=np.sort(lam)[::-1][:40].tolist(), P=(c, po, Pm, Kp)))
        return out, info
    def spaces(s):
        o = []
        for t, T in enumerate(s.T):
            oth = [(k, k[0] if k[1] == t else k[1]) for k in T['eg']]; o.append((np.concatenate([T['c'][T['I']]] + [s.edges[k] for k in T['eg']] + [s.S[x]['F'] for x in oth]), np.concatenate([T['rows']] + [s.S[x]['rows'] for x in oth])))
        return o

class Conf(Ring):
    """the same pieces made total: each edge's values split into the span of its net-flux functionals and the rest; only the rest is put back.
    What the pieces leave is the least-energy in-rows field whose shared values are corner values and net-flux parts: a fixed, local coarse space.
    Coarse space = that space + the pieces of the selected local eigenvectors: members of the rows' kernel, each living on a tile and its ring."""
    def __init__(s, q, Hc=6, y1=0, rt=1e-10):
        Ring.__init__(s, q, Hc, y1, rt); s.gF = Gap(rt); s.Qg = {}; s.Qb = {}
        for k in s.pat:
            g = s.edges[k]; Nm = np.array(s.Nf.get(k, np.zeros((0, len(g))))).reshape(-1, len(g)); Nm = Nm / np.maximum(np.linalg.norm(Nm, axis=1), 1e-300)[:, None]; _, _, Vt, r = s.gF.svd(Nm); s.Qg[k] = np.eye(len(g)) - Vt[:r].T @ Vt[:r]; s.Qb[k] = Vt[r:]
    def setup(s, form, tau, select=True, plant=1.):
        out = []; info = []; n = s.n; key = 'E' if form == 'E' else 'T'
        for t, T in enumerate(s.T):
            c = T['c']; oth = [(k, k[0] if k[1] == t else k[1]) for k in T['eg']]; po = np.concatenate([c] + [s.S[x]['F'] for x in oth]); loc = np.full(n, -1); loc[po] = np.arange(len(po)); nc = len(c)
            Zm = np.eye(nc); Pm = np.zeros((len(po), nc))
            for k, o in oth:
                g = s.edges[k]; gl = T['loc'][g]; Si = s.S[(k, t)]; So = s.S[(k, o)]; Q = s.Qg[k]; Ei = Si[key] @ Q; fi = T['loc'][Si['F']]
                Zm[np.ix_(fi, gl)] -= Ei; Zm[np.ix_(gl, gl)] -= Q; Pm[np.ix_(fi, gl)] += .5 * Ei; Pm[np.ix_(gl, gl)] += .5 * Q; Pm[np.ix_(loc[So['F']], gl)] += .5 * So[key] @ Q
            Pm[T['I']] += T['bub'](Zm)
            _, _, Vt, r = s.gP.svd(T['Bt']); X = Vt[r:].T; PX = Pm @ X
            A2 = np.vstack([T['Fn'] @ PX[:nc]] + [s.S[x]['Rs'] @ PX[loc[np.concatenate([s.S[x]['F'], s.edges[x[0]]])]] for x in oth]); A1 = T['Fn'] @ X
            U, sg, Vt = np.linalg.svd(np.vstack([A1, A2]), full_matrices=False); keep = sg > 1e-13 * sg[0]; U2 = U[len(A1):, keep]; _, t2, Zt = np.linalg.svd(U2, full_matrices=False); th = np.minimum(t2 ** 2, 1.); lam = th / np.maximum(1 - th, 1e-300); kp = np.flatnonzero(lam * plant > tau) if select else np.zeros(0, int)
            Cf = PX @ np.hstack([(Vt[keep].T / sg[keep]) @ Zt.T[:, kp], Vt[~keep].T])        # the pieces of the selected vectors (and of any direction under the cut)
            for f in Cf.T: out.append((po, f, 'sel'))
            Kp = None; rest = np.delete(lam, kp); info.append(dict(k=t, dim=X.shape[1], kept=len(kp), inf=int((th > 1 - 1e-9).sum()), nxt=float(rest.max()) if len(rest) else 0., dropped=int((~keep).sum()), lam=lam[:40].tolist(), P=(c, po, Pm, Kp)))
        return out, info
    def fixed(s, Q, A):
        """the fixed coarse space in the kernel's coordinates: in-rows fields whose edge values lie in the net-flux spans, energy-orthogonal to every tile's inside"""
        r_, c_, v_ = [], [], []; nr = 0
        for k in s.pat:
            g = s.edges[k]; Qb = s.Qb[k]
            for f in Qb: r_.append(np.full(len(g), nr)); c_.append(g); v_.append(f); nr += 1
        Mc = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), (nr, s.n)); gH = Gap(s.gF.rt); _, _, Vt, r = gH.svd(Mc @ Q); Zc = Vt[r:].T; del Vt; nint = 0
        H = Zc.copy()
        for T in s.T:
            Zi = Q[T['c'][T['I']]].T @ T['Y']; AZ = A @ Zi; H -= Zi @ np.linalg.solve(Zi.T @ AZ, AZ.T @ Zc); nint += Zi.shape[1]
        U, S, _ = np.linalg.svd(H, full_matrices=False); rk = Zc.shape[1] - nint; s.fix_gap = [float(S[rk - 1] / S[0]), float(S[rk] / S[0]) if rk < len(S) else 0., rk]; return U[:, :rk], Mc

def go(out, cid, pose, tau=2., Hc=6, y1=0, modes='E,T,none', rt=1e-10, ex=1, seed=0, lay='ring', stiff=0., where='far', L=0, fac=1):
    t0 = time.time(); st = None
    if cid.startswith('box3'): return go3(out, cid, pose, tau, Hc, modes, rt, ex, seed, lay, t0)
    p = rigsys.make(cid, pose, int(L), 1e-4, 10, 'throat' if L else 'none')
    if stiff:   # one leaf's energy multiplied (as ../ecatt/sel.py): a full leaf far from the body, or the leaf nearest the throat
        i = np.array([p.g.W(b[[0, 2]] / 2 + b[[1, 3]] / 2) for b in p.bx]); full = p.pc > 1 - 1e-9; dd = np.hypot(*(i - (np.array([10., 12.]) if where == 'far' else np.array([1.5, .6]))).T); dd[~full & (where == 'far')] = 1e9; st = (int(dd.argmin()), stiff)
    q = rigsys.RigSys(p, st) if not L else levsys.LevSys(p); return core(out, q, dict(case=cid, pose=pose, L=int(L), stiff=stiff, where=where, tiny=float(p.pc.min())), tau, Hc, y1, modes, rt, ex, seed, lay, t0, fac)
def core(out, q, meta, tau, Hc, y1, modes, rt, ex, seed, lay, t0, fac=1, chb=1):
    cid, pose = meta['case'], meta['pose']; s = dict(ring=Ring, pair=Rows, conf=Conf)[lay](q, int(Hc), int(y1), rt); s.fac = int(fac); n = s.n; B = s.B
    o = dict(meta, fac=int(fac), nleaf=len(q.lf), kerr=getattr(q, 'kerr', None), lay=lay, tau=tau, Hc=int(Hc), y1=int(y1), rt=rt, n=n, nrows=B.shape[0], ntile=s.nt, npair=len(s.pat), Nc=s.Nc, ncorner=len(s.corner), nflux=s.nprimal - len(s.corner), nnull=[T['nnull'] for T in s.T], ne=[T['ne'] for T in s.T], csz=[len(T['c']) for T in s.T], gap_tile=s.gT.rep(), bad_tile=getattr(s, 'bad', 0), gap_strip=s.gS.rep() if lay != 'pair' else None, strip_null=[v['nnull'] for v in s.S.values()] if lay != 'pair' else None)
    if ex:
        gQ = Gap(rt); _, _, Vt, r = gQ.svd(B.toarray()); Q = Vt[r:].T.copy(); del Vt, _; m = Q.shape[1]; A = Q.T @ (q.K @ Q); A = (A + A.T) / 2; wA = np.linalg.eigvalsh(A); o.update(m=m, gap_B=gQ.rep(), A_lo=float(wA[0]), A_hi=float(wA[-1]), rowsQ=float(abs(B @ Q).max()))
        # exact in-rows solves on the tile pairs
        M1 = np.zeros((m, m)); gV = Gap(rt); vdim = []
        for Sg, rows in s.spaces():
            _, _, Vt, r = gV.svd(B[rows][:, Sg].toarray()); Y = Q[Sg].T @ Vt[r:].T; AY = Y.T @ A @ Y; M1 += Y @ np.linalg.solve((AY + AY.T) / 2, Y.T); vdim.append(Y.shape[1])
        o.update(gap_pair=gV.rep(), vdim=vdim)
    rng = np.random.default_rng(int(seed))
    for md in modes.split(','):
        form = 'T' if md == 'T' else 'E'; s.gP = Gap(rt); sel, info = s.setup(form, tau, md != 'none', 0.9 if md == 'plant' else 1.); cons = s.cons[:s.nprimal] + sel
        r_ = dict(nsel=len(sel), flagged=sum(i['nxt'] > tau * (1 + 1e-9) for i in info), per=[i['kept'] for i in info], inf=[i['inf'] for i in info], nxt=max(i['nxt'] for i in info), dims=[i['dim'] for i in info], lam=[i.get('lam', [])[:12] for i in info], dropped=sum(i['dropped'] for i in info), gap_local=s.gP.rep())
        if ex:
            if lay == 'conf':
                if md == modes.split(',')[0]: Hf, Mc = s.fixed(Q, A)
                Cs = np.zeros((n, len(sel)))
                for a_, (u, f, _) in enumerate(sel): Cs[u, a_] = f
                r_['rows_coarse'] = float(abs(B @ Cs).max()) if len(sel) else 0.; Cm = np.hstack([Hf, Q.T @ Cs]); del Cs; LQ = (A @ Cm).T; Dp = Hf.shape[1]; r_['fix_gap'] = s.fix_gap
            else:
                L = sp.lil_matrix((len(cons), n))
                for a_, (u, f, _) in enumerate(cons): L[a_, u] = f
                LQ = (L.tocsr() @ Q); Dp = Gap(rt).svd((L.tocsr()[:s.nprimal] @ Q))[3]
            LQ = LQ / np.maximum(np.linalg.norm(LQ, axis=1), 1e-300)[:, None]; gL = Gap(rt); _, _, Vt, D = gL.svd(LQ); Zd = Vt[D:].T; Cf = Vt[:D].T
            r_.update(D=D, frac=D / m, D_fixed=Dp, gap_cons=gL.rep())
            # the construction itself, on random members of the constrained space
            h3 = []; rowp = []; spl = []
            for _ in range(3):
                v = Q @ (Zd @ rng.standard_normal(Zd.shape[1])); acc = np.zeros(n); e = 0.; rw = 0.
                for i in info:
                    c, po, Pg, Kg = i['P']; pv = Pg @ v[c]; acc[po] += pv; e += (pv @ Kg @ pv) if Kg is not None else 0.; x = np.zeros(n); x[po] = pv; rw = max(rw, float(abs(B @ x).max()))
                if lay == 'conf': d_ = acc - v; acc = v + d_ * 0 + 0 * acc; h3x = max(float(abs(Mc @ d_).max()), max(float(abs(T['Y'].T @ (q.K @ d_)[T['c'][T['I']]]).max()) for T in s.T)) / float(abs(v).max()); acc = v + h3x * np.linalg.norm(v) * np.eye(1, n).ravel()
                h3.append(float(np.linalg.norm(acc - v) / np.linalg.norm(v))); rowp.append(rw / float(abs(v).max())); spl.append(float(e / (v @ (q.K @ v))))
            r_.update(h3=max(h3), rows_piece=max(rowp), split=max(spl))
            try:
                AZ = A @ Zd; S_ = Zd.T @ AZ; T_ = AZ.T @ M1 @ AZ; del AZ; T_ = (T_ + T_.T) / 2; S_ = (S_ + S_.T) / 2; slow = Zd @ sl.eigh(T_, S_, subset_by_index=[0, 0])[1][:, 0] if chb else None; w = sl.eigvalsh(T_, S_, overwrite_a=True, overwrite_b=True); del T_, S_, Zd; C = np.linalg.solve(A, Cf); AC = A @ C; E = C.T @ AC; E = (E + E.T) / 2; Pm = -C @ np.linalg.solve(E, AC.T); Pm[np.diag_indices(m)] += 1.; M = Pm @ M1 @ Pm.T; del Pm; M += C @ np.linalg.solve(E, C.T); M = (M + M.T) / 2
                lo_set = 1 / max(1., r_['nxt']); r_.update(lo=float(w[0]), hi=float(w[-1]), low5=w[:5].tolist(), exact=steps(w[0], w[-1]) if w[0] > 0 else None, cg=cg(A, M), lo_setup=lo_set, N_setup=steps(lo_set, s.Nc))
                if chb:   # the fixed polynomial run to the proved count: the slowest mode itself, and a random answer plus the slowest mode
                    Np = steps(1 / max(1., tau), s.Nc); xr = rng.standard_normal(m); xr = xr / np.sqrt(xr @ A @ xr) + slow / np.sqrt(slow @ A @ slow); r_.update(cheb_slow=cheb(A, M, 1 / max(1., tau), s.Nc, Np, slow), cheb_mix=cheb(A, M, 1 / max(1., tau), s.Nc, Np, xr))
                del M, C, AC
            except Exception as E_: r_['error'] = repr(E_)[:160]
        for i in info: del i['P']
        o[md] = r_; g = r_.get; lo_p = 1 / max(1., tau); o.update(lo_proved=lo_p, N_proved=steps(lo_p, s.Nc))
        print(f"{cid} {pose} y1={int(y1)} {md}: m {o.get('m')} fixed {g('D_fixed')} D {g('D')} ({100 * (g('frac') or 0):.1f} %) sel {r_['nsel']} max a pair {max(r_['per'])} | lo {g('lo')} hi {g('hi')} cg {g('cg')} proved [{lo_p}, {s.Nc}] N {o['N_proved']} | h3 {g('h3')} rows {g('rows_piece')} split {g('split')} nxt {r_['nxt']:.3g} gaps {s.gT.rep()} {r_['gap_local']} {g('gap_cons')}", flush=True)
    o['sec'] = round(time.time() - t0); open(out, 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n'); return o
def go3(out, cid, pose, tau, Hc, modes, rt, ex, seed, lay, t0):
    """box3:<h>: a cavity with flat walls off the lattice (the second 3-D code's own rig, files geom, disc, boxrig copied unchanged); pose: none, or a solid box x0,y0,z0,x1,y1,z1"""
    import boxrig, disc, sys3
    h = float(cid.split(':')[1]); bx = [] if pose == 'none' else [(tuple(float(v) for v in pose.split(',')[:3]), tuple(float(v) for v in pose.split(',')[3:]))]
    r = boxrig.BoxRig(bx, 0, None, h); dc = disc.Disc(r); dc.assemble(); q = sys3.Sys3(dc)
    return core(out, q, dict(case=cid, pose=pose, L=0, vol=[float(v) for v in np.quantile([l.vol / l.h ** 3 for l in dc.leaves], [0, .1, .5])]), tau, Hc, 0, modes, rt, ex, seed, lay, t0)
if __name__ == '__main__':
    kw = {}; ps = []
    for a in sys.argv[3:]:
        if '=' in a: k, v = a.split('='); kw[k] = v if k in ('modes', 'lay', 'where') else float(v)
        else: ps.append(a)
    for a in ps:
        try: go(sys.argv[1], sys.argv[2], a, **kw)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=sys.argv[2], pose=a, error=repr(E), **{k: v for k, v in kw.items()})) + '\n')
