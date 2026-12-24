"""The count's proof for kern.Solver: an explicit splitting of a kernel field into kernel parts, one a patch, and one dense top eigenvalue a part."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
def add(a, b, f=1.):
    o = dict(a)
    for k, v in b.items(): o[k] = o.get(k, 0.) + f * v
    return o
def mat(rows, n):
    r = np.repeat(np.arange(len(rows)), [len(z) for z in rows]); return sp.csr_matrix((np.array([v for z in rows for v in z.values()], float), (r, np.array([k for z in rows for k in z], int))), (len(rows), n))
class Proof:
    def __init__(p, s): p.s = s; p.bad = []; p.split()
    def split(p):
        s = p.s; n = s.n; nq = len(s.cun); wet = lambda v: v in s.vert; pv = lambda v, c: {int(s.vert[v][c]): s.sc[s.vert[v][c]]}
        cm = [{} for _ in range(nq)]
        for q, (a, b, c) in enumerate(s.cun):
            if not s.cin[q] or not wet((a, b)) or (a % 2 and b % 2): continue
            if a % 2 == 0 and b % 2 == 0: cm[q] = pv((a, b), c); continue
            r = add({}, pv((a, b), c), 2.)
            for e in ([(a - 1, b), (a + 1, b)] if a % 2 else [(a, b - 1), (a, b + 1)]):
                if wet(e): r = add(r, pv(e, c), -.5)
            cm[q] = r
        for o in s.own: cm[o] = {}
        cm = mat(cm, n); E = sp.csr_matrix((np.ones(sum(len(s.cE[k]) for k in s.ckeys)), (np.repeat(np.arange(len(s.ckeys)), [len(s.cE[k]) for k in s.ckeys]), np.concatenate([s.cE[k] for k in s.ckeys]))), (len(s.ckeys), s.nseg)); Fc = sp.csr_matrix(s.Fc)
        cm = cm + sp.csr_matrix((np.ones(len(s.own)), (s.own, np.arange(len(s.own)))), (nq, len(s.own))) @ sp.diags(1 / s.cdg) @ (E @ s.F - Fc @ cm); p.Pi = (s.Csp @ cm).tocsr()
        # potentials: zero at the outer wall, at wet coarse vertices and wherever a matched coarse face leads
        Fr = [dict(zip(s.F.indices[s.F.indptr[k]:s.F.indptr[k + 1]], s.F.data[s.F.indptr[k]:s.F.indptr[k + 1]])) for k in range(s.nseg)]
        Psi = {'wall': {}}; Psi.update({('v', i, j): {} for (i, j) in s.vert if i % 2 == 0 and j % 2 == 0}); ch = True
        while ch:
            ch = False
            for A, B in s.cjoin:
                if (A in Psi) != (B in Psi): Psi[A if B in Psi else B] = {}; ch = True
        def spread(Psi, allow=lambda v: True):
            while True:
                new = {}
                for e, g in enumerate(s.seg):
                    A, B = g['A'], g['B']; sa, sb = g['sgn']
                    if A in Psi and B not in Psi and B not in new and allow(B): new[B] = add({k: v / sb for k, v in Fr[e].items()}, Psi[A], -sa / sb)
                    elif B in Psi and A not in Psi and A not in new and allow(A): new[A] = add({k: v / sa for k, v in Fr[e].items()}, Psi[B], -sb / sa)
                if not new: return
                Psi.update(new)
        roots = set(Psi); spread(Psi); ix = {v: k for k, v in enumerate(s.stars)}; assign = {}; ns = len(s.stars); Sset = [set(map(int, S)) for S in s.S]
        for v in Psi:
            if v in roots: continue
            if v[0] == 'v': assign[v] = ix[(v[1], v[2])]
            else:
                m = {int(g['mid']) for g in s.seg if v in (g['A'], g['B'])}; c = [k for k in range(ns) if m <= Sset[k]]
                if c: assign[v] = c[0]
                else: p.bad.append(f"solid {v[1:]} has no patch that holds all its faces")
        # cut-off weights at the centroid of each unknown's wet support
        ar = np.array([l['area'] for l in s.lf]); cen = np.array([l['cen'] for l in s.lf]); W = {}
        for u in range(n):
            L = list(s.leaves_of[u]); z = ar[L] @ cen[L] / ar[L].sum(); w = {}
            for i in range(int(np.floor(z[0])) - 1, int(np.floor(z[0])) + 3):
                for j in range(int(np.floor(z[1])) - 1, int(np.floor(z[1])) + 3):
                    k = ix.get((i, j))
                    if k is not None and u in Sset[k]: w[k] = max(1 - abs(z[0] - i), 0) * max(1 - abs(z[1] - j), 0)
            t = sum(w.values()); w = {k: v / t for k, v in w.items() if v > 0} if t > 0 else {k: 1 / len(w) for k in w}
            if not w: p.bad.append(f"unknown {u} in no star")
            for k, v in w.items(): W.setdefault(k, {})[u] = v
        two = len(s.x) > 0; Th, thn, XR = [], [], []
        for r, x in enumerate(s.x):
            i0, i1, j0, j1 = x['blk']; f = lambda a, b: max(0., 1 - max(2 * i0 - a, a - 2 * i1 - 2, 2 * j0 - b, b - 2 * j1 - 2, 0) / 2); Th.append({int(u): f(*s.pos[u]) for u in x['S']}); t = {('v', i, j): 1. for (i, j) in s.vert if f(2 * i, 2 * j) == 1.}; t[('b', x.get('body', r))] = 1.; thn.append(t)
        ImP = (sp.eye(n) - p.Pi).tocsr(); p.X = []
        for k in range(ns):
            if not len(s.S[k]): p.X.append(None); continue
            p.X.append(p.part(s.S[k], s.sR[k], W.get(k, {}), {v: P for v, P in Psi.items() if assign.get(v, -1) == k}, Fr))
        if two:
            assert len(s.x) == 1, 'one body patch at most'
            x = s.x[0]; b = ('b', x.get('body', 0)); Pl = {b: {}}; spread(Pl, lambda v: thn[0].get(v, 0.) > 0); XR = p.part(x['S'], x['R'], Th[0], Pl, Fr); R = p.up(XR, x['S']); ImR = (sp.eye(n) - R).tocsr(); p.Pi = (p.Pi @ ImR).tocsr(); ImP = (ImP @ ImR).tocsr()
        p.X = [None if X is None else (X @ ImP).tocsr() for X in p.X] + ([XR] if two else []); p.assign = assign; p.nPsi = len(Psi)
    def up(p, X, S): return sp.csr_matrix((np.ones(len(S)), (S, np.arange(len(S)))), (p.s.n, len(S))) @ X
    def part(p, S, R, w, Pn, Fr):
        """rows S of one part: cut-off, then each face's flux reset to the cut-off potential, then the moments"""
        s = p.s; n = s.n; pos = {int(d): k for k, d in enumerate(S)}; es = [s.segof[int(d)] for d in S if int(d) in s.segof]; T = []
        for e in es:
            t = {}
            for v, g in zip((s.seg[e]['A'], s.seg[e]['B']), s.seg[e]['sgn']):
                if v in Pn: t = add(t, Pn[v], g)
            T.append(add(t, {k: v * w.get(int(k), 0.) for k, v in Fr[e].items()}, -1.))
        cols = np.unique(np.concatenate([np.asarray(S, int)] + [np.fromiter(t.keys(), int) for t in T if t])); jc = {int(c): k for k, c in enumerate(cols)}; X = np.zeros((len(S), len(cols)))
        for d, k in pos.items():
            if w.get(d, 0.): X[k, jc[d]] = w[d]
        for e, t in zip(es, T):
            r = pos[int(s.mid[e])]
            for c, v in t.items(): X[r, jc[int(c)]] += v / s.dg[e]
        s.pay(X, S, R, pos); r, c = np.nonzero(X); return sp.csr_matrix((X[r, c], (r, cols[c])), (len(S), n))
    def check(p, Z):
        """rows of the parts, sum minus v, on kernel fields Z"""
        s = p.s; t = p.Pi @ Z; rw = lambda V: float((abs(s.B @ V) / s.nrm[:, None]).max()); r = rw(t)
        for S, X in zip(s.S, p.X):
            if X is not None: v = np.zeros((s.n, Z.shape[1])); v[S] = X @ Z; r = max(r, rw(v)); t += v
        return r / abs(Z).max(), float(abs(t - Z).max() / abs(Z).max())
    def Kc(p, R, D):
        s = p.s; pos = np.full(s.n, -1); pos[D] = np.arange(len(D)); K = np.zeros((len(D), len(D)))
        for q in R: k = pos[s.lf[q]['dof']]; m = k >= 0; K[np.ix_(k[m], k[m])] += s.lf[q]['Ke'][np.ix_(m, m)]
        return K
    def Dc(p, R, D, Z):
        s = p.s; pos = np.full(s.n, -1); pos[D] = np.arange(len(D)); o = []
        for q in R: k = pos[s.lf[q]['dof']]; m = k >= 0; o.append(s.lf[q]['R'][:, m] @ Z[k[m]])
        return np.concatenate(o)
    def mu(p, X, S, cells, out=None):
        """sup of the part's energy over the energy on the coarse cells, over fields whose rows hold there"""
        s = p.s; R = [q for c in cells for q in s.cl.get(c, [])]; D = s.touch(R); nz = np.unique(X.indices[abs(X.data) > 1e-13 * abs(X.data).max()]) if X.nnz else np.zeros(0, int); leak = np.setdiff1d(nz, D)
        if len(leak): return None
        Z = s.kernel(D, R)
        if 'R' in s.lf[0]:                                                      # square roots of the energies: no digits lost, nothing dropped
            Y = X[:, D] @ Z; o = out if out is not None else sorted({q for u in S for q in s.leaves_of[u]}); G = p.Dc(R, D, Z); H = p.Dc(o, S, Y); Rq = np.linalg.qr(G, 'r'); d = np.sqrt((Rq ** 2).sum(0)); V = sl.solve_triangular(Rq / d, (H / d).T, trans='T', check_finite=False); m = float(np.linalg.norm(V, 2) ** 2); lo = float(np.linalg.svd(Rq / d, compute_uv=False)[-1]); return m, 0., lo > 1e-11, len(D), lo
        Bm = Z.T @ p.Kc(R, D) @ Z; d = 1 / np.sqrt(np.maximum(np.diag(Bm), 1e-300)); Bm = Bm * d[:, None] * d; Y = X[:, D] @ (Z * d); Ko = s.K[S][:, S].toarray() if out is None else p.Kc(out, S); A = Y.T @ (Ko @ Y)
        e, V = np.linalg.eigh(Bm); k = e > 1e-12 * e[-1]; nul = float(abs(V[:, ~k].T @ A @ V[:, ~k]).max()) if (~k).any() else 0.; Vr = V[:, k] / np.sqrt(e[k]); m = float(np.linalg.eigvalsh(Vr.T @ A @ Vr)[-1])
        t = 1.001 * m + 1e-6                                                      # yes / no check of the number by one Cholesky
        try: np.linalg.cholesky(t * Bm - A + 1e-12 * np.trace(A + Bm) * np.eye(len(A))); ok = True
        except np.linalg.LinAlgError: ok = False
        return m, nul, ok, len(D), float(e[0] / e[-1])
    def bound(p):
        s = p.s; cc = s.ccells; load = {c: 0. for c in cc}; st = []; near = lambda c, r=1: [(a, b) for a in range(c[0] - r, c[0] + r + 1) for b in range(c[1] - r, c[1] + r + 1) if (a, b) in load]
        def put(X, S, cells, out, tag):
            c = [q for q in cells if q in load]; m = p.mu(X, S, c, out); g = 0
            while (m is None or not m[2]) and g < 3:                             # depends on more cells, or the energy there is not resolved: a larger neighbourhood, an equally valid bound
                g += 1; c = sorted({q for z in c for q in near(z)}); m = p.mu(X, S, c, out) or m
            if m is None: p.bad.append(f"part {tag}: depends on far cells"); return None
            return m, c, g
        for c in cc:
            R = s.cl[c]; S = s.touch(R); X = p.Pi[S]; a = put(X, S, [c], R, ('coarse', c)); b = put(X, S, near(c), R, ('coarse', c)); o = [z for z in (a, b) if z and z[0][1] < 1e-6 and z[0][2]] or [z for z in (a, b) if z]; 
            if not o: p.bad.append(f"coarse {c}: no bound"); continue
            z = min(o, key=lambda z: z[0][0] * len(z[1])); st.append((('coarse', *c), *z))
            for q in z[1]: load[q] += z[0][0]
        rc = sorted({(i // 2, j // 2) for x in s.x for (i, j) in x['cells']})
        for k, X in enumerate(p.X):
            if X is None or not X.nnz: continue
            if k < len(s.stars): i, j = s.stars[k]; c = sorted({((i + a) // 2, (j + b) // 2) for a in (-1, 0) for b in (-1, 0)}); tag = ('star', i, j)
            else: c = rc; tag = ('body', k - len(s.stars))
            if rc and set(c) & set(rc): c = sorted(set(c) | set(rc))
            z = put(X, s.S[k], c, None, tag)
            if z is None: continue
            st.append((tag, *z))
            for q in z[1]: load[q] += z[0][0]
        p.st = st; p.load = load; p.C0 = max(load.values()); p.cw = max(load, key=load.get); p.top = 4 + 1 + len(s.x); p.nul = max(z[1][1] for z in st); p.lomin = min(z[1][4] for z in st); p.ncert = sum(not z[1][2] for z in st); p.grown = sum(z[3] > 0 for z in st); return p.C0
