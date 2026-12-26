"""Helper that also corrects along copies of gradients of smooth scalars, on every level; with a body vector and a film-scalar family."""
import numpy as np, scipy.sparse as sp, itertools, sys, json, time, resource
import sm, ml

def step5(R, X):
    """1 on the plate, 0 on the outer wall, slope and curvature zero on both; and the C1 step of the set"""
    D, B = R.dist(X); t = sm.jinv(B); u = sm.jadd(*[sm.jinv(q) for q in D]); h = sm.jmul(t, sm.jinv(sm.jadd(t, u))); v = h[0]
    return sm.jfun(h, v**3 * (10 - 15 * v + 6 * v * v), 30 * v**2 * (1 - v)**2, 60 * v * (1 - v) * (1 - 2 * v)), h

def ring(c, q): return range(int(np.floor(c)) - q, int(np.floor(c)) + 1)

def copies(R, F, ix, m, q, film, loc=1, qf=5):
    """best fits in the set (without its wall weight) of 3 s grad W + W grad s, s = splines of degree q; of the body vector; of the film family"""
    d, nb = R.d, F.nb; npol = len(F.P); n = len(ix) * nb; SQ = {}; FQ = {}; M = {}; Bm = {}; glob = F.kind != 'F'; Mg = [dict() for _ in range(d)]; CM = {}; CB = {}; bod = R.plate is not None
    for X, w, c in sm.boxes(R, 'F' if F.kind == 'F' else 'K', m):
        N = len(X); W = R.W(X); C, E = F.eval(X, c); tg = []; ids = []
        S = list(itertools.product(*[ring(c[k], q) for k in range(d)])); tab = {(k, i): sm.bsp(X[:, k] - i - (q + 1) / 2, q) for k in range(d) for i in ring(c[k], q)}
        v, g, _ = ml.tens([[tab[k, s[k]] for k in range(d)] for s in S], N, d)
        T = 3 * v[..., None] * W[1] + W[0][:, None] * g; ids = [SQ.setdefault(s, len(SQ)) for s in S]
        if bod:
            H5, h = step5(R, X); T5 = H5[1] / W[0][:, None]**2; T = np.concatenate([T, T5[None]]); ids.append(-1)
            if film:
                Hs = R.H(X); tab = {(k, i): sm.bsp(X[:, k] - i - (qf + 1) / 2, qf) for k in range(d - 1) for i in ring(c[k], qf)}
                S1 = list(itertools.product(*[ring(c[k], qf) for k in range(d - 1)])); v, g, _ = ml.tens([[tab[k, s[k]] for k in range(d - 1)] for s in S1], N, d - 1)
                gg = np.zeros((len(S1), N, d)); gg[..., :-1] = g; T = np.concatenate([T, v[..., None] * T5 - ((Hs[0] - H5[0]) / W[0]**2)[:, None] * gg]); ids += [-2 - FQ.setdefault(s, len(FQ)) for s in S1]
        if not glob:
            for a, cc in enumerate(C):
                cc = tuple(cc); P = np.stack([np.prod((X - np.array(cc))**np.array(e), 1) for e in F.P]); M[cc] = M.get(cc, 0) + (P * w) @ P.T; mt = np.einsum('aN,N,qNk->qak', P, w, T); t = Bm.setdefault(cc, {})
                for i, z in zip(ids, mt): t[i] = t.get(i, 0) + z
        elif loc:
            z = tuple(int(np.floor(x)) for x in c); P = E[0][0][:, 0]; CM[z] = CM.get(z, 0) + (P * w) @ P.T; CB[z] = CB.get(z, 0) + np.einsum('aN,N,qNk->akq', P, w, T, optimize=True)
        else:
            for k in range(d):
                P = E[k][0][:, 0]; mm = (P * w) @ P.T; mt = np.einsum('aN,N,qN->aq', P, w, T[..., k])
                for a, ca in enumerate(C):
                    i = ix[tuple(ca)]
                    for b, cb in enumerate(C): z = (i, ix[tuple(cb)]); Mg[k][z] = Mg[k].get(z, 0) + mm[a, b]
                    t = Bm.setdefault((k, i), {})
                    for j, z in zip(ids, mt[a]): t[j] = t.get(j, 0) + z
    nq = len(SQ); nf = len(FQ); col = lambda i: i if i >= 0 else (nq if i == -1 else nq + 1 + (-2 - i)); I, J, V = [], [], []
    if not glob:
        for cc, t in Bm.items():
            Mi = np.linalg.pinv(M[cc], rcond=1e-12)
            for i, z in t.items():
                co = Mi @ z
                for a in range(npol):
                    for k in range(d): I.append(ix[cc] * nb + k * npol + a); J.append(col(i)); V.append(co[a, k])
        T = sp.csr_matrix((V, (I, J)), shape=(n, nq + 1 + nf))
    elif loc:  # each coefficient from a fit on the wet part of its own spline's support
        p = F.p; off = list(itertools.product(range(-p, 1), repeat=d)); win = list(itertools.product(range(-p, p + 1), repeat=d)); wi = {o: i for i, o in enumerate(win)}; me = wi[(0,) * d]
        so = list(itertools.product(range(-q, 1), repeat=d)); sw_ = list(itertools.product(range(-q, p + 1), repeat=d)); si = {o: i for i, o in enumerate(sw_)}
        fo = list(itertools.product(range(-qf, 1), repeat=d - 1)) if nf else []; fw_ = list(itertools.product(range(-qf, p + 1), repeat=d - 1)) if nf else []; fi = {o: i for i, o in enumerate(fw_)}; ns = len(sw_); ne = ns + (1 if bod else 0) + len(fw_)
        pre = {z: (np.array([wi[tuple(np.add(z, o))] for o in off]), np.array([si[tuple(np.add(z, o))] for o in so] + ([ns] if bod else []) + [ns + 1 + fi[tuple(np.add(z[:-1], o))] for o in fo])) for z in itertools.product(range(p + 1), repeat=d)}
        for c, i in ix.items():
            if c[0] == 'p': continue
            A = np.zeros((len(win),) * 2); B = np.zeros((len(win), d, ne))
            for z, (jj, cc) in pre.items():
                zc = tuple(np.add(c, z))
                if zc in CM: A[np.ix_(jj, jj)] += CM[zc]; B[jj[:, None, None], np.arange(d)[None, :, None], cc] += CB[zc]
            if A[me, me] <= 0: continue
            al = np.nonzero(np.diag(A) > 0)[0]; A = A[np.ix_(al, al)]; sc_ = 1 / np.sqrt(np.diag(A)); m_ = np.nonzero(al == me)[0][0]; e, U = np.linalg.eigh(A * sc_[:, None] * sc_); r = e > 1e-11 * e[-1]
            y = np.einsum('a,akq->qk', sc_[m_] * ((U[m_, r] / e[r]) @ U[:, r].T) * sc_, B[al])
            js = [SQ.get(tuple(np.add(c, o)), -1) for o in sw_] + ([nq] if bod else []) + [(nq + 1 + FQ[t] if (t := tuple(np.add(c[:-1], o))) in FQ else -1) for o in fw_]; js = np.array(js); ok = (js >= 0) & (abs(y).max(1) > 0)
            for k in range(d): I.extend([i * nb + k] * ok.sum()); J.extend(js[ok]); V.extend(y[ok, k])
        T = sp.csr_matrix((V, (I, J)), shape=(n, nq + 1 + nf))
    else:
        nn = len(ix); out = np.zeros((n, nq + 1 + nf))
        for k in range(d):
            A = np.zeros((nn, nn)); B = np.zeros((nn, nq + 1 + nf))
            for (i, j), z in Mg[k].items(): A[i, j] = z
            for (kk, i), t in Bm.items():
                if kk == k:
                    for j, z in t.items(): B[i, col(j)] = z
            dg = np.diag(A); s = np.where(dg > 0, 1 / np.sqrt(np.where(dg > 0, dg, 1)), 0); e, U = np.linalg.eigh(A * s[:, None] * s); r = e > 1e-13 * e[-1]
            out[ix_rows(nn, nb, k)] = s[:, None] * ((U[:, r] / e[r]) @ (U[:, r].T @ (s[:, None] * B)))
        T = sp.csr_matrix(out)
    return T, SQ, FQ

def ix_rows(nn, nb, k): return np.arange(nn) * nb + k

def film_minus(R, F, ix, T, FQ, nq, q):
    """film family: subtract the copy from the film scalar's own coefficients (fit of the spline by the film set)"""
    d, nb = R.d, F.nb; PP = sm.polys(d - 1, F.p + 1); G, wg = np.polynomial.legendre.leggauss(10); t = np.concatenate([-.75 + .25 * j + .125 + .125 * G for j in range(6)]); w = np.tile(wg, 6)
    Y = np.stack(np.meshgrid(*[t] * (d - 1), indexing='ij'), -1).reshape(-1, d - 1); ww = w
    for _ in range(d - 2): ww = np.multiply.outer(ww, w)
    ww = ww.ravel(); P = np.stack([np.prod(Y**np.array(e), 1) for e in PP]); Mi = np.linalg.inv((P * ww) @ P.T) @ (P * ww); T = -T.tolil(); T[:, :nq + 1] = -T[:, :nq + 1]
    if F.kind != 'F':  # least squares in the film's own splines, one direction at a time
        ax = [sorted({c[k + 1] for c in ix if c[0] == 'p'}) for k in range(d - 1)]; M1 = []
        for k in range(d - 1):
            a = ax[k]; lo, hi = R.o[k], R.o[k] + R.n; br = np.unique(np.r_[lo, hi, np.arange(np.ceil(lo), np.floor(hi) + 1)]); x = np.concatenate([l + (h - l) * (G + 1) / 2 for l, h in zip(br[:-1], br[1:])]); wx = np.concatenate([(h - l) / 2 * wg for l, h in zip(br[:-1], br[1:])])
            P = np.stack([sm.bsp(x - i - (F.p + 1) / 2, F.p)[0] for i in a]) * np.sqrt(wx); sj = sorted({s[k] for s in FQ}); Q = np.stack([sm.bsp(x - i - (q + 1) / 2, q)[0] for i in sj]) * np.sqrt(wx)
            nm = np.linalg.norm(P, axis=1); M1.append((a, sj, np.linalg.lstsq((P / nm[:, None]).T, Q.T, rcond=1e-13)[0] / nm[:, None]))
        for c in ix:
            if c[0] == 'p':
                for s, j in FQ.items(): T[ix[c] * nb, nq + 1 + j] = np.prod([M1[k][2][M1[k][0].index(c[k + 1]), M1[k][1].index(s[k])] for k in range(d - 1)])
        return T.tocsr()
    for c in ix:
        if c[0] != 'p': continue
        for s, j in FQ.items():
            if any(not (s[k] - .75 < c[k + 1] < s[k] + q + 1.75) for k in range(d - 1)): continue
            v = np.ones(len(Y))
            for k in range(d - 1): v = v * sm.bsp(Y[:, k] + c[k + 1] - s[k] - (q + 1) / 2, q)[0]
            T[ix[c] * nb + np.arange(len(PP)), nq + 1 + j] = Mi @ v
    return T.tocsr()

def refine(S, q, H):
    """coarse splines written in the fine ones; keys are lattice tuples"""
    d = len(next(iter(S))); ax = [list(range(min(s[k] for s in S), max(s[k] for s in S) + 1)) for k in range(d)]; T = [ml.T1S(H, q, a) for a in ax]; M = T[0][0]
    for t in T[1:]: M = sp.kron(M, t[0], 'csr')
    sh = [len(a) for a in ax]; fr = np.empty(len(S), int)
    for s, i in S.items(): fr[i] = np.ravel_multi_index([s[k] - ax[k][0] for k in range(d)], sh)
    M = M.tocsr()[fr].tocsc(); C = list(itertools.product(*[t[1] for t in T])); k = np.nonzero(np.diff(M.indptr))[0]; return M[:, k].tocsr(), [C[i] for i in k]

class FLevel:
    """patch solves from the factor (nothing is lost to rounding by forming products)"""
    def __init__(s, RT, G, cols, w=2, whole=False, cut=1e-8, extra=()):
        s.G = G.tocsr(); s.n = G.shape[1]; cell = {c: i for i, c in enumerate(cols)}; d = len(cols[0]) if cols else 0; ex = list(extra)
        if whole or not cols: P = [np.arange(s.n)]
        else:
            P = [np.array([cell[c] for c in (tuple(np.add(o, a)) for a in itertools.product(range(w), repeat=d)) if c in cell]) for o in sorted({tuple(np.subtract(c, a)) for c in cols for a in itertools.product(range(w), repeat=d)})]
        if ex: P.append(np.array(ex))
        m = max(map(len, P)); s.idx = np.full((len(P), m), s.n); s.inv = np.zeros((len(P), m, m)); s.work = sum(len(p)**2 for p in P); RT = RT.tocsc()
        for j, p in enumerate(P):
            A = RT[:, p]; A = A[np.unique(A.indices)].toarray()
            if not A.size: continue
            f = sm.factor(A, cut); s.idx[j, :len(p)] = p; s.inv[j, :len(p), :len(p)] = f @ f.T
        s.fl = s.idx.ravel()
    def __call__(s, r):
        g = np.r_[s.G.T @ r, 0.]; z = (s.inv @ g[s.idx][:, :, None])[:, :, 0]; return s.G @ np.bincount(s.fl, z.ravel(), s.n + 1)[:-1]

class SLevel(FLevel):
    """the same from the scalar matrix summed box by box from factors"""
    def __init__(s, S, P_, G, cols, w=2, whole=False, cut=1e-12):
        s.G = G.tocsr(); s.n = G.shape[1]; S = np.asarray(P_.T @ (P_.T @ S).T); cell = {c: i for i, c in enumerate(cols)}; d = len(cols[0]) if cols else 0
        if whole or not cols: P = [np.arange(s.n)]
        else: P = [np.array([cell[c] for c in (tuple(np.add(o, a)) for a in itertools.product(range(w), repeat=d)) if c in cell]) for o in sorted({tuple(np.subtract(c, a)) for c in cols for a in itertools.product(range(w), repeat=d)})]
        m = max(map(len, P)); s.idx = np.full((len(P), m), s.n); s.inv = np.zeros((len(P), m, m)); s.work = sum(len(p)**2 for p in P); dg = np.diag(S); sc = np.where(dg > 0, 1 / np.sqrt(np.where(dg > 0, dg, 1)), 0)
        for j, p in enumerate(P):
            e, V = np.linalg.eigh(S[np.ix_(p, p)] * sc[p][:, None] * sc[p]); r = e > cut * max(e[-1], 1e-300); V = V[:, r] * sc[p][:, None]; s.idx[j, :len(p)] = p; s.inv[j, :len(p), :len(p)] = (V / e[r]) @ V.T
        s.fl = s.idx.ravel()

def scalar_matrix(fac, ix, nb, T):
    S = np.zeros((T.shape[1],) * 2)
    for C, A in fac:
        id_ = np.concatenate([ix[tuple(c)] * nb + np.arange(nb) for c in C]); t = T[id_]; j = np.unique(t.indices)
        if len(j): Q = A @ t[:, j].toarray(); S[np.ix_(j, j)] += Q.T @ Q
    return S

class Op:
    def __init__(s, R): s.R = R; s.Rt = R.T.tocsr()
    def __matmul__(s, x): return s.Rt @ (s.R @ x)

def run(d=2, n=8, kind='F', p=2, m=0, o=.137, wall='harm', in_=0, arms='none,s5', plate=None, gap=0., film=0, w=2, ws=2, whole=600, cut=1e-8, nl=5, vlev='iso', fw=2, qf=3, loc=1, ang=0., drop=0., align=1):
    t = time.time(); m = m or 5
    if in_: wall, o = 'none', 0.
    if gap and align: r = lambda x: float(round(x)); plate = ([r(.3 * n) + .2] * (d - 1) + [gap], [r(.7 * n) + .3] * (d - 1) + [gap + max(1., r(.15 * n))])
    elif gap: plate = ([.3 * n] * (d - 1) + [gap], [.7 * n] * (d - 1) + [gap + .15 * n])
    R = sm.Room(d, n, o, plate, wall, ang); F = ml.Fun(d, kind, p, n, in_); fac = []; K, f, ix = ml.assemble(R, F, m, film, fac); K = K.tocsr(); nb = F.nb; dg = K.diagonal()
    if drop:  # diagnosis only, it changes the set: functions with little in the room are left out
        kp = (dg > drop * np.median(dg[dg > 0])) * 1.; Z = sp.diags(kp); K = (Z @ K @ Z).tocsr(); f = f * kp[:, None]; dg = K.diagonal()
        fac = [(C, A * kp[np.concatenate([ix[tuple(c)] * nb + np.arange(nb) for c in C])]) for C, A in fac]
    I, J, V = [], [], []; k = 0
    for C, A in (fac if d == 2 else []):
        id_ = np.concatenate([ix[tuple(c)] * nb + np.arange(nb) for c in C]); r, c = np.indices(A.shape); I.append((r + k).ravel()); J.append(id_[c].ravel()); V.append(A.ravel()); k += A.shape[0]
    if d == 2: Rm = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(k, K.shape[0])); Rm.eliminate_zeros(); fac = None
    A = Op(Rm) if d == 2 else K
    cols0 = [c for c in ix for _ in range(nb)]; out = []
    ft = None
    if film == 2: zl = R.plate[0][d - 1]; ft = (lambda c, H=1.: (c[-1] - .75) * H < zl and (c[-1] + 1.75) * H > R.o[-1]) if kind == 'F' else (lambda c, H=1.: c[-1] * H < zl and (c[-1] + p + 2) * H > R.o[-1])
    Lv = []
    if vlev != 'none':
        sch = ml.levels(vlev + str(d), n, 2)
        for Hs in sch:
            if set(Hs) == {1}: Lv.append(ml.Level(K, None, cols0, w=w, film=ft))
            else:
                G, co = ml.transfer(F, ix, Hs, Hs[0] if film else None)
                if co: Lv.append(ml.Level(K, G, co, whole=Hs == sch[-1], w=w, film=(lambda c, H=Hs[-1]: ft(c, H)) if ft else None))
    nnz = int((abs(K.data) > 0).sum()); base = dict(d=d, rule='top', align=align, ang=ang, drop=drop, n=n, kind=kind, p=p, o=o, gap=gap, film=film, ws=ws, fw=fw, qf=qf, loc=loc, cut=cut, vlev=vlev, dof=int((dg > 0).sum()), nnz=nnz, ta=round(time.time() - t, 1)); cc = {}
    for a in arms.split(','):
        L = list(Lv); add = 0
        if a[0] == 's':  # s5 scalars of degree 5 on all levels, b body vector, f film family, x whole solve on the finest scalars, 1 one level only
            q = int(a[1])
            if q not in cc:
                T, SQ, FQ = copies(R, F, ix, m, q, film, loc, qf)
                if film: T = film_minus(R, F, ix, T, FQ, len(SQ), qf)
                if drop: T = (Z @ T).tocsr()
                cc[q] = T, SQ, FQ, (Rm @ T if d == 2 else scalar_matrix(fac, ix, nb, T))
            T, SQ, FQ, RT = cc[q]; nq = len(SQ); H = [1]
            while n / H[-1] > 2.01 and '1' not in a[2:]: H.append(2 * H[-1])
            if d == 3:
                e_ = lambda j: sp.csr_matrix((np.ones(len(j)), (j, np.arange(len(j)))), shape=(T.shape[1], len(j)))
                if 'x' in a: z = np.r_[np.arange(nq + ('b' in a)), np.arange(nq + 1, T.shape[1] if 'f' in a else nq + 1)]; L.append(SLevel(RT, e_(z), T[:, z], []))
                else:
                    for h in H: P, co = refine(SQ, q, h); P = e_(np.arange(nq)) @ P; L.append(SLevel(RT, P, T @ P, co, w=ws, whole=P.shape[1] <= whole and h == H[-1]))
                    if 'b' in a: P = e_(np.array([nq])); L.append(SLevel(RT, P, T @ P, []))
                    if 'f' in a:
                        for h in H: P, co = refine(FQ, qf, h); P = e_(np.arange(nq + 1, T.shape[1])) @ P; L.append(SLevel(RT, P, T @ P, co, w=fw, whole=h == H[-1]))
            elif 'x' in a:
                z = list(range(nq + ('b' in a))) + (list(range(nq + 1, T.shape[1])) if 'f' in a else []); L.append(FLevel(RT[:, z], T[:, z], [], cut=cut))
            else:
                for h in H:
                    P, co = refine(SQ, q, h); L.append(FLevel(RT[:, :nq] @ P, T[:, :nq] @ P, co, w=ws, whole=P.shape[1] <= whole // 4 and h == H[-1], cut=cut))
                if 'b' in a: L.append(FLevel(RT[:, [nq]], T[:, [nq]], [], cut=cut))
                if 'f' in a:
                    for h in H: P, co = refine(FQ, qf, h); L.append(FLevel(RT[:, nq + 1:] @ P, T[:, nq + 1:] @ P, co, w=fw, whole=h == H[-1], cut=cut))
            add = sum(l.work + 2 * l.G.nnz for l in L[len(Lv):])
        r = [ml.cg(A, f[:, j], L) for j in range(nl)]
        out.append(dict(base, arm=a, steps=max(x[0] for x in r), each=[x[0] for x in r], lo=min(x[1] for x in r), hi=max(x[2] for x in r), its=max(x[3] for x in r), E=r[0][4], store=round((sum(l.work + (2 * l.G.nnz if l.G is not None else 0) for l in Lv)) / nnz, 2), add=round(add / nnz, 2), t=round(time.time() - t, 1), gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)))
        print(json.dumps(out[-1]), flush=True); open('sc.jsonl', 'a').write(json.dumps(out[-1]) + '\n')

if __name__ == '__main__':
    a = dict(s.split('=') for s in sys.argv[1:]); ns = [int(v) for v in a.pop('n').split(',')]; kw = {}
    for k, v in a.items():
        try: kw[k] = json.loads(v)
        except Exception: kw[k] = v
    for n in ns: run(n=n, **kw)
