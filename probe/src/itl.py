"""2-D lower side solved by steps instead of a factor: conjugate gradients with one symmetric multiplicative multilevel sweep a step (patches: all functions whose cells lie in the cells of one function;
levels: the same tree cut off at each depth; coarsest level solved directly).  python itl.py OUT KIND PAR GAP POSESEED [MODE]
MODE all | noleaf (finest level's sweep left out, control) | one (finest level and coarsest only, control)"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, numba as nb
import go, set4, bnd, bndf, space as Sp
go.run.case = set4.case; CAP = {}
def grab(EL, n, B, xy, pin, reg): CAP.update(EL=[(D.copy(), R.copy()) for D, R in EL], n=n, B=B.copy()); Z, i = bnd.qsolve(EL, n, B, xy, pin, reg); CAP['Z'] = Z; return Z, i
bndf.qsolve = grab; old = bndf.fit
def fit(tr, g, c0): r = old(tr, g, c0); CAP['tree'] = r[0]; return r
bndf.fit = fit
SU = [np.array([Sp.SUBD[2 * h + a] for a in range(3)]) for h in (0, 1)]                          # numbers of a parent's row on its half h
def prolong(tc, tf):
    """coefficients on tf of every function of tc; read leaf by leaf, checked on every leaf"""
    arm = Sp.ARM; Sp.ARM = 'B0'; lf = np.flatnonzero(tf.leaf); lc = np.flatnonzero(tc.leaf); Df, Ef = Sp.leafmaps(tf, lf); Dc, Ec = Sp.leafmaps(tc, lc); Sp.ARM = arm; at = {(int(tc.lev[c]), int(tc.ij[c, 0]), int(tc.ij[c, 1])): i for i, c in enumerate(lc)}; row = {}; loc = []
    for q, c in enumerate(lf):
        k, (a, b) = int(tf.lev[c]), (int(tf.ij[c, 0]), int(tf.ij[c, 1])); i = at.get((k, a, b)); e = None
        if i is not None: e = Ec[i]
        else: i = at[(k - 1, a >> 1, b >> 1)]; e = np.kron(SU[a & 1], SU[b & 1]) @ Ec[i]
        loc.append((Dc[i], e)); V = np.linalg.pinv(Ef[q]); ok = np.abs(V @ Ef[q] - np.eye(len(Df[q]))).max(1) < 1e-10
        for z, d in enumerate(Df[q]):
            if ok[z] and d not in row: v = V[z] @ e; m = abs(v) > 1e-12; row[d] = (Dc[i][m], v[m])
    assert len(row) == len(np.unique(np.concatenate(Df))), 'a function not read'
    I = np.concatenate([np.full(len(v[0]), d) for d, v in row.items()]); J = np.concatenate([v[0] for v in row.values()]); W = np.concatenate([v[1] for v in row.values()]); P = sp.csr_matrix((W, (I, J)), (tf.n, tc.n))
    bad = max(abs(Ef[q] @ P[Df[q]].toarray() - np.asarray(sp.csr_matrix((loc[q][1].ravel(), (np.repeat(np.arange(9), len(loc[q][0])), np.tile(loc[q][0], 9))), (9, tc.n)).todense())).max() for q in range(0, len(lf), max(1, len(lf) // 60))); return P, bad
@nb.njit(cache=True)
def sweep(ip, ix, v, pp, pd, mp, mi, x, b, rev):
    n = len(pp) - 1; m = x.shape[1]; r = np.empty((400, m))
    for q0 in range(n):
        q = n - 1 - q0 if rev else q0; a, e = pp[q], pp[q + 1]; k = e - a
        for i in range(k):
            d = pd[a + i]
            for c in range(m): r[i, c] = b[d, c]
            for t in range(ip[d], ip[d + 1]):
                for c in range(m): r[i, c] -= v[t] * x[ix[t], c]
        for i in range(k):
            for c in range(m):
                s = 0.
                for j in range(k): s += mi[mp[q] + i * k + j] * r[j, c]
                x[pd[a + i], c] += s
def patches(tr, K, two):
    arm = Sp.ARM; Sp.ARM = 'B0'; lf = np.flatnonzero(tr.leaf); D, _ = Sp.leafmaps(tr, lf); Sp.ARM = arm; nn = tr.n; al = K.diagonal() > 0; el = [[] for _ in range(nn)]
    for q, d in enumerate(D):
        for i in d: el[i].append(q)
    S = [frozenset(e) for e in el]; done = set(); P = []
    for i in sorted(range(nn), key=lambda i: -len(S[i])):
        if not S[i] or S[i] in done: continue
        c = np.unique(np.concatenate([D[q] for q in S[i]])); c = [j for j in c if S[j] <= S[i]]
        if any(S[i] < S[j] for j in np.unique(np.concatenate([D[q] for q in S[i]]))): continue
        done.add(S[i]); p = np.array([j for j in c if al[j]] + [j + nn for j in c if al[j + nn]], int)
        if len(p): P.append(p)
    inv = []; Kc = K.tocsr()
    for p in P: A = Kc[p][:, p].toarray(); s = 1 / np.sqrt(np.diag(A)); w, V = np.linalg.eigh(s[:, None] * A * s); g = w > 1e-13 * w[-1]; inv.append(((V[:, g] / w[g]) @ V[:, g].T * s[:, None] * s).ravel())
    pp = np.r_[0, np.cumsum([len(p) for p in P])]; mp = np.r_[0, np.cumsum([len(p)**2 for p in P])]; return pp, np.concatenate(P), mp, np.concatenate(inv)
def widen(P, tc, tf, c0):
    """both fields, and the force columns: a coarse level's column is one coarse leaf wide (below the centre), written as the finest one plus lattice functions; keep: the finest column on every level"""
    py = np.zeros(tf.n); nr = len(c0); X = []
    for k in range(tf.K + 1): d = tf.node[tf.off[k]:tf.off[k + 1]]; m = d >= 0; py[d[m]] = tf.nxy[k][tf.nid[k][m], 1]
    E = P @ bndf.steps(tc, c0) - bndf.steps(tf, c0); E[py[:, None] >= c0[None, :, 1]] = 0; E = sp.csr_matrix(E * (0 if KEEP else 1)); Z = sp.csr_matrix((tf.n, nr)); L = lambda A, B: sp.hstack([A, B]).tocsc()[:, np.arange(2 * nr).reshape(2, nr).T.ravel()]
    return sp.bmat([[P, None, L(E, Z)], [None, P, L(Z, E)], [None, None, sp.eye(2 * nr)]]).tocsr()
KEEP = len(sys.argv) > 6 and sys.argv[6] == 'keep'
def main():
    out, kind, par, gap, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]); mode = sys.argv[6] if len(sys.argv) > 6 else 'all'; r = np.random.default_rng(seed); t0 = time.time()
    if kind == 'disc': j = dict(kind='mix', par=dict(b=[('d', 0., par + gap, par)]), kw={})
    if kind == 'flat': j = dict(kind='mix', par=dict(b=[('s', 0., 1 + gap, par, 1., 0.)]), kw={})
    if kind == 'box': j = dict(kind='mix', par=dict(b=[('r', 0., 1 + gap, par, 1., 0.)]), kw=dict(K_max=7))
    if kind == 'thread': j = dict(kind='mix', par=dict(b=[('d', 0.3, 6., gap)]), kw={})
    j['pose'] = [r.random(), r.random(), r.random() * 6.28]; s, g = go.scene(j); c0 = np.array([s.body[b]['c'] for b in s.rigid]); RL, info, _ = bndf.lower(s, g); tr = CAP['tree']; n, B = CAP['n'], CAP['B']; EL = CAP['EL']; nn = tr.n; ex = n - 2 * nn
    I = np.concatenate([np.repeat(d, len(d)) for d, _ in EL]); J = np.concatenate([np.tile(d, len(d)) for d, _ in EL]); K = sp.csr_matrix((np.concatenate([(R.T @ R).ravel() for _, R in EL]), (I, J)), (n, n)); Ks = [K]; Ps = []; T = [tr]; bad = 0
    for k in range(tr.K - 1, -1, -1):
        t = Sp.Tree([tr.ij[tr.off[i]:tr.off[i + 1]] for i in range(k + 1)], tr.h); P, b = prolong(t, T[-1]); bad = max(bad, b); Ps.append(widen(P, t, T[-1], c0)); P = Ps[-1]; Ks.append((P.T @ Ks[-1] @ P).tocsr()); T.append(t)
    d = Ks[-1].diagonal(); ok = d > 1e-14 * d.max(); t = T[-1]; py = np.zeros(t.n); q = t.node[:t.off[1]]; m = q >= 0; py[q[m]] = t.nxy[0][t.nid[0][m], 1]; h = np.flatnonzero(ok[:t.n] & ok[t.n:2 * t.n])
    ok[[h[np.argmin(py[h])], h[np.argmax(py[h])], t.n + h[0]]] = False; al = np.flatnonzero(ok); q = 1 / np.sqrt(d[al]);  C = sl.splu((sp.diags(q) @ Ks[-1][al][:, al] @ sp.diags(q) + 1e-16 * sp.eye(len(al))).tocsc()); PA = [patches(t, A, 2) for t, A in zip(T[:-1], Ks[:-1])]
    def cyc(b, l=0):
        x = np.zeros_like(b)
        if l == len(T) - 1: x[al] = q[:, None] * C.solve(q[:, None] * b[al]); return x
        A = Ks[l]; do = not (mode == 'noleaf' and l == 0) and not (mode == 'one' and l > 0)
        if do: sweep(A.indptr, A.indices, A.data, *PA[l], x, b, False)
        x = x + Ps[l] @ cyc(Ps[l].T @ (b - A @ x), l + 1)
        if do: sweep(A.indptr, A.indices, A.data, *PA[l], x, b, True)
        return x
    full = 2 * np.array(info['area']); nr = len(full); add = np.zeros(3 * nr); add[2::3] = full; Li = np.diag(RL)
    def low(Z): A = Z.T @ (K @ Z); W = Z.T @ B; A = .5 * (A + A.T); e = 1 / np.sqrt(np.maximum(np.diag(A), 1e-300)); X = e[:, None] * np.linalg.lstsq(e[:, None] * A * e, e[:, None] * W, rcond=1e-13)[0]; return np.diag(W.T @ X) + add
    x = np.zeros_like(B); R = B.copy(); z = cyc(R); p = z.copy(); rz = (R * z).sum(0); E0 = rz.copy(); H = [low(z).tolist()]; res = [1.]
    for it in range(80):
        Kp = K @ p; a = rz / (p * Kp).sum(0); x += a * p; R -= a * Kp; H.append(low(x).tolist()); z = cyc(R); r2 = (R * z).sum(0); res.append(float(np.sqrt(abs(r2 / E0)).max()))
        if res[-1] < 1e-9: break
        p = z + r2 / rz * p; rz = r2
    H = np.array(H[1:]); e = np.abs(1 - H / Li).max(1); st = {str(t): (int(np.argmax(e < t)) + 1 if (e < t).any() else None) for t in (.1, .01, 1e-3, 1e-6)}; st['res1e-8'] = next((i for i, v in enumerate(res) if v < 1e-8), None)
    o = dict(kind=kind, par=par, gap=gap, seed=seed, mode=mode, levels=tr.K, leaves=info['leaves'], unknowns=info['unknowns'], fac=info['fac'], nnz=int(K.nnz), patch_numbers=int(sum(len(p[3]) for p in PA)), nest=float(bad), steps=st, over=float((H / Li - 1).max()), L=Li.tolist(), hist=e.tolist()[:80], res=res, wall=round(time.time() - t0, 1)); open(out, 'a').write(json.dumps(o) + '\n'); print({k: v for k, v in o.items() if k not in ('hist', 'res')}, flush=True)
main()
