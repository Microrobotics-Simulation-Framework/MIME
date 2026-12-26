"""sco.py: one scene, one phase a process.
  sco.py tc|tc5|day SCENE [plant=K]   build the form at the scene, solve the scorer's loads, keep the answers and the counts in tmp/
  sco.py judge SCENE                  a direct solve of the same stored system in two ways of its own, compare, write one line to out.jsonl
  sco.py all SCENE..                  every phase of each scene
Loads: 0 white in energy; 1 white on the smallest leaves; 2 a smooth push; 3 the thin leaves pushed as a whole; 4 the slowest direction the form itself has (Lanczos from 0), as a force."""
import sys, os, json, time, resource, subprocess, traceback, hashlib, numpy as np, scipy.sparse as sp
import tsc, plan
LD = np.longdouble
nr = lambda x: np.linalg.norm(x, axis=0)
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def loads(Y, A):
    r = np.random.default_rng(991); vol = np.array([l.vol / l.h**3 for l in Y.leaves]); off = np.cumsum([0] + [len(D) for D in Y.D]); q = np.argsort(vol)[:6]; F = np.zeros((A.shape[1], 4)); g = r.standard_normal((A.shape[0], 1)); F[:, :1] = A.T @ g; v = np.zeros_like(g)
    for c in q: v[off[c]:off[c + 1]] = r.standard_normal((off[c + 1] - off[c], 1))
    F[:, 1:2] = A.T @ v; X, Z = np.zeros((Y.n, 1)), np.zeros((Y.n, 1)); th = set(np.flatnonzero(vol < 1e-2).tolist() or q.tolist()); w = r.uniform(0, 6, 3); d = r.standard_normal(3)
    for j, G in enumerate(Y.sp.g):
        s = slice(3 * Y.sp.off[j], 3 * Y.sp.off[j + 1]); c = np.mean([Y.leaves[i].x0 for i in G.supp], 0); X[s, 0] = np.tile([np.sin(.7 * c[1] + w[0]), np.cos(.4 * c[2] + w[1]), np.sin(.5 * c[0] + w[2])], G.n)
        if th & G.supp: Z[s, 0] = np.tile(d, G.n)
    F[:, 2:3] = A.T @ (A @ X); F[:, 3:4] = A.T @ (A @ Z); return F, vol


def lanczos(s, f, m=45):
    """ends of (patches + coarse) x energy on the fields that meet the rows, from load f; full reorthogonalisation in the energy; own coefficients"""
    x = s.back(s.M(s.rest(f))); V, KV, T = [], [], np.zeros((m, m)); x = x / nr(s.R @ x)
    for j in range(m):
        kx = s.rest(s.Kz(x)); V.append(x[:, 0]); KV.append(kx[:, 0]); y = s.back(s.M(kx)); Q, KQ = np.array(V).T, np.array(KV).T; c = KQ.T @ y; T[:j + 1, j] = c[:, 0]; y = y - Q @ c; y = s.back(y - Q @ (KQ.T @ y)); b = float(nr(s.R @ y)[0])
        if not b > 1e-6 or j == m - 1: break
        x = y / b
    k = len(V); T = T[:k, :k]; T = np.triu(T) + np.triu(T, 1).T; w, U = np.linalg.eigh(T); return float(w[0]), float(w[-1]), np.array(V).T @ U[:, :1], k


def form(name, which, plant=None, out=None):
    import importlib
    t0 = time.time(); rig, P, words, ordinary = tsc.scene(name); o = dict(case=name, words=words, ordinary=ordinary, form=which, L=rig.L, regions=[[int(k), np.asarray(a).tolist(), int(n)] for k, a, n in zip(range(1, rig.L + 1), rig.o[1:], rig.n[1:])]); tag = 'tmp/%s_%s' % (name.replace(':', ''), out or which)
    if which == 'day': import day; X, q = day.run(rig, loads, tag); o.update(q)
    else:
        tc = importlib.import_module(which); Form = tc.Tiles
        if plant is not None:
            class Form(tc.Tiles):
                """control: every chosen function of tile `plant` (99: of the tile with most leaves, 98: of all tiles) is left out though the check had passed with them"""
                def select(s, t, *a):
                    V, i = super().select(t, *a)
                    if plant == 98 or t == (plant if plant < 98 else max(range(s.nt), key=lambda q: len(s.leafs[q]))): s.lost = getattr(s, 'lost', 0) + V.shape[1]; V = V[:, :0]
                    return V, i
        try: s = Form(rig, (-2., 2.) if which == "tc5" else P) if P or which == 'tc5' or plant is not None else tc.build(rig)
        except tc.Refusal as E: o.update(verdict='refused at set-up', why=[str(E)], t_build=time.time() - t0, peak_build=rss()); return save(tag, o)
        o.update(t_build=time.time() - t0, t_form=s.t.get('setup', 0) + s.t.get('rest', 0), t_system=s.t.get('system'), peak_build=rss(), cycles=sum(tc.FL.values()) / s.n / 3300, mem=s.memory()['all'], step=sum(s.step_work().values()) / s.n / 3300, n=s.n, leaves=s.nl, N=s.N, k0=s.k0, coarse=s.m, cpiv=s.cpiv, said=getattr(s, 'said', None), lost=getattr(s, 'lost', None), low=min(getattr(s, 'low', None) or [0]), checks=[bool(i['ok']) for i in s.info])
        Y = s.dc; A = Y.sparse_root(); F, vol = loads(Y, A); w = np.array([l.vol for l in Y.leaves]); pl = plan.three(getattr(s, 'planes', P or (-2, 2))); o['planes'] = [list(p) for p in pl]; wet = np.bincount(s.tl, w, s.nt); full = np.bincount(s.tl, [l.h**3 for l in Y.leaves], s.nt); o.update(volmin=float(vol.min()), tilemin=float((wet / full).min()), tiles=s.nt, thin=int((vol < 1e-2).sum()))
        a, b, v, k = lanczos(s, s.T0T @ F[:, :1]); o['ends'] = [a, b, k]; F = np.hstack([F, A.T @ (A @ (s.T0 @ v))]); np.save(tag + '_F.npy', F[:, 4:])
        t1 = time.time(); x, e, rw, why = s.solve(F); o.update(t_solve=time.time() - t1, bound=e.tolist(), rows=rw.tolist(), witness=s.wit.tolist(), why=why, verdict='refused after' if why else 'given'); X = x
    np.save(tag + '.npy', X); o['peak'] = rss(); save(tag, o)


def save(tag, o): json.dump(o, open(tag + '.json', 'w'), default=lambda v: v.item() if hasattr(v, 'item') else str(v))


def mul(A, x): out = np.zeros((A.shape[0], x.shape[1]), LD); q = np.flatnonzero(np.diff(A.indptr)); out[q] = np.add.reduceat(A.data.astype(LD)[:, None] * x[A.indices], A.indptr[q], axis=0); return out


def direct(A, F, Bm, inc, blocks, b, rounds=50, W=None):
    """least |A u|^2 / 2 - b.u with the net flow out of every leaf zero (one leaf a joined set left out) and the moment rows Bm; unknowns turned block by block to unit energy; one symmetric factor; 80-bit residuals; corrections combined to least residual.
    W: other combinations of the parts' flows in place of the leaves' sums"""
    from pypardiso import PyPardisoSolver
    from scipy.sparse.csgraph import connected_components
    n = A.shape[1]
    if W is None: G = (abs(inc) @ abs(inc).T).tocsr(); k, lab = connected_components(G); size = np.asarray(abs(inc @ F).sum(1)).ravel(); drop = {l: i for i, l in sorted(enumerate(lab), key=lambda t: size[t[0]])}; W = inc[np.setdiff1d(np.arange(inc.shape[0]), list(drop.values()))]
    C = sp.vstack([W @ F, Bm]).tocsr(); I, J, V = [], [], []; Ac = A.tocsc()
    for d in blocks:
        M = Ac[:, d]; M = M[np.unique(M.indices)].toarray(); c = nr(M); R = np.linalg.qr(M / c, mode='r'); T = np.linalg.solve(R, np.eye(len(d))) / c[:, None]; R2 = np.linalg.qr(M @ T, mode='r'); T = np.linalg.solve(R2.T, T.T).T; I.append(np.repeat(d, len(d))); J.append(np.tile(d, len(d))); V.append(T.ravel())
    T = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)); T.eliminate_zeros(); AT = (A @ T).tocsr(); CT = (C @ T).tocsr(); q = 1 / np.sqrt(np.asarray(CT.multiply(CT).sum(1)).ravel()); CT = (sp.diags(q) @ CT).tocsr(); m = len(q); K = (AT.T @ AT + CT.T @ CT).tocsr(); M = sp.bmat([[K, CT.T], [CT, None]]).tocsr(); U = (sp.triu(M) + sp.identity(n + m)).tocsr(); U.sort_indices(); U.data[U.indptr[:-1]] = np.r_[K.diagonal(), np.full(m, -1e-10)]
    ps = PyPardisoSolver(mtype=-2)
    for i, v in {1: 1, 2: 2, 8: 2, 10: 11, 11: 1, 13: 1}.items(): ps.set_iparm(i, v)
    ps.factorize(U); ps.set_phase(33); Tt, At, Ct = T.T.tocsr(), A.T.tocsr(), C.T.tocsr(); c = b.shape[1]; u, p, h, Z = np.zeros((n, c), LD), np.zeros((m, c), LD), [], []; CC = CT.T.tocsr(); q = q[:, None]
    for it in range(rounds):
        r = np.vstack([mul(Tt, b - mul(At, mul(A, u)) - mul(Ct, q * p)).astype(float), (-q * mul(C, u)).astype(float)]); rr = r.copy(); rr[:n] += CC @ r[n:]; x = ps._call_pardiso(U, np.asfortranarray(rr)).reshape(r.shape); y = np.vstack([AT.T @ (AT @ x[:n]) + CC @ x[n:], CT @ x[:n]])
        for _ in (0, 1):
            for x_, y_ in Z: a = (y_ * y).sum(0); x, y = x - x_ * a, y - y_ * a
        t = nr(y); t = np.where(t > 0, t, 1); Z = (Z + [(x / t, y / t)])[-15:]; x = 0 * x; w = r
        for x_, y_ in Z: a = (y_ * w).sum(0); x, w = x + x_ * a, w - y_ * a
        d = mul(T, x[:n].astype(LD)); u = u + d; p = p + x[n:]; h.append((nr(mul(A, d).astype(float)) / nr(mul(A, u).astype(float))).max())
        if not np.isfinite(h[-1]) or h[-1] < 1e-16 or it > 14 and h[-1] > .5 * min(h[:-8]): break
    ps.free_memory(everything=True); return u, float(h[-1]), len(h)


def cuts(Y):
    """rows as sums over one side of each branch of my own tree: branches of largest capacity (scipy's spanning tree), subtree sums of the leaves' nets"""
    from scipy.sparse.csgraph import minimum_spanning_tree, connected_components, breadth_first_order
    F = Y.F.tocsr(); cap = np.sqrt(np.asarray(F.multiply(F).multiply(1 / Y.kd).sum(1)).ravel()); a, b = Y.pi[:, 0], Y.pi[:, 1]; n = Y.nl; best = {}
    for i, j, c in zip(np.minimum(a, b), np.maximum(a, b), cap): best[i, j] = max(best.get((i, j), 0), c)
    k = np.array(list(best)); v = np.array(list(best.values())); T = minimum_spanning_tree(sp.csr_matrix((1 + np.log(v.max() / v), (k[:, 0], k[:, 1])), (n, n))); T = (T + T.T).tocsr(); nc, lab = connected_components(T); I, J = [], []; m = 0
    for q in range(nc):
        o, up = breadth_first_order(T, int(np.flatnonzero(lab == q)[0]), directed=False); sub = {int(i): [int(i)] for i in o}
        for i in o[::-1][:-1].tolist(): I += [m] * len(sub[i]); J += sub[i]; m += 1; sub[int(up[i])] += sub.pop(i)
    W = (sp.csr_matrix((np.ones(len(I)), (I, J)), (m, n)) @ Y.Inc).tocsr(); W.data[abs(W.data) < .5] = 0; W.eliminate_zeros(); return W


def judge(name, forms):
    import truth
    from wdisc import WDisc
    t0 = time.time(); R = {}
    for f in forms:
        p = 'tmp/%s_%s.json' % (name.replace(':', ''), f)
        if os.path.exists(p): R[f] = json.load(open(p))
    if not R: raise RuntimeError('no form ran')
    rig = tsc.scene(name)[0]; Y = WDisc(rig); Y.assemble(); A = Y.sparse_root(); F, vol = loads(Y, A); X = {}; at = {}
    for f in R:
        p = 'tmp/%s_%s' % (name.replace(':', ''), f)
        if os.path.exists(p + '.npy'):
            X[f] = np.load(p + '.npy'); k = X[f].shape[1]; at[f] = list(range(min(k, 4)))
            if os.path.exists(p + '_F.npy'): at[f].append(F.shape[1]); F = np.hstack([F, np.load(p + '_F.npy')])
    o = dict(case=name, n=Y.n, leaves=Y.nl, volmin=float(vol.min()), words=next(iter(R.values()))['words'], ordinary=next(iter(R.values()))['ordinary'], forms=R)
    if X:
        en = lambda x: np.sqrt((mul(A, x.astype(LD))**2).sum(0)).astype(float); blocks = [np.arange(3 * a, 3 * b) for a, b in zip(Y.sp.off[:-1], Y.sp.off[1:])]
        t = truth.Truth(Y, A); x1, h1 = t.solve(F); s1 = en(x1); c1 = max(h1['last'])
        try: x2, c2, _ = direct(A, Y.F.tocsr(), Y.Bm, Y.Inc.tocsr(), blocks, F); apart = float((en(x1 - x2) / s1).max())
        except Exception as E: x2 = None; c2 = apart = 9.; o['second'] = repr(E)[:200]
        try:
            W = cuts(Y); x3, c3, _ = direct(A, Y.F.tocsr(), Y.Bm, Y.Inc.tocsr(), blocks, F, W=W); G = (W @ Y.F).tocsr(); q = 1 / np.sqrt(np.asarray(G.multiply(G).multiply(1 / Y.kd).sum(1)).ravel()); miss = lambda x: float((np.abs(q[:, None] * mul(G, x.astype(LD)).astype(float)).max(0) / en(x)).max())
            o['tree'] = dict(last=c3, apart_first=float((en(x1 - x3) / s1).max()), apart_leaf=None if x2 is None else float((en(x2 - x3) / s1).max()), miss=[miss(x1), None if x2 is None else miss(x2), miss(x3)] + [miss(X[f]) for f in X])
            if c3 < 1e-11 and (x2 is None or apart > 1e-9): x2, c2, apart = x3, c3, o['tree']['apart_first']; o['second_is'] = 'tree'
        except Exception as E: o['tree'] = repr(E)[:200]
        k = min(X[f].shape[1] for f in X); k = min(k, 4); fs = list(X); o['between'] = {fs[i] + '-' + fs[j]: (en(X[fs[i]][:, :k] - X[fs[j]][:, :k]) / en(X[fs[i]][:, :k])).tolist() for i in range(len(fs)) for j in range(i)}
        o['reference'] = dict(first=c1, second=c2, apart=apart)
        if not c1 < 1e-11 and c2 < 1e-11: x1, s1 = x2, en(x2)
        o['reference']['good'] = bool(min(c1, c2) < 1e-11 and (apart < 1e-9 or max(c1, c2) > 1e-11)); o['reference']['twice'] = bool(max(c1, c2) < 1e-11 and apart < 1e-9)
        for f in X: j = at[f]; R[f]['err'] = (en(X[f] - x1[:, j]) / s1[j]).tolist()
    o['seconds'] = time.time() - t0; o['peak_judge'] = rss(); open('out.jsonl', 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')
    for f in R: print(name, f, R[f].get('verdict'), 'err', ['%.1e' % e for e in R[f].get('err', [])], 'bound', ['%.1e' % e for e in R[f].get('bound', [])], 'ends', R[f].get('ends'), 'why', R[f].get('why'), 'ref', o.get('reference'), flush=True)


if __name__ == '__main__':
    np.seterr(all='ignore'); os.makedirs('tmp', exist_ok=True); w, a = sys.argv[1], sys.argv[2:]; opt = dict(x.split('=') for x in a if '=' in x); S = [x for x in a if '=' not in x]
    if w == 'judge': judge(S[0], S[1:])
    elif w == 'all':
        for c in S:
            fs = opt.get('forms', 'tc,tc5,day').split(',')
            for f in fs:
                q = f.split('+'); r = subprocess.run([sys.executable, 'sco.py', q[0], c] + (['plant=' + q[1]] if len(q) > 1 else []), capture_output=True, text=True)
                if r.returncode: print(c, f, 'BROKE', r.stderr[-900:], flush=True); json.dump(dict(case=c, form=f, words=tsc.scene(c)[2], ordinary=tsc.scene(c)[3], verdict='broke', why=[r.stderr[-300:]]), open('tmp/%s_%s.json' % (c.replace(':', ''), f), 'w'))
            r = subprocess.run([sys.executable, 'sco.py', 'judge', c] + fs, text=True); print(c, 'judge', r.returncode, flush=True); [os.remove('tmp/' + x) for x in os.listdir('tmp')]
    else: form(S[0], w, int(opt['plant']) if 'plant' in opt else None, w + '+' + opt['plant'] if 'plant' in opt else None)
