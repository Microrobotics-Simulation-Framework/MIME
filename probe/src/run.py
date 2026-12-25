"""run.py out.jsonl [lose=1] [frozen=1] name..: the form at drawn scenes against a direct solve of the same stored system (truth.py), six loads.
lose=1: the form before its repair, judged with and without the new guards. lose=2: one function left out. frozen=1: the old file beside the new one, same system and loads."""
import sys, json, time, traceback, resource, numpy as np
import cases, tc, truth
LD = np.longdouble
nr = lambda x: np.linalg.norm(x, axis=0)


def ends(s, f, m=30):
    """extreme values of the preconditioned matrix seen from f, and their vectors: Lanczos in the energy product, made orthogonal twice"""
    x = s.back(s.M(s.rest(f)))
    V, W, H = [], [], np.zeros((m + 1, m + 1))
    x = x / nr(s.R @ x)
    for j in range(m):
        V.append(x[:, 0])
        k = s.rest(s.Kz(x))
        W.append(k[:, 0])
        y = s.M(k)
        for _ in (0, 1):
            c = np.array(W) @ y
            y = s.back(y - np.array(V).T @ c)
            H[:j + 1, j] += c[:, 0]
        H[j + 1, j] = b = float(nr(s.R @ y)[0])
        if not b > 1e-10:
            break
        x = y / b
    n = len(V)
    w, Q = np.linalg.eigh((H[:n, :n] + H[:n, :n].T) / 2)
    return float(w[0]), float(w[-1]), np.array(V).T @ Q[:, [0, -1]]


def new_loads(Y, A, s, name):
    r = np.random.default_rng([cases.SEED, 17, sum(map(ord, name))])
    off = np.cumsum([0] + [len(D) for D in Y.D])
    v = r.standard_normal((A.shape[0], 1))
    lo = 0 * v
    for c in np.argsort([l.vol for l in Y.leaves])[:3]:
        lo[off[c]:off[c + 1]] = v[off[c]:off[c + 1]]
    X = np.zeros((Y.n, 1))
    w = r.uniform(0, 6, 3)
    for j, g in enumerate(Y.sp.g):
        c = np.mean([Y.leaves[q].a + Y.leaves[q].l / 2 for q in g.supp], 0)
        X[3 * Y.sp.off[j]:3 * Y.sp.off[j + 1], 0] = np.tile([np.sin(.6 * c[1] + w[0]), np.cos(.5 * c[2] + w[1]), np.sin(.4 * c[0] - .3 * c[1] + w[2])], g.n)
    k = np.array([l.k for l in Y.leaves])
    fi = 0 * v                                                       # forces only at leaves on the surface of a finer region
    for c in sorted({c for a, b in Y.pi for c in (a, b) if k[a] != k[b]}):
        fi[off[c]:off[c + 1]] = r.standard_normal((off[c + 1] - off[c], 1))
    fi = fi if (k > 0).any() else r.standard_normal(v.shape)
    F = np.hstack([A.T @ v, A.T @ lo, A.T @ (A @ X), A.T @ fi])
    a, b, V = ends(s, s.T0T @ F[:, :1])
    return np.hstack([F] + [A.T @ (A @ (s.T0 @ V[:, [i]])) for i in (0, 1)]), a, b


def one(name, opt):
    rig, tp, words = cases.scene(name)
    tp = tuple(float(v) for v in opt['planes'].split(',')) if 'planes' in opt else tp
    lose = tc.LOSE[0] = int(opt.get('lose', 0))
    o = dict(case=name, words=words, lose=lose)
    T0 = time.time()
    try:
        s = tc.Tiles(rig, tp)
    except tc.Refusal as E:
        return dict(o, verdict='refused', stopped=str(E))
    Y, n = s.dc, s.n
    A = Y.sparse_root()
    lv = [l.k for l in Y.leaves]
    o.update(n=n, leaves=s.nl, by_level=[lv.count(k) for k in range(max(lv) + 1)], volmin=float(min(l.vol for l in Y.leaves)), more=s.more, spare=s.spare, N=s.N, k0=s.k0, cpiv=s.cpiv, dim=s.m, sel=int(sum(v.shape[1] for v in s.sel)), cycles=sum(tc.FL.values()) / n / 3300, mem=s.memory(), step=sum(s.step_work().values()) / n / 3300, t_setup=time.time() - T0)
    F, a, b = new_loads(Y, A, s, name)
    o['ends'] = [a, b]
    tr = truth.Truth(Y, A)
    xs, h = tr.solve(F)
    en = lambda x: truth.nm(truth.mul(A, x.astype(LD)))
    size = en(xs)
    o['truth'] = dict(last=h['last'], rows=tr.rowsize(xs).tolist(), its=h['its'])
    G, xs = F / size.astype(float), xs / size
    x, e, rw, why = s.solve(G)
    err = en(x - xs)
    ok, sure = err < 1e-8, max(h['last']) < 1e-12
    old = [w for w in why if w not in s.gw and not w.startswith('an error of at least')]
    o.update(loads=['white', 'local', 'smooth', 'surface', 'slow', 'fast'], err=err.tolist(), bound=e.tolist(), inner=s.inner.tolist(), witness=s.wit.tolist(), rows=rw.tolist(), my_rows=tr.rowsize(x).tolist(), refuse=why, old_refuse=old, count_says_no=bool(s.gw), witness_says_no=bool((s.wit > e).any()), witness_no=(s.wit > e).tolist())
    o['verdict'] = 'no reference' if not sure else 'refused' if why else 'held' if ok.all() else 'MISS'
    o['old_verdict'] = 'refused' if old else 'held' if ok.all() else 'MISS'
    o['right_anyway'] = bool(why and ok.all())
    if opt.get('frozen'):
        import tc0
        [p.free() for _, p in s.P]
        try:
            z = tc0.Tiles(rig, tp, dc=Y)
            y, e0, _, w0 = z.solve(G)
            o['frozen'] = dict(err=en(y - xs).tolist(), bound=e0.tolist(), refuse=w0, apart=en(y - x).tolist(), same_dim=z.m == s.m, kept=z.nz, N=z.N, cycles=sum(tc0.FL.values()) / n / 3300)
        except tc0.Refusal as E:
            o['frozen'] = dict(stopped=str(E))
    return o


if __name__ == '__main__':
    np.seterr(all='ignore')
    opt = dict(a.split('=') for a in sys.argv[2:] if '=' in a)
    for c in [a for a in sys.argv[2:] if '=' not in a]:
        t0 = time.time()
        try:
            o = one(c, opt)
        except Exception as E:
            traceback.print_exc()
            o = dict(case=c, lose=int(opt.get('lose', 0)), words=cases.scene(c)[2], verdict='broke', error=repr(E)[:300], where=traceback.format_exc()[-400:])
        o['seconds'], o['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        open(sys.argv[1], 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')
        print(json.dumps({k: v for k, v in o.items() if k != 'mem'}, default=str), flush=True)
