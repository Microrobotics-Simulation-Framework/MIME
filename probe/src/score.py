"""score.py out.jsonl [seed=n] [frozen=1] [second=0] name..: the mended form at drawn scenes against direct solves of the same stored system.
loads: white; forces only at the three smallest cells; only at the smallest cell; smooth; only at the surfaces of finer regions; the slowest and the fastest vector of the method's own spectrum;
press = white + random pressures on every cut (same answer as white). Seven unit loads and press are scored; heavy (a linear pressure 100 times as large) is reported."""
import sys, json, time, traceback, resource, numpy as np, scipy.sparse as sp
import cases, tc, truth, two
LD = np.longdouble
nr = lambda x: np.linalg.norm(x, axis=0)
NAMES = ['white', 'local', 'one', 'smooth', 'surface', 'slow', 'fast', 'press', 'heavy']


def ends(s, f, m=40):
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


def one(name, opt):
    rig, tp, words, ordinary = cases.scene(name)
    if 'planes' in opt:
        tp = tuple(float(v) for v in opt['planes'].split(','))
    o = dict(case=name, words=words, ordinary=ordinary, L=rig.L, o=[np.asarray(v).tolist() for v in rig.o[1:]], n_=[int(v) for v in rig.n[1:]])
    T0 = time.time()
    stop = None
    try:
        s = tc.Tiles(rig, tp)
    except tc.Refusal as E:
        return dict(o, verdict='refused', stopped=str(E))
    Y, n = s.dc, s.n
    vol, lv = np.array([l.vol for l in Y.leaves]), np.array([l.k for l in Y.leaves])
    o.update(n=n, leaves=s.nl, by_level=[int((lv == k).sum()) for k in range(max(lv) + 1)], volmin=float(vol.min()), small=int((vol < 1e-3 * 8.**-lv).sum()), more=s.more, spare=s.spare, N=s.N, k0=s.k0, cpiv=s.cpiv, dim=s.m, cycles=sum(tc.FL.values()) / n / 3300, mem=s.memory()['all'], step=sum(s.step_work().values()) / n / 3300, t_setup=time.time() - T0)
    A = Y.sparse_root()
    tr = truth.Truth(Y, A)
    o['sets'] = tr.sets
    r = np.random.default_rng([cases.SEED, 11, sum(map(ord, name))])
    off = np.cumsum([0] + [len(D) for D in Y.D])

    def at(cs):
        v = np.zeros((A.shape[0], 1))
        for c in cs:
            v[off[c]:off[c + 1]] = r.standard_normal((off[c + 1] - off[c], 1))
        return A.T @ v
    X, w = np.zeros((n, 1)), r.uniform(0, 6, 3)
    for j, g in enumerate(Y.sp.g):
        c = np.mean([Y.leaves[q].a + Y.leaves[q].l / 2 for q in g.supp], 0)
        X[3 * Y.sp.off[j]:3 * Y.sp.off[j + 1], 0] = np.tile([np.sin(.6 * c[1] + w[0]), np.cos(.5 * c[2] + w[1]), np.sin(.4 * c[0] - .3 * c[1] + w[2])], g.n)
    q = np.argsort(vol)
    F = np.hstack([at(range(s.nl)), at(q[:3]), at(q[:1]), A.T @ (A @ X), at(sorted({c for a, b in Y.pi for c in (a, b) if lv[a] != lv[b]}))])
    L = [ends(s, s.T0T @ F[:, [i]]) for i in (0, 1)]
    o['ends'] = [min(e[0] for e in L), max(e[1] for e in L)]
    a, b = min(L, key=lambda e: e[0])[2][:, :1], max(L, key=lambda e: e[1])[2][:, 1:]
    F = np.hstack([F] + [A.T @ (A @ (s.T0 @ v)) for v in (a, b)])
    m = F.shape[1]
    x1, h1 = tr.solve(F)
    en = lambda x: truth.nm(truth.mul(A, x.astype(LD)))
    size = en(x1)
    o['truth'] = dict(last=h1['last'], rows=tr.rowsize(x1).tolist(), least=tr.least)
    rf = tr.Ct @ (tr.q[:, None] * r.standard_normal((len(tr.q), 1)))
    kd = 1 / np.sqrt(Y.kd)[:, None]
    cen = np.array([l.x0 + l.h * l.md for l in Y.leaves])
    hy = Y.F.T @ (Y.Inc.T @ (cen @ np.array([.4, -.3, 1.]))[:, None])
    f0 = F[:, :1]
    F = np.hstack([F, f0 + rf, f0 + hy * (100 * nr(kd * f0) / nr(kd * hy))])
    i = list(range(m)) + [0, 0]
    G, xs = F / size[i].astype(float), (x1 / size)[:, i]
    x, bound, rw, why = s.solve(G)
    e = en(x - xs)
    o.update(loads=NAMES, err=e.tolist(), bound=bound.tolist(), witness=s.wit.tolist(), my_rows=tr.rowsize(x).tolist(), refuse=why, guard=list(s.gw))
    [p.free() for _, p in s.P] if not opt.get('frozen') else None
    if opt.get('second', '1') == '1' and rig.L == 1 and not name.startswith('ball'):       # memory: only at the smaller systems
        try:
            C0 = sp.vstack([Y.F, Y.Bm]).tocsr()
            z = two.solve(A, C0, sp.block_diag([tr.W, sp.identity(3 * s.nl)]).tocsr(), F[:, :m], np.zeros((C0.shape[0], m)), T=tr.T)
            o['truth'].update(last2=z[2]['last'], apart=(en(x1 - z[0]) / size).tolist())
        except Exception as E:
            o['truth']['second'] = repr(E)[:200]
    ap = o['truth'].get('apart')
    sure = max(h1['last']) < 1e-11 and (ap is None or max(ap) < 1e-9 or max(o['truth']['last2']) > 1e-10)
    ok = e[:m + 1] < 1e-8
    o['verdict'] = 'no reference' if not sure else 'refused' if why else 'held' if ok.all() else 'MISS'
    o['right_anyway'] = bool(why and ok.all())
    if len(tr.rowcap) and name.startswith('room'):                   # control of the judge: the narrowest cut's balance left out of the direct solve; the answer must move
        k = int(np.argmin(tr.rowcap))
        y, h = truth.Truth(Y, A, drop=k).solve(F[:, :m], rounds=15)
        o['leak'] = dict(size=float(tr.rowcap[k]), moved=(en(y - x1) / size).tolist(), last=h['last'])
    if opt.get('frozen'):
        import tc0
        [p.free() for _, p in s.P]
        try:
            z = tc0.Tiles(rig, tp, dc=Y)
            y, e0, _, w0 = z.solve(G)
            o['frozen'] = dict(err=en(y - xs).tolist(), bound=e0.tolist(), refuse=w0, dim=z.m, kept=z.nz, N=z.N)
        except tc0.Refusal as E:
            o['frozen'] = dict(stopped=str(E))
    return o


if __name__ == '__main__':
    np.seterr(all='ignore')
    opt = dict(a.split('=') for a in sys.argv[2:] if '=' in a)
    cases.SEED = int(opt.get('seed', cases.SEED))
    for c in [a for a in sys.argv[2:] if '=' not in a]:
        t0 = time.time()
        try:
            o = one(c, opt)
        except Exception as E:
            traceback.print_exc()
            q = cases.scene(c)
            o = dict(case=c, words=q[2], ordinary=q[3], L=q[0].L, verdict='broke', error=repr(E)[:300], where=traceback.format_exc()[-500:])
        o['seconds'], o['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        open(sys.argv[1], 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')
        print(json.dumps(o, default=str), flush=True)
