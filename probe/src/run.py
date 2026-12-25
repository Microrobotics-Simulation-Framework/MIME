"""run.py out.jsonl [form=tc|tc5] [planes=a,b|rule] [plant=1] [set=s|t|f] [seed=n] name..: a form at drawn scenes against a direct solve of the same stored system (truth.py), eight scored loads.
plant=1: in the tile with most chosen functions the most needed one is left out and the check is forced to yes: is the wrong answer marked by what is left?"""
import sys, json, time, traceback, resource, importlib, numpy as np
import truth, plan
LD = np.longdouble
nr = lambda x: np.linalg.norm(x, axis=0)


def ends(s, f, m=40):
    x = s.back(s.M(s.rest(f))); V, W, H = [], [], np.zeros((m + 1, m + 1)); x = x / nr(s.R @ x)
    for j in range(m):
        V.append(x[:, 0]); k = s.rest(s.Kz(x)); W.append(k[:, 0]); y = s.M(k)
        for _ in (0, 1): c = np.array(W) @ y; y = s.back(y - np.array(V).T @ c); H[:j + 1, j] += c[:, 0]
        H[j + 1, j] = b = float(nr(s.R @ y)[0])
        if not b > 1e-10: break
        x = y / b
    n = len(V); w, Q = np.linalg.eigh((H[:n, :n] + H[:n, :n].T) / 2); return float(w[0]), float(w[-1]), np.array(V).T @ Q[:, [0, -1]]


def planted(tc, tile):
    class P(tc.Tiles):
        def select(s, t, A, B, old, T, dg):
            V, o = super().select(t, A, B, old, T, dg); s.lost = getattr(s, 'lost', [])
            if t == tile and V.shape[1]: s.lost.append(dict(tile=t, had=V.shape[1])); V = V[:, :-1]                      # the eigenvalues come in rising order: the last is needed most
            return V, o
    return P


def one(name, opt):
    tc = importlib.import_module(opt.get('form', 'tc5')); cases = importlib.import_module('cases_' + opt.get('set', 's'))
    if 'ctl' in opt: tc.PLANT[0] = True
    if 'seed' in opt: cases.SEED = int(opt['seed'])
    rig, tp, words, ordinary = cases.scene(name); p = opt.get('planes', '')
    o = dict(case=name, words=words, ordinary=ordinary, form=tc.__name__, L=rig.L, o=[np.asarray(v).tolist() for v in rig.o[1:]], n_=[int(v) for v in rig.n[1:]], plant=opt.get('plant'))
    if p == 'rule': tp = None
    elif p: tp = tuple(float(v) for v in p.split(','))
    o['hits'] = plan.hits(rig, (-2, 2)); T0 = time.time(); Form = planted(tc, int(opt['plant'])) if 'plant' in opt else tc.Tiles
    try: s = tc.build(rig) if tp is None else Form(rig, tp)
    except tc.Refusal as E: return dict(o, verdict='refused', stopped=str(E))
    Y, n = s.dc, s.n; vol, lv = np.array([l.vol for l in Y.leaves]), np.array([l.k for l in Y.leaves])
    o.update(guess=getattr(s, 'guess', None), said=getattr(s, 'said', None), low=min(getattr(s, 'low', None) or [0]), asked=getattr(s, 'asked', 0), planes=[list(v) for v in plan.three(getattr(s, 'planes', tp))], n=n, leaves=s.nl, by_level=[int((lv == k).sum()) for k in range(max(lv) + 1)], volmin=float(vol.min()), spare=s.spare, N=s.N, k0=s.k0, cpiv=s.cpiv, dim=s.m, cycles=sum(tc.FL.values()) / n / 3300, work={k: round(v / n / 3300, 2) for k, v in tc.FL.items()}, mem=s.memory()['all'], step=sum(s.step_work().values()) / n / 3300, t_setup=time.time() - T0, lost=getattr(s, 'lost', None), info=getattr(s, 'info', None), extra=getattr(s, 'extra', None))
    A = Y.sparse_root(); tr = truth.Truth(Y, A); r = np.random.default_rng([11, sum(map(ord, name))]); off = np.cumsum([0] + [len(D) for D in Y.D])

    def at(cs):
        v = np.zeros((A.shape[0], 1))
        for c in cs: v[off[c]:off[c + 1]] = r.standard_normal((off[c + 1] - off[c], 1))
        return A.T @ v
    X, w = np.zeros((n, 1)), r.uniform(0, 6, 3); q = np.argsort(vol / 8.**-lv); thin = set(q[vol[q] / 8.**-lv[q] < 1e-2].tolist() or q[:3].tolist()); Z = np.zeros((n, 3))
    for j, g in enumerate(Y.sp.g):
        c = np.mean([Y.leaves[i].a + Y.leaves[i].l / 2 for i in g.supp], 0); sl = slice(3 * Y.sp.off[j], 3 * Y.sp.off[j + 1])
        X[sl, 0] = np.tile([np.sin(.6 * c[1] + w[0]), np.cos(.5 * c[2] + w[1]), np.sin(.4 * c[0] - .3 * c[1] + w[2])], g.n)
        if thin & g.supp: Z[sl] = np.tile(np.eye(3), (g.n, 1))          # the thin cells pushed as a whole along x, y, z
    F = np.hstack([at(range(s.nl)), at(q[:3]), A.T @ (A @ X), at(sorted({c for a, b in Y.pi for c in (a, b) if lv[a] != lv[b]}) or q[:9]), A.T @ (A @ Z)])
    L = [ends(s, s.T0T @ F[:, [i]]) for i in (0, 1, 5)]; o['ends'] = [min(e[0] for e in L), max(e[1] for e in L)]
    a, b = min(L, key=lambda e: e[0])[2][:, :1], max(L, key=lambda e: e[1])[2][:, 1:]; F = np.hstack([F] + [A.T @ (A @ (s.T0 @ v)) for v in (a, b)])
    x, bound, rw, why = s.solve(F); [q_.free() for _, q_ in s.P]; s.P = s.C = s.CT = s.Lc = s.Ec = None; s.T = s.K = None     # memory: the form's factors go before the judge's come
    x1, h1 = tr.solve(F); en = lambda x: truth.nm(truth.mul(A, x.astype(LD))); size = en(x1); o['truth'] = dict(last=h1['last'], least=tr.least, size=size.tolist())
    e = en(x - x1) / size; x = x / size.astype(float)
    o.update(loads=['white', 'local', 'smooth', 'surface', 'thin x', 'thin y', 'thin z', 'slow', 'fast'], err=e.tolist(), bound=bound.tolist(), witness=s.wit.tolist(), rows=rw.tolist(), my_rows=tr.rowsize(x).tolist(), refuse=why, guard=list(s.gw))
    sure = max(h1['last']) < 1e-11; ok = e < 1e-8; o['verdict'] = 'no reference' if not sure else 'refused' if why else 'held' if ok.all() else 'MISS'; o['right_anyway'] = bool(why and ok.all())
    return o


if __name__ == '__main__':
    np.seterr(all='ignore'); opt = dict(a.split('=') for a in sys.argv[2:] if '=' in a)
    for c in [a for a in sys.argv[2:] if '=' not in a]:
        t0 = time.time()
        try: o = one(c, opt)
        except Exception as E: traceback.print_exc(); o = dict(case=c, form=opt.get('form', 'tc5'), verdict='broke', error=repr(E)[:300], where=traceback.format_exc()[-500:])
        o['seconds'], o['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        open(sys.argv[1], 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n'); print(c, o['verdict'], o.get('err'), o.get('bound'), (o.get('refuse') or o.get('stopped')), round(o['seconds']), o['peak'], flush=True)
