"""atk.py out.jsonl [joined=1] [plain=1] name..: the frozen form at drawn scenes, against two direct solves of the same stored system.
loads: white; local (forces only at the three smallest cells); smooth; slow, fast (the ends of the method's own spectrum, found by a full Lanczos run from two starts);
press (white + random pressures, each cut at unit size: same answer as white); heavy (white + a linear pressure 100 times as large: same answer)."""
import sys, json, time, traceback, resource, numpy as np, scipy.sparse as sp
import cases, tc, two, truth
LD = np.longdouble
nr = lambda x: np.linalg.norm(x, axis=0)


def poly(lam, a, h, N):
    """size of the fixed polynomial of N steps for [a, h] at lam"""
    t = (h + a - 2 * np.asarray(lam, float)) / (h - a)
    T = lambda x: np.where(abs(x) <= 1, np.cos(N * np.arccos(np.clip(x, -1, 1))), np.cosh(N * np.arccosh(np.maximum(abs(x), 1))))
    return abs(T(t)) / T((h + a) / (h - a))


def ends(s, f, m=40):
    """least and largest value of the preconditioned matrix seen from the force f: Lanczos in the energy product, every direction made orthogonal twice"""
    x = s.M(s.rest(f))
    V, W, H = [], [], np.zeros((m + 1, m + 1))
    x = x / nr(s.R @ x)
    for j in range(m):
        V.append(x[:, 0])
        k = s.rest(s.Kz(x))
        W.append(k[:, 0])
        y = s.M(k)
        for _ in range(2):
            c = np.array(W) @ y
            y = y - np.array(V).T @ c
            H[:j + 1, j] += c[:, 0]
            y = s.back(y)                                            # stay inside the rows, or what lies outside grows from step to step
        b = float(nr(s.R @ y)[0])
        H[j + 1, j] = b
        if not b > 1e-10:
            break
        x = y / b
    n = len(V)
    S = (H[:n, :n] + H[:n, :n].T) / 2
    w, Q = np.linalg.eigh(S)
    res = abs(H[n, n - 1] * Q[-1])
    return w, res, np.array(V).T @ Q[:, [0, -1]]


def cg(s, f, x, A, m=60, tol=1e-8):
    """steps until the true error is under tol"""
    r = s.rest(f)
    y, d, e0 = 0 * r, None, nr(A @ x)
    P, KP = [], []
    for k in range(1, m + 1):
        z = s.M(r)
        for p, q in zip(P, KP):
            z = z - p * (q * z).sum()
        t = nr(s.R @ z)
        z = z / t
        q = s.rest(s.Kz(z))
        P.append(z), KP.append(q)
        a = float((r * z).sum())
        y, r = y + a * z, r - a * q
        if nr(A @ (s.T0 @ y - x))[0] < tol * e0[0]:
            return k
    return None


def joined(Y, A, F, X):
    """the everyday solver on the same system: steps at its own stop, true error there, numbers kept"""
    from facemap import FaceMap
    from wslots import Slots
    import jl
    Y.D, Y.B = list(Y.D), list(Y.B)
    P = FaceMap(Y)
    S = Slots(Y, 'long')
    by = lambda x: int(sum(b.nbytes for b in x))
    ops = S.ops()['step_one_column'] / Y.n / 3300
    S.T0 = S.last_rows = S.rowid = S.rowblk = None
    for v in S.lv:
        v.M = [(q[0], None, q[2], q[3], None if q[4] is None else True) for q in v.M]
    o = dict(roots=by(R.a for R in S.roots if R is not None), lists=by(S.cols), patches=sum(by(q[2].a for q in v.patches) for v in S.lv) + S.last.a.nbytes, patch_lists=sum(by(q[0] for q in v.patches) + by(q[1] for q in v.patches) for v in S.lv),
             transfers=sum(by(m[3] for m in v.M if m[4]) + by(m[2] for m in v.M if m[4]) + v.P2.data.nbytes + v.P2.indices.nbytes + v.P2.indptr.nbytes + v.A2.nbytes + v.J2.nbytes + v.F.nbytes + v.T.nbytes for v in S.lv), **P.bytes_kept())
    o['all'] = sum(o.values())
    o = {k: v / 8 / Y.n for k, v in o.items()}
    R = []
    for k in range(F.shape[1]):
        f = F[:, [k]]
        DU = S.Dx(X[:, [k]])
        U, H, hit, _ = jl.loop(S, Y, P, f, (np.zeros((len(Y.pi), 1)), np.zeros((3 * Y.nl, 1))), 60, dict(DU=DU, size=nr(DU)), np.maximum(nr(f), 1e-300))
        e = [max(h['err']) for h in H]
        R.append(dict(stop=hit, err=e[hit] if hit is not None else e[-1], true=next((i for i, v in enumerate(e) if v < 1e-8), None)))
    return dict(kept=o, step=ops, loads=R, levels=len(S.lv))


def one(name, opt):
    rig, tp, words = cases.scene(name)
    o = dict(case=name, words=words)
    T0 = time.time()
    try:
        s = tc.Tiles(rig, tp)
    except tc.Refusal as E:
        return dict(o, verdict='refused', stopped=str(E))
    Y = s.dc
    n = s.n
    vol = np.array([l.vol for l in Y.leaves])
    o.update(n=n, leaves=s.nl, volmin=float(vol.min()), small=int((vol < 1e-3).sum()), N=s.N, k0=s.k0, count=s.count, cpiv=s.cpiv, dim=s.m, sel=int(sum(v.shape[1] for v in s.sel)), why=s.short(), said_no=sum(not i['ok'] for i in s.info), cycles=sum(tc.FL.values()) / n / 3300, mem=s.memory(), step=sum(s.step_work().values()) / n / 3300, t_setup=time.time() - T0)
    A = Y.sparse_root()
    tr = truth.Truth(Y, A)
    o['sets'] = tr.sets
    r = np.random.default_rng([cases.SEED, 11, sum(map(ord, name))])
    off = np.cumsum([0] + [len(D) for D in Y.D])
    xi = r.standard_normal((A.shape[0], 1))
    lo = 0 * xi
    for c in np.argsort(vol)[:3]:
        lo[off[c]:off[c + 1]] = r.standard_normal((off[c + 1] - off[c], 1))
    f0, f1 = A.T @ xi, A.T @ lo
    X = np.zeros((n, 1))
    w = r.uniform(0, 6, 3)
    for j, g in enumerate(Y.sp.g):
        c = np.mean([Y.leaves[q].a + Y.leaves[q].l / 2 for q in g.supp], 0)
        X[3 * Y.sp.off[j]:3 * Y.sp.off[j + 1], 0] = np.tile([np.sin(.6 * c[1] + w[0]), np.cos(.5 * c[2] + w[1]), np.sin(.4 * c[0] - .3 * c[1] + w[2])], g.n)
    f2 = A.T @ (A @ X)
    t0 = time.time()
    L, sv = [], []
    for f in (f0, f1):
        z, e, V = ends(s, s.T0T @ f)
        L.append(dict(lo=float(z[0]), hi=float(z[-1]), rlo=float(e[0]), rhi=float(e[-1]), steps=len(z), worst=float(poly(z, s.lo, s.k0, s.N).max())))
        sv.append((z[0], z[-1], V))
    o['ends'], o['t_ends'] = L, time.time() - t0
    a, b = min(sv, key=lambda v: v[0])[2][:, :1], max(sv, key=lambda v: v[1])[2][:, 1:]
    F = np.hstack([f0, f1, f2] + [A.T @ (A @ (s.T0 @ v)) for v in (a, b)])
    t0 = time.time()
    x1, h1 = tr.solve(F)
    o['t_true'] = time.time() - t0
    C0 = sp.vstack([Y.F, Y.Bm]).tocsr()
    R = sp.block_diag([tr.W, sp.identity(3 * s.nl)]).tocsr()
    x2, _, h2 = two.solve(A, C0, R, F, np.zeros((C0.shape[0], F.shape[1])), T=tr.T)
    en = lambda x: truth.nm(truth.mul(A, x.astype(LD)))
    use = x1 if max(h1['last']) <= max(h2['last']) else x2
    size = en(use)
    o['truth'] = dict(last1=h1['last'], last2=h2['last'], apart=(en(x1 - x2) / size).tolist(), rows=[tr.rowsize(x1).tolist(), tr.rowsize(x2).tolist()], least=tr.least)
    rf = tr.Ct @ (tr.q[:, None] * r.standard_normal((len(tr.q), 1)))
    kd = 1 / np.sqrt(Y.kd)[:, None]
    cen = np.array([l.x0 + l.h * l.md for l in Y.leaves])
    hy = Y.F.T @ (Y.Inc.T @ (cen @ np.array([.4, -.3, 1.]))[:, None])
    F = np.hstack([F, f0 + rf, f0 + hy * (100 * nr(kd * f0) / nr(kd * hy))])
    use = np.hstack([use, use[:, :1], use[:, :1]])
    size = np.r_[size, size[0], size[0]]
    x, bound, rw, why = s.solve(F / size.astype(float))
    e = en(x - use / size)
    o.update(loads=['white', 'local', 'smooth', 'slow', 'fast', 'press', 'heavy'], err=e.tolist(), bound=bound.tolist(), rows=rw.tolist(), my_rows=tr.rowsize(x).tolist(), refuse=why, needed=cg(s, s.T0T @ (F[:, :1] / float(size[0])), (use[:, :1] / size[0]).astype(float), A))
    good = np.array(o['truth']['apart'])[[0, 1, 2, 3, 4, 0, 0]]
    ok = e < 1e-8
    big = e > 1e-8 + 3 * good                                        # wrong whichever of the two is right
    m = slice(0, 6)
    o['verdict'] = 'refused' if why else 'MISS' if big[m].any() else 'held' if ok[m].all() else 'open'
    o['right_anyway'] = bool(why and ok[m].all())
    o['heavy_ok'] = bool(ok[6])
    if name.startswith('room'):                                      # control of the judge: the narrowest cut's balance left out of the direct solve; the answer must move
        k = int(np.argmin(tr.rowcap))
        y, h = truth.Truth(Y, A, drop=k).solve(F[:, :3], rounds=15)
        o['leak'] = dict(size=float(tr.rowcap[k]), moved=(en(y - use[:, :3]) / size[:3]).tolist(), last=h['last'])
    if opt.get('plain'):                                             # control: the chosen functions left out; it must miss, and say so
        C, CT, dg, Lc, k = s.C, s.CT, s.dg, s.Lc, s.nfix
        s.C, s.CT, s.dg = C[:, :k].tocsr(), C[:, :k].T.tocsr(), dg[:k]
        s.Lc = np.linalg.cholesky(s.Ec[:k, :k])
        y, bb, _, w2 = s.solve((F / size.astype(float))[:, [0, 3]])
        o['plain'] = dict(err=en(y - (use / size)[:, [0, 3]]).tolist(), bound=bb.tolist(), refuse=w2)
        s.C, s.CT, s.dg, s.Lc = C, CT, dg, Lc
    if opt.get('joined'):
        [p.free() for _, p in s.P]
        try:
            o['joined'] = joined(Y, A, (F / size.astype(float))[:, [0, 2]], (use / size)[:, [0, 2]].astype(float))
        except Exception as E:
            o['joined'] = dict(error=repr(E)[:200])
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
            o = dict(case=c, words=cases.scene(c)[2], verdict='broke', error=repr(E)[:300], where=traceback.format_exc()[-500:])
        o['seconds'], o['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        open(sys.argv[1], 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')
        print(json.dumps({k: v for k, v in o.items() if k not in ('mem', 'count')}, default=str), flush=True)
