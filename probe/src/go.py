"""python go.py OUT.jsonl SEED I[,I..] SETS : each scene by the sets of the placement rule, judged by the fitted reference at two finenesses"""
import sys, json, time, traceback, resource, numpy as np, scipy.linalg as sla
import run2, hard, own, fe, look, rule2
def means(X, W, V):
    c = np.floor(X).astype(int); u, i = np.unique(c, axis=0, return_inverse=True); i = i.ravel(); w = np.bincount(i, W); return u, w, np.stack([np.stack([np.bincount(i, W * V[:, d, j]) / w for d in (0, 1)], 1) for j in range(V.shape[2])], 2)
def free(R, nb):
    """velocity and spin of each body when free, for each unit speed of each other body"""
    o = {}
    for b in range(nb):
        s = np.arange(3 * b, 3 * b + 3)
        for a in range(nb):
            if a != b: o['%d<%d' % (b, a)] = -np.linalg.solve(R[np.ix_(s, s)], R[np.ix_(s, [3 * a, 3 * a + 1])])
    return o
def score(K, R, M, Mr, w, u, f, nb):
    n = len(R); t = np.array([k for k in range(n) if k % 3 != 2]); r = {}; r['eF'] = run2.gen(K[np.ix_(t, t)], R[np.ix_(t, t)]); r['eall'] = run2.gen(K, R); r['dF'] = float(abs(np.diag(K) / np.diag(R) - 1)[t].max()); r['dT'] = float(abs(np.diag(K) / np.diag(R) - 1)[2::3].max())
    e = np.hypot(*np.moveaxis(M - Mr, 1, 0)) / np.maximum(np.hypot(*np.moveaxis(Mr, 1, 0)), 1.); q = np.where(w[:, None] > .01, e[:, t], 0); m = np.unravel_index(q.argmax(), q.shape); r['v0'] = float(q.max()); r['v0at'] = [*f.x(u[m[0]] + .5).tolist(), int(t[m[1]]), float(w[m[0]])]
    q = np.where(w[:, None] > .01, e, 0)[:, 2::3]; r['v0spin'] = float(q.max()); a, b = free(K, nb), free(R, nb); r['free'] = {k: [float(np.hypot(*(a[k] - b[k])[:2]).max()), float((np.hypot(*(a[k] - b[k])[:2]) / np.hypot(*b[k][:2])).max()), float(np.abs(a[k] - b[k])[2].max()), float(np.abs(b[k][2]).max())] for k in b}; return r
def one(seed, i, sets, lev=((.6, 3e-4), (.35, 5e-5))):
    case, pose, info = (own.scene(seed, i - 5000) if i >= 5000 else hard.scene(seed, i)); rec = dict(seed=seed, i=i, pose=pose, info=info, runs=[]); Z = []; nb = len(case['bodies'])
    for st in sets:
        try:
            Z.append(run2.solve(case, pose, st, 1.)); y = Z[-1][1]['scene']; L = look.Look(y.outline(), 1., y.num); Z[-1][0]['look'] = [*L.mark(rule2.leaves(y.C)), L.n, L.rough]
        except Exception as e: rec['runs'].append(dict(set=st, error=repr(e)[:200], tb=traceback.format_exc(limit=-3)[-400:]))
    if not Z: raise RuntimeError(rec['runs'][0]['tb'])
    q = max(range(len(Z)), key=lambda k: Z[k][0]['leaves']); o = Z[q][1]['ops']; s = Z[q][1]['scene']; X, W, mat = o.X, o.W, o.mat; x = s.f.x(X); R = []
    for f, c in lev: t = time.time(); F = fe.Ref(case, f, c); R.append((F.R, means(X, W, np.einsum("ncj,cd->ndj", F.val(x), s.f.Q)))); rec.setdefault('ref', []).append(dict(n=F.n, div=F.div, out=F.out, area=F.area, area2=float(W.sum()), sec=round(time.time() - t, 1), diag=np.diag(F.R).tolist())); del F
    (Ra, (_, _, Ma)), (Rb, (u, w, Mb)) = R; rec['refself'] = score(Ra, Rb, Ma, Mb, w, u, s.f, nb); rec['R'] = Rb.tolist()
    for r, z in Z:
        try: r.update(score(np.array(r['K']), Rb, means(X, W, run2.val(z, X, mat, z['sols'][''][0]))[2], Mb, w, u, s.f, nb))
        except Exception as e: r['error'] = repr(e)
        rec['runs'].append(r)
    return rec
def main():
    out, seed = sys.argv[1], int(sys.argv[2])
    for i in map(int, sys.argv[3].split(',')):
        try: rec = one(seed, i, sys.argv[4].split('/'))
        except Exception as e: rec = dict(seed=seed, i=i, error=repr(e), tb=traceback.format_exc(limit=-4), runs=[])
        open(out, 'a').write(json.dumps(rec) + '\n'); print(i, rec.get('info'), rec.get('error'), [(r['n'], r['sec'], r['out'], r['area'] - r['area2']) for r in rec.get('ref', [])], {k: rec['refself'][k] for k in ('eF', 'v0')} if 'refself' in rec else rec.get('tb'), flush=True)
        for r in rec['runs']: print('   ', {k: r.get(k) for k in ('set', 'leaves', 'levels', 'mark', 'look', 'ok', 'eF', 'eall', 'v0', 'v0at', 'wall', 'error')}, flush=True)
    print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
if __name__ == '__main__': main()
