"""python fore2.py CODE SEED SCENE LEVEL [near=R froz=0|1] [march=1]: plane flow, at every place of a path: T = half the integral of the squared speed (times density) and J = dissipation of the flow at rest there (I), of the least of (rho/t |v|^2 + dissipation) with t = time since the start (B) and t = one step (A). CODE p or z.
near=R (z only): the full list of functions only in cells whose centre is within R of the moving body, the short list elsewhere; froz=1: list of the middle of the path; march=1: also the motion itself."""
import sys, json, gzip, os, time
import numpy as np
import gen, iface
from iface import pose, rate, placed
code, seed, name, lev = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]); kw = dict(near='', froz='0', march='0', every='1', far='A16', hop='0'); kw.update(q.split('=') for q in sys.argv[5:])
sc = next(s for s in gen.scenes(seed, True) if s['name'] == name); bare = {k: v for k, v in sc.items() if k not in ('name', 'group', 'travel', 'probe', 'least', 'tries', 'off', 'off2')}; bare.update(name='', group='', travel=0., probe=[])
dt, N = gen.steps(sc)[lev]; off = tuple(sc['off']); rho = sc['rho']; os.makedirs('out', exist_ok=True)
if code == 'p':
    import present
    def one(t, q, ts):
        S = present.space(bare, pose(bare, t), 1., off, rho); n = 2 * S.ns; o = []; f = np.arange(n); v0 = np.zeros(S.N); v0[n:] = q
        for T in ts:
            K = S.A if T is None else S.MM / T + S.A; v = v0.copy(); x, p = S.kkt(K, f)(-(K @ v)[f][:, None], -(S.B @ v)[:, None]); v[f] = x[:, 0]; o.append((.5 * float(v @ (S.M @ v)), float(v @ (S.A @ v)) + float(p[:, 0] @ (S.C @ p[:, 0]))))
        return o
else:
    import zpot, zpot_space as pot, zpot_kern as kn
    NEAR = [None, None]
    if kw['near']:
        full, cols, rad = pot.Space.__init__, kn.columns, float(kw['near']); keep = pot.sub_terms('S8', kw['far'])
        def dist(S, c):
            d = 1e9
            for s in S:
                if s['body'] < 0: continue
                if s['disc']: d = min(d, max(0., np.hypot(*(c - s['disc'][:2])) - s['disc'][2]))
                else:
                    P = np.asarray(s['rim'][0], float)
                    if iface.inpoly(P, [c])[0]: return 0.
                    for a, b in zip(P, np.roll(P, -1, 0)): u = np.clip((c - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1); d = min(d, float(np.hypot(*(a + u * (b - a) - c))))
            return d
        def init(s, sc_, bit, S, h, off_, *x, **k): NEAR[0] = NEAR[1] if kw['froz'] == '1' else S; memo.clear(); full(s, sc_, bit, S, h, off_, *x, **k)
        memo = {}
        def columns(H, B, bod, cen, num, nd, Nw, P, cells, h, tf, ta, tb, vel, r):
            C = cols(H, B, bod, cen, num, nd, Nw, P, cells, h, tf, ta, tb, vel, r); nt = len(tf); out = np.setdiff1d(np.arange(nt), keep)
            for m, c in enumerate(np.asarray(cells)):
                k = tuple(np.round(c, 9))
                if k not in memo: memo[k] = dist(NEAR[0], c) <= rad
                if not memo[k]: C[:, m * nt + out] = 0.
            return C
        pot.Space.__init__ = init; kn.columns = columns; NEAR[1] = placed(bare, pose(bare, dt * N / 2))
    B = zpot.alive_bits(bare)
    def one(t, q, ts):
        S = placed(bare, pose(bare, t)); o = []
        for T in ts:
            e = np.zeros(2)
            for bit, _ in B:
                sp = pot.Space(bare, bit, S, 1., off, rho_dt=0. if T is None else rho / T, keep=True); A = sp.level(); U = q[:, None] * 1.; f = zpot.Field(sp, A, pot.direct(A, U), U)
                for H, Bb, Nw, cc, c, P, W, wo in sp.memo: v = kn.field(H, Bb, sp.G.bod, sp.G.cen, sp.G.num, Nw, P, cc, 1., sp.tf, sp.ta, sp.tb, np.array([f.X[f.ix[y]] for y in c]), f.Z, f.U)[0]; e += [rho / 2 * W @ (v[0] ** 2 + v[1] ** 2), W @ (v[2] ** 2 + v[3] ** 2)]
            o.append(tuple(e))
        return o
if kw['hop'] == '1':
    t0 = time.time(); H = []; M = present if code == 'p' else zpot; x = {} if code == 'p' else dict(count=0, exact=True, tell=False)
    for k in range(N): r = M.path(bare, h=1., off=off, dt=dt, steps=1, t0=k * dt, **x); H.append(dict(k=k, P=float((np.asarray(r['F'])[0] * np.asarray(r['q'])[0]).sum()), K=float(r['K'][0]), Kw=float(r['Kw'][0]), Kd=float(r['Kd'][0]), D=float(r['D'][0])))
    fn = 'out/hop_%s_%s_l%d%s.json.gz' % (code, name, lev, '_n%s_%s' % (kw['near'], kw['far']) if kw['near'] else ''); gzip.open(fn, 'wt').write(json.dumps(dict(code=code, scene=name, lev=lev, dt=dt, rho=rho, kw=kw, hop=H))); print(fn, round(time.time() - t0), flush=True); sys.exit()
t0 = time.time(); out = dict(code=code, scene=name, lev=lev, dt=dt, N=N, rho=rho, kw=kw, rows=[]); fn = 'out/%s_%s_l%d%s.json.gz' % (code, name, lev, '_n%s_f%s_%s' % (kw['near'], kw['froz'], kw['far']) if kw['near'] else ''); w = lambda: gzip.open(fn, 'wt').write(json.dumps(out))
for k in range(0, N + 1, int(kw['every'])):
    t = k * dt; q = rate(bare, t).ravel(); I, Bq, Aq = one(t, q, (None, max(t, dt), dt)); out['rows'].append(dict(k=k, I=I, B=Bq, A=Aq))
w(); print(fn, 'energies', round(time.time() - t0), flush=True)
if kw['march'] == '1':
    r = zpot.path(bare, h=1., off=off, dt=dt, steps=N, t0=0., count=0, exact=True, tell=False); out['path'] = {k: np.asarray(r[k]).tolist() for k in ('t', 'F', 'q', 'K', 'Kw', 'Kd', 'D')}; w(); print('march', round(time.time() - t0), flush=True)
