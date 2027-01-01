"""places.py: does a rule with fewer points make the force jump from place to place? The same step from the same old flow, all bodies led over a quarter cell in small ways, 25 points against few. python places.py OUT.json SCENE POINT MARCH PLACES"""
import sys, json, numpy as np, form as fo, scene10 as sc, fast
out, name, pt, k, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); d = sc.load(name); rho = d['rho'][pt]; F = fo.Form(d['room'], d['bodies'], rho, d['mu'], n=64 if pt == 'HARD' else 32); M = fast.make(['share']).March(F, d['q0'], sc.pose(d), sc.rate(d), alarm=False)
for i in range(k): h = M.advance(.05)
P, V, t0 = M.pose, M.rate, M.t; mv = np.array([np.any(z) for z in d['move']['V']]); way = np.random.default_rng(3).normal(size=(len(mv), 3)); way /= abs(way).max(); way[~mv] *= .3; res = {g: [] for g in (10, 6, 4)}; X = np.linspace(0, .02 if name in ('faces', 'pair') else .25, n)
if name in ('faces', 'pair'): way[:, 1:] = 0
for e in X:
    for g in res: F.degree = g; M.pose = lambda t: P(t)+e*way*min(1., (t-t0)/.05); M.rate = lambda t: V(t)+e*way/.05*(t < t0+.05-1e-9); res[g].append(M.step(.05, M.pose(t0+.05), M.rate(t0+.05))['force'].tolist())
a = {g: np.array(r) for g, r in res.items()}; size = abs(a[10]).max(); o = dict(scene=name, point=pt, places=n, size=float(size), swing=float(np.ptp(a[10], 0).max()/size), **{'off_%d' % g: float(abs(a[g]-a[10]).max()/size) for g in (6, 4)}, **{'step_%d' % g: float(abs(np.diff(a[g]-a[10], axis=0)).max()/size) for g in (6, 4)}); print(o); json.dump(dict(o, Y=res, X=X.tolist()), open(out, 'w'))
