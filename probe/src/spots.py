"""python spots.py OUT SEED I N SETS : one scene at N random places on the lattice; the truth of the forces does not depend on the place"""
import sys, json, numpy as np, hard, own, run2, fe, look, rule2
out, seed, i, n = sys.argv[1], *map(int, sys.argv[2:5]); case, pose, info = own.scene(seed, i - 5000) if i >= 5000 else hard.scene(seed, i); R = fe.Ref(case, .5, 1e-4).R; t = np.array([k for k in range(len(R)) if k % 3 != 2]); S = R[np.ix_(t, t)]
for st in sys.argv[5].split('/'):
    r = np.random.default_rng(1); o = []; m = 0
    for k in range(n):
        q, z = run2.solve(case, (*r.random(2), r.random() * np.pi / 2), st, 1.); K = np.array(q['K'])[np.ix_(t, t)]; o.append(100 * max(map(abs, run2.gen(K, S)))); y = z['scene']; m += look.Look(y.outline(), 1., y.num).mark(rule2.leaves(y.C))[0] > 0
    rec = dict(seed=seed, i=i, fam=info['fam'], set=st, worst=np.round(sorted(o)[::-1], 2).tolist(), marked=m); open(out, 'a').write(json.dumps(rec) + '\n'); print(rec, flush=True)
