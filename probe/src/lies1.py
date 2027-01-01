"""lies.py H "FILE:NAME" POINT DT RULE N OUT: the same told scene with the discs' grids laid at N other angles (a disc is the same at every angle: the whole spread is the grid's)"""
import sys, json, numpy as np, march as mc
PA, TE = int(sys.argv[8]), float(sys.argv[9]); H, (f, n), P, dt, rule, N = float(sys.argv[1]), sys.argv[2].split(':'), sys.argv[3], float(sys.argv[4]), sys.argv[5], int(sys.argv[6]); D = json.load(open(f))[n]; r = np.random.default_rng(3); O = []
for k in range(N):
    d = json.loads(json.dumps(D))
    for i, b in enumerate(d['bodies']):
        if 'R' in b and k: d['q0'][i][2] += float(r.uniform(0, 6.28))
    try: o, S = mc.told(d, d['rho'][P], dt, H, rule, PA, TE, P == 'HARD'); O.append(o['F'])
    except SystemExit as e: O.append(str(e)); print('STOPPED', k, e)
    json.dump(dict(t=o['t'], F=O), open(sys.argv[7], 'w'))
A = np.array([a for a in O if not isinstance(a, str)]); m = A.mean(0); j = [i for i in range(A.shape[2])]; s = np.abs(m).max(0); print('spread, % of largest (each number):', (100*(A.max(0)-A.min(0)).max(0)/np.maximum(s, 1e-9)).round(3), 'rms', (100*A.std(0).max(0)/np.maximum(s, 1e-9)).round(3), 'size', s.round(3), 'runs', len(A))
