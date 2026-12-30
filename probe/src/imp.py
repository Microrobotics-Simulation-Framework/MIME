"""mean outside force over each step from t0 (impulses kept by box3.py or axi.py): python imp.py t0 dt n comp REF.npz A.npz B.npz ... ; REF ran through, the others started at t0"""
import sys, json, numpy as np
t0, dt, n, c = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); o = {}
for k, f in enumerate(sys.argv[5:]):
    z = np.load(f)
    if 'rows' in z: r = z['rows']; t, J = r[:, 0], r[:, 7+c]
    else: t, J = z['t'], z['J']
    at = lambda q: 0. if k and abs(q-t0) < 1e-9 else float(J[np.abs(t-q).argmin()]) if np.abs(t-q).min() < 1e-7 else np.nan
    o[f] = [(at(t0+(i+1)*dt)-at(t0+i*dt))/dt for i in range(n)]
R = np.array(o[sys.argv[5]])
for f, v in o.items(): print('OUTSIDE %-22s' % f, np.round(v, 3), 'against the first, %', np.round(100*(np.array(v)/R-1), 2), flush=True)
json.dump(o, open('imp.json', 'w'))
