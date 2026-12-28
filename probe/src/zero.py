"""density nought: both solves of the frozen rule against a slow solve written apart; and density 1e-6, 1e-3 near it. python zero.py"""
import json, numpy as np, leanb as L, scenes as Z, rul
rul.run('z.json', dict(scene='mov', rho='0', dt='.1', n='3', every='9')); r = json.load(open('z.json'))['rows']; sc = Z.scene('mov', 0); b = sc['bodies'][0]; w = 0.
for x in r:
    for t, F in ((x['tm'], x['F1']), (x['t'], x['F2'])):
        p = Z.pose(b, t); c, s = np.cos(p[2]), np.sin(p[2]); S = L.Space([np.array(sc['room']), np.array(b['shape'])@np.array([[c, s], [-s, c]])+p[:2]], [p[:2]], (.37, .21), 1., 0.); f = -S.solve(Z.rate(b, t).reshape(-1, 1))[1][:, 0]; w = max(w, abs(f-F).max()/abs(f).max())
print('density 0: worst difference to the slow solve', w)
for rho in ('1e-6', '1e-3'):
    rul.run('y.json', dict(scene='mov', rho=rho, dt='.1', n='3', every='9')); q = json.load(open('y.json'))['rows']; print('density', rho, 'force off', max(np.abs(np.array(x['F1'])-y['F1']).max()/np.abs(y['F1']).max() for x, y in zip(q, r)))
