"""March n - 1 steps, then place the body at the n-th pose moved by tiny amounts along its path, from the same old flow. The lattice is set
so that at the n-th pose the foremost point of the body lies exactly on the edge of a half cell. Also volume: divergence, jump of the flow
between half cells, slip.   python nudgem.py SCENE n out"""
import json, os, sys
import numpy as np
os.environ['NL'] = '4,1'
import mv3, scenes
name, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
s = scenes.scene(name); rho, dt = s['rho'], s['dt']; half = np.array(s['body']['half']); sc = mv3.Scene(('box', s['room']['hi']), ('box', s['body']['half']))
c, R = scenes.pose(s, n * dt); front = (c + np.abs(R) @ half)[0]; org = [((front - .25) % .5) - .5, 0., 0.]; U = np.concatenate(scenes.rate(s, 0.)); d = np.array(s['path']['d']); res = dict(scene=name, org=org, rows=[])


def go(c, R, al, old):
    q = mv3.System(sc, 1., org, c, R, al, old); S = q.solve(); return q, S[:6, :6] @ U + S[:6, 6]


q, F = go(*scenes.pose(s, 0.), 0., None); q.X[:, :, 6] = 0; old = q.flow(U)
for i in range(1, n): q, F = go(*scenes.pose(s, i * dt), rho / dt, old); old = q.flow(U); print(i, np.round(F, 4), flush=True)
fl = old; b = scenes.pose(s, (n - 1) * dt); g = np.random.default_rng(1); v = dict(div=0., div_points=0, jump=0., slip_body=0., slip_room=0., volume_error=q.vol - sc.vol)
for a in mv3.half_boxes(sc, 1., np.array(org)):
    lo = np.array(org) + np.array(a) / 2 + .25; X = np.clip(lo + .5 * g.random((60, 3)), 1e-9, np.array(s['room']['hi']) - 1e-9); X = X[~sc.inside(X, *b)]
    X = X[((X > lo + 2e-6) & (X < lo + .5 - 2e-6) & (X > 2e-6) & (X < np.array(s['room']['hi']) - 2e-6)).all(1) & ~np.any([sc.inside(X + 1e-6 * z_, *b) for z_ in np.r_[np.eye(3), -np.eye(3)]], 0)] if len(X) else X
    if len(X): D = sum(fl.at(X + 1e-6 * np.eye(3)[i], a)[:, i] - fl.at(X - 1e-6 * np.eye(3)[i], a)[:, i] for i in range(3)) / 2e-6; v['div'] = max(v['div'], float(np.abs(D).max())); v['div_points'] += len(X); v['slope'] = max(v.get('slope', 0.), float(np.abs(fl.at(X, a)[:, 3:]).max()))
    for i in range(3):
        X = np.clip(lo + .5 * g.random((40, 3)), 1e-9, np.array(s['room']['hi']) - 1e-9); X[:, i] = lo[i] + .5; e = list(a); e[i] += 1
        if X[0, i] < s['room']['hi'][i]: X = X[~sc.inside(X, *b)]; v['jump'] = max(v['jump'], float(np.abs(fl.at(X, a)[:, :3] - fl.at(X, tuple(e))[:, :3]).max())) if len(X) else v['jump']
def at(X): Q = np.floor((X - org) * 2 - .5).astype(int); return np.array([fl.at(x[None], tuple(k))[0, :3] for x, k in zip(X, Q.tolist())])
z = g.random((1500, 3)) * 2 - 1; f = g.integers(0, 3, 1500); z[np.arange(1500), f] = np.where(g.random(1500) < .5, 1, -1) * (1 + 1e-9); v['slip_body'] = float(np.abs(at((z * half) @ b[1].T + b[0]) - U[:3]).max())
z = g.random((1500, 3)); z[np.arange(1500), f] = np.where(g.random(1500) < .5, 1e-9, 1 - 1e-9); v['slip_room'] = float(np.abs(at(z * np.array(s['room']['hi']))).max())
res['volume'] = v; print(v, flush=True)
json.dump(res, open(out, 'w'))
