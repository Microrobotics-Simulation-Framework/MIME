"""Third method: the older fitted triangle mesh (ref.py, two-step rule) on the cases of cas.py (straight strips, blocks, tails, joints; one body). python third.py OUT name:hf:amax:dt ..."""
import sys, json, time, numpy as np, ref, cas
def main(n, hf, am, dt):
    t0 = time.time(); C = cas.case(n); B = C['bodies'][0]; th, c = C['th'], C['c']; ax = np.array([np.cos(th), np.sin(th)]); ay = np.array([-ax[1], ax[0]]); loc = lambda x: np.stack([(x - c) @ ax, (x - c) @ ay], -1); w = B.get('w', B['a'] / 4)
    X, TF, parts, wall = ref.mesh([(('strip', dict(a=B['a'], b=B['b'], w=w)), c, th)], [C['L']] * 2, hf, am, [True]); TS, face, _ = parts[0]; m = loc(X[TS[:, :3]].mean(1)); G, lam = cas.moduli(C, 0, m); D = dict(c=c, Om=0., rho=B['rho'], face=face, TS=TS, rig=np.zeros(0, int), G=G, lam=lam, mass=0., inertia=0.); s = ref.Ref(X, TF, [D], wall, C['rhof'], C['mu'], cas.start(C), [np.zeros_like(X)]); W = s.B[0]['w0']; N = ref.N2; a = cas.load(C, 0, loc(np.einsum('qa,tac->tqc', N, X[TS])).reshape(-1, 2)).reshape(*W.shape, 2); f0 = np.zeros_like(X); np.add.at(f0, TS, B['rho'] * np.einsum('tq,qa,tqc->tac', W, N, a)); s.fext = lambda x, t: cas.beat(B, t) * f0; e = cas.ends(C, 0, m)
    def turn(k, x): T, q = TS[k], W[k]; g = lambda z: (lambda y: y - np.einsum('tq,tqc->c', q, y) / q.sum())(np.einsum('qa,tac->tqc', N, z[T])); y0, y = g(s.X0), g(x); return float(np.arctan2((q * (y0[..., 0] * y[..., 1] - y0[..., 1] * y[..., 0])).sum(), (q * (y0 * y).sum(-1)).sum()))
    row = lambda: [float(s.t), *[float(z) for z in s.read()[0][:5]], turn(e[:, 1], s.X) - turn(e[:, 0], s.X)]
    L = [row()]; d = dt / 32; ts = [0.]; stop = 'end'
    while d < dt * .999: ts.append(ts[-1] + d); d = min(dt, 1.3 * d)
    j = int(np.floor(ts[-1] / dt + 1e-9)) + 1; ts += [dt * j] * (dt * j - ts[-1] > .02 * dt) + [dt * i for i in range(j + 1, int(round(C['T'] / dt)) + 1)]
    for u, v in zip(ts[:-1], ts[1:]):
        try: s.step(v - u)
        except RuntimeError as q: stop = repr(q)[:80]; break
        L.append(row())
        if time.time() - t0 > 2700: stop = 'budget'; break
    return dict(third=n, hf=hf, dt=dt, stop=stop, log=L, nodes=s.n, seconds=time.time() - t0)
if __name__ == '__main__':
    res = []
    for a in sys.argv[2:]: n, *z = a.split(':'); o = main(n, *map(float, z)); res.append(o); json.dump(res, open(sys.argv[1], 'w')); print(a, o['stop'], len(o['log']), '%.0fs' % o['seconds'], np.round(o['log'][-1], 5).tolist(), flush=True)
