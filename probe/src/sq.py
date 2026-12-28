"""python sq.py h SEED K [KIND] [weak]: body that can be squeezed, five loads, sealed room. Against own truth. weak = control: body's viscosity 3 % off"""
import sys, time, numpy as np, tru, core, kit
from core import Field
from laws.viscosity import Viscosity
from laws.volume import Volume
from laws.given import Given
from core.opt import OPT
OPT.update({a[4:].split('=')[0]: float(a.split('=')[1]) for a in sys.argv if a[:4] == 'opt:'}); d0 = [a for a in sys.argv if a[:4] == 'opt:']; sys.argv = [a for a in sys.argv if a[:4] != 'opt:']; t0 = time.time(); h, seed = float(sys.argv[1]), int(sys.argv[2]); K = None if sys.argv[3] == 'const' else float(sys.argv[3]); weak = 'weak' in sys.argv; kd = [a for a in sys.argv[4:] if a != 'weak']; S = kit.Scene(seed, *kd); g = S.g; mu = float(np.exp(g.uniform(0, np.log(100)))); c = S.c; e = kit.turn(np.eye(2), g.uniform(0, 3)); z = 0.
Fs = [lambda X: np.stack([1+0*X[:, 0], 0*X[:, 0]]), lambda X: np.stack([0*X[:, 0], 1+0*X[:, 0]]), lambda X: -4*(X-c).T, lambda X: 4*np.outer(e[0], (X-c)@e[1]), lambda X: 4*np.stack([-(X-c)[:, 1], (X-c)[:, 0]])]
laws = [[Viscosity(1.)], [Viscosity(mu*(1.03 if weak else 1))]+([Volume(K)] if K else [])+[Given('force', (lambda f: lambda q: f(q.x))(f), i) for i, f in enumerate(Fs)]]
o = core.solve(dict(room=S.room, polys=[S.P], laws=laws, fields=[Field('v', 'flow', ('force',), net='volume rate')], cases=5), h, tuple(S.shift*h)); W = o.F[:, :5].T@o.Z[:, :5]
R = [tru.Flow(S.room, [S.P], q, gap=S.gap).solve([1., mu], [None, K], lambda X, t: np.stack([f(X).T*(t == 1)[:, None] for f in Fs], 2)) for q in (.6, .4)]; f = R[1]; d = dict(h=h, seed=seed, kind=S.kind, gap=S.gap, mu=mu, K=sys.argv[3], weak=weak, N=o.sp.N, work_pct=kit.r3(100*(np.diag(W)/np.diag(f.W)-1)), mix_pct=100*kit.worst(W, f.W), truth_moves_pct=kit.r3(100*(np.diag(R[0].W)/np.diag(f.W)-1)), W=[float('%.12g' % x) for x in np.diag(W)])
if K:
    X, p, w = f.press(1); D = o.value('v', X, 1, 'slope')[:5]; A = -K*(D[:, :, 0, 0]+D[:, :, 1, 1]).T; p2 = R[0].press_at(X, 1); m = lambda p: p-(w@p)/w.sum()
    n = lambda y: np.sqrt(w@y**2); p = m(p); A = m(A); b = np.floor((X-S.c)@np.linalg.svd(X-S.c, full_matrices=False)[2].T/.35).astype(int); b = np.unique(b, axis=0, return_inverse=True)[1].ravel(); av = lambda y: np.stack([np.bincount(b, w*y[:, j])/np.bincount(b, w) for j in range(5)], 1); vb = np.bincount(b, w); d['block_pressure_pct'] = kit.r3(100*np.sqrt(vb@(av(A)-av(p))**2/(vb@av(p)**2))); d['blocks'] = len(vb); d['opt'] = d0; d['truth_pressure_moves_pct'] = kit.r3(100*n(m(p2)-p)/n(p)); d['pressure_pct'] = kit.r3(100*n(A-p)/n(p)); d['pressure_sign'] = kit.r3((w@(A*p))/(w@p**2)); d['div_share'] = kit.r3(n(p)/K/np.sqrt((D**2).sum((2, 3))@w))
d['sec'] = round(time.time()-t0, 1); kit.say(d)
