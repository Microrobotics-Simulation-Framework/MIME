"""Can the worn grid move a BENT (or twisted) body without straining it?   python push.py key=value
do='pull': as in the older probe: no stored stress, pulled at speed 1 along d by a firm spring; slopes left.
do='best': the grid's best copy of a known motion u*, slopes g* (stiff in strain error, firm in speed error): shift, turn, or 'wave' = the bend itself travelling (exact bends of bend.py, exact slopes); error of slopes against g*, per unit rms speed.
six=0: without the body's own six flows."""
import sys, time, numpy as np, scene3 as sc, soft3
from march3 import March, Place
from bend import bent
kv = dict(v.split('=', 1) for v in sys.argv[1:]); ev = lambda k, d: eval(kv[k]) if k in kv else d
half = ev('half', (2., 1., .15)); G = ev('G', 1e6); do = kv.get('do', 'pull'); Place.six = bool(ev('six', 1)); T = .04 if do == 'pull' else 1e-3; q_ = .04 / T; kind = kv.get('kind', 'bend'); c0 = np.array([4., 3. + .01 * (kind == 'twist'), 3])
t0 = time.time(); M = March(dict(name='s', room=[8., 6., 6.], bodies=[sc.box('s', 1, c0, half)]), [G * q_], .1 / q_, None, h=ev('h', 1.), near=ev('near', (.15,)), n=ev('n', 4), nr=ev('nr', 4), mh=ev('mh', .5), its=1, ct=ev('ct', 1e-10)); B = M.m.bd[0]; so = soft3.Model.solve; soft3.Model.solve = lambda m, **k: so(m, shift=ev('shift', 1e-10), **{**k, 'itmax': ev('itmax', 200)})
X, V = M.Xa, M.Va / M.Va.sum(); k = np.pi / 2
def shape(X, K, ph=.7):
    if kind == 'bend': return bent(X, K, k, ph)
    a = K * X[:, 0]; return np.stack([X[:, 0], np.cos(a) * X[:, 1] - np.sin(a) * X[:, 2], np.sin(a) * X[:, 1] + np.cos(a) * X[:, 2]], 1)      # K = turn per length
rms = lambda a: float(np.sqrt(V @ (a**2).reshape(len(a), -1).sum(1)))
for K in ev('K', (0., .5)):
    B.c = B.X0 + B.fit(shape(X, K) - X) + c0; B.last = None; M.x, J, _ = B.at(X); miss = np.abs(M.x - c0 - shape(X, K)).max(); M.kap = ev('kap', 1e3); M.old = None; M.t = 0; M.c = None; n = len(X); print(kv, 'K', K, 'map miss %.1e' % miss, 'least ratio %.3f' % np.linalg.det(J).min(), flush=True)
    for mo in ([None] if do == 'pull' else ev('mo', ('x', 'z', 'turn', 'wave'))):
        M.c = None
        if mo is None: U = np.tile(np.array(ev('d', (1., 0, 0))), (n, 1)); gs = np.zeros((n, 3, 3)); M.u[:] = 0; M.g[:] = 0; M.F[:] = np.eye(3)
        else:
            if mo in 'xyz': U = np.tile(np.eye(3)['xyz'.index(mo)], (n, 1)); gs = np.zeros((n, 3, 3))
            elif mo == 'turn': W = np.array([[0, 0, 1.], [0, 0, 0], [-1, 0, 0]]); U = (M.x - c0) @ W.T; gs = np.tile(W, (n, 1, 1))
            else:
                d, e = 1e-2, 5e-3; vel = (lambda X: (shape(X, K, .7 + d) - shape(X, K, .7 - d)) / (2 * d)) if kind == 'bend' else (lambda X: (shape(X, K + d) - shape(X, K - d)) / (2 * d)); U = vel(X); dU = np.stack([(vel(X + e * i) - vel(X - e * i)) / (2 * e) for i in np.eye(3)], 2); gs = dU @ np.linalg.inv(J); tr = np.trace(gs, axis1=1, axis2=2); gs = gs - tr[:, None, None] * np.eye(3) / 3
            M.u, M.g = U.copy(), gs.copy(); M.F = np.eye(3) - T / 2 * gs
        M.told = lambda x, t: U; x0, F0 = M.x, M.F; t1 = time.time(); M.share(T, mo is not None, lambda X, of, t: 0 * X); Z = M.m2; M.x = x0; e = M.g - gs; s = (e + e.transpose(0, 2, 1)) / 2; r = rms(U); ss = (gs + gs.transpose(0, 2, 1)) / 2
        print('  ', mo or 'pull', 'mean speed', np.round(V @ M.u, 4), 'speed miss %.2e | slopes left rms %.2e worst %.2e | strain part rms %.2e | true strain %.2e trace %.1e' % (rms(M.u - U) / r, rms(e) / r, np.sqrt((e**2).sum((1, 2)).max()) / r, rms(s) / r, rms(ss) / r, 0 if mo != 'wave' else np.abs(tr).max()), 'N', Z.N, 'rounds', Z.it, 'left %.1e' % Z.res, 'gain', '%.8g' % Z.E[-1][0], 'sec %.0f' % (time.time() - t1), flush=True)
