"""Can the worn grid shift a BENT body without straining it? Body bent by the exact map of bend.py, no stored stress, pulled at speed 1 along x (or z) by a weak spring, very stiff: slopes left in the body.  python push.py key=value"""
import sys, numpy as np, scene3 as sc
from march3 import March
from bend import bent
kv = dict(v.split('=', 1) for v in sys.argv[1:]); ev = lambda k, d: eval(kv[k]) if k in kv else d
half = ev('half', (2., 1., .15)); G = ev('G', 1e6); T = .04; M = March(dict(name='s', room=[8., 6., 6.], bodies=[sc.box('s', 1, (4, 3, 3), half)]), [G], .1, None, h=ev('h', 1.), near=ev('near', (.15,)), n=ev('n', 4), nr=ev('nr', 4), mh=ev('mh', .5), its=1, ct=ev('ct', 1e-10)); B = M.m.bd[0]; import soft3; so = soft3.Model.solve; soft3.Model.solve = lambda m, **k: so(m, shift=ev('shift', 1e-10), **{**k, 'itmax': ev('itmax', 200)})
for K in ev('K', (0., .5)):
    B.c = B.X0 + B.fit(bent(M.Xa, K, np.pi / 2, .7) - M.Xa) + np.array([4., 3, 3]); B.last = None; M.x = B.at(M.Xa)[0]; d = np.array(ev('d', (1., 0, 0))); M.told = lambda x, t: np.tile(d, (len(x), 1)); M.kap = ev('kap', 1e3); M.u[:] = 0; M.g[:] = 0; M.F[:] = np.eye(3); M.old = None; M.t = 0; M.c = None
    M.share(T, False, lambda X, of, t: 0 * X); Z = M.m2; V = M.Va / M.Va.sum(); um = V @ M.u; e = np.sqrt(V @ (M.g**2).sum((1, 2))) / np.linalg.norm(um); print(kv, 'K', K, 'mean speed', np.round(um, 4), 'slopes left, rms %.2e worst %.2e (a speed of 1)' % (e, np.sqrt((M.g**2).sum((1, 2)).max())), 'rounds', Z.it, 'left %.1e' % Z.res, 'gain by round', [float('%.6g' % v[0]) for v in Z.E[::max(1, len(Z.E) // 8)]], flush=True)
