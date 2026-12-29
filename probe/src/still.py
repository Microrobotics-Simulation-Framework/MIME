"""One tiny push from rest of a sheet already bent to an arc (no stored stress), in the worn grid of march3: work of each load against a stored truth (truth/SCENE.npz).
python still.py SCENE key=value ..   (pay=0: the old smooth continuation, lam 1e-9)"""
import sys, os, time, json, numpy as np, scene3 as sc
from march3 import March
kv = dict(v.split('=', 1) for v in sys.argv[2:] if '=' in v); ev = lambda k, d: eval(kv[k]) if k in kv else d
OPT = {k: ev(k, d) for k, d in dict(h=1., near=(.05, .15), n=5, nr=5, mh=.5, lam=1e-9, reach=1.5, ct=1e-8, pay=0.).items()}
def arc(S, OPT):
    """March whose one body stands on the scene's arc: map told by the exact places of the body's points; weights of the body times the arc's own volume ratio"""
    b = S['bodies'][0]; M = March(S, [1e6 if b['ratio'] == 'rigid' else float(b['ratio'])], S['al'], **dict(OPT, its=1)); B = M.m.bd[0]; c0 = np.array(b['c'])
    if b['kind'] == 'bent':
        r = lambda X: 1 - X[..., 2] / b['Rad']; B.c = B.X0 + B.c * 0; B.last = None; B.c = B.c + B.fit(sc.place(b, M.Xa) - c0 - M.Xa) + c0; B.last = None; M.R = [(k, l, X, w * r(X) if l else w) for k, l, X, w in M.R]; M.Va = M.Va * r(M.Xa); M.V = [M.Va]
    y = B.at(M.Xa)[0]; miss = np.abs(y - sc.place(b, M.Xa)).max() if b['kind'] == 'bent' else 0.; M.x = y; return M, miss
def least(M, reach=1.35):
    B = M.m.bd[0]; e = [np.linspace(-B.h[d] - reach * B.w, B.h[d] + reach * B.w, (81, 7, 41)[d]) for d in range(3)]; e[1] = e[1][e[1] >= 0]; Y = np.stack(np.meshgrid(*e, indexing='ij'), -1).reshape(-1, 3); return float(np.linalg.det(B.at(Y)[1]).min())
if __name__ == '__main__':
    S = sc.get(sys.argv[1]); M, miss = arc(S, OPT); print(sys.argv[1], OPT, 'map misses the body by %.1e' % miss, 'least ratio: one coat %.3f, 1.35 coats %.3f' % (least(M, 1.), least(M)), flush=True); L = S['loads']; z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'truth', sys.argv[1] + '.npz')); ref = np.diag(z['C']); out = {}
    import soft3; so = soft3.Model.solve; soft3.Model.solve = lambda m, **k: so(m, **{**k, 'itmax': 600})
    for j, l in enumerate(L):
        if l in ('push_y', 'spin_z', 'shear_xy', 'twist'): continue  # not mirror-symmetric in y: this march solves the symmetric half only
        t = time.time(); eps = 1e-6; x0 = M.x.copy(); f = lambda X, of, t: eps * sum(sc.force(p, x0) * ((X > np.array(p['box'][0]) - 1e-9) & (X < np.array(p['box'][1]) + 1e-9)).all(1)[:, None] for p in L[l])
        M.x = x0; M.v[:] = 0; M.F[:] = np.eye(3); M.u[:] = 0; M.g[:] = 0; M.old = None; M.t = 0; M.c = None
        try: _, r = M.share(2., True, f)
        except Exception as e: print(l, 'STOPS', repr(e)[:90], flush=True); out[l] = None; break
        M.x = x0; c = r['work'] / 2 / eps**2; e = 100 * (c / ref[j] - 1); out[l] = e; K, R, _ = M.third(2., 17); print(l, 'work %.6g truth %.6g off %+.2f %% | rubbing on the scattered net %+.1f %%' % (c, ref[j], e, 100 * (R / r['rub'] - 1)), {k: r[k] for k in ('N', 'npt', 'cgit', 'tim', 'vol', 'dmin')}, round(time.time() - t, 1), 's', flush=True)
    os.makedirs('out', exist_ok=True); json.dump(dict(args=sys.argv[1:], off=out, miss=miss), open('out/%s.json' % kv.get('tag', 'x'), 'w'))
