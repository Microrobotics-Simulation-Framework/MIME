"""filmx: wt3's Brenner (an_e/brenner.py) against block3's (an_b/brenner.py): lam, and the velocity at sample points (block3's frame:
wall z = 1 + eps, sphere at 0 moving -z; wt3's: the wall-normal coordinate zB from the wall, uz away from the wall, ur radial)"""
import os, sys, json, importlib.util, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUTF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, 'out', 'xbren.json')
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
E = load('bre', os.path.join(H, 'an_e', 'brenner.py')); B = load('brb', os.path.join(H, 'an_b', 'brenner.py'))
out = []
rng = np.random.default_rng(0)
for eps in (0.01, 0.001):
    lE = E.lam_series(eps)[0]; lB = B.lam(eps)
    d = rng.normal(size=(400, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; d[:, 2] = np.abs(d[:, 2])
    pts = []
    for r in (1.0 + 0.5 * eps, 1.3, 1.6, 2.0, 4.0):
        X = r * d; ok = X[:, 2] < 1 + eps - 1e-9; pts.append(X[ok])
    X = np.concatenate(pts); uB = B.Field(eps).vel(X)
    zB = 1 + eps - X[:, 2]; rho = np.hypot(X[:, 0], X[:, 1]); uz, ur = E.Brenner(eps, mu=1.0).velocity(zB, rho)
    urB = (uB[:, 0] * X[:, 0] + uB[:, 1] * X[:, 1]) / np.where(rho > 0, rho, 1)
    du = np.max(np.abs(np.c_[-uB[:, 2] - uz, urB - ur])) / np.max(np.abs(np.c_[uz, ur]))
    out.append(dict(eps=eps, lam_wt3=lE, lam_block3=lB, lam_rel=abs(lE / lB - 1), n_pts=len(X), vel_rel_max=float(du)))
    print(json.dumps(out[-1]), flush=True)
json.dump(out, open(OUTF, 'w'), indent=1)
