"""bad.py: is the smooth distance right at the form's own points? python bad.py SCENE ..."""
import sys, os, importlib, numpy as np, warnings; f3 = importlib.import_module(os.environ.get("FORM", "form3j")); from scene3 import Scene3
warnings.filterwarnings('ignore')
for n in sys.argv[1:]:
    S = Scene3('scenes3/%s.json' % n); F = f3.Form(S, 1.); x, w, lab, own, xf = F.points(); k = w > 0; x, w, lab, own = x[k], w[k], lab[k], own[k]; near = np.min([b.dist(x) for b in F.b], 0); print(n, F.__class__.__module__, len(x), 'points; within 1e-6 of a surface, outside:', ((near < 1e-6) & (lab == -1)).sum(), ' sum of w %.12f' % w.sum()); k = (near < 1e-3)&(near > 0); r = np.random.default_rng(0); j = np.flatnonzero(k); j = r.choice(j, min(len(j), 150000), replace=False); j = np.unique(np.r_[j, r.choice(len(x), 30000), r.permutation(np.flatnonzero(near < 1e-7))[:100000]]); x, w, lab, own = x[j], w[j], lab[j], own[j]; print('  looked at', len(j))
    for i, b in enumerate(F.b):
        m = np.flatnonzero(lab != b.i); s = b.S5(x[m]); p = b.dist(x[m]); d = np.sign(s[0])*np.abs(s[0])**(-1/3); q = d/p; ok = q > .99
        bad = ~(q > .99) | ~(q < 50); print('  body %d %-6s negative %d, d < .99 plain %d, d > 50 plain %d; weight of bad %.2e; q range of the rest %.3f %.3f' % (i, S.bodies[i].name, (s[0] <= 0).sum(), ((s[0] > 0) & (q < .99)).sum(), (q > 50).sum(), w[m][bad].sum(), q[~bad].min(), q[~bad].max()))
        # slopes: |grad d| of a sane mean distance is near 1
        g = np.linalg.norm(b.d(x[m])[1:4], axis=0); print('     |grad d| over 3: %d, nan %d' % ((g > 3).sum(), np.isnan(g).sum()))
        for j in np.flatnonzero(bad)[:6]:
            z = b.inv(x[m][j:j+1])[0]; print('     x own %s |x|-half %s plain %.3g  S %.3g  d %.3g  owner %d lab %d w %.1e' % (np.round(z, 4), np.array2string(np.abs(z)-b.half, precision=2), p[j], s[0, j], d[j], own[m][j], lab[m][j], w[m][j]))
