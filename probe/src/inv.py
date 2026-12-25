"""Does a SETTLED step turn an element inside out? Random violent starts; every step checked at the points.
inv.py SEED0 NSEED ; prints per setting: runs, steps, settled steps in which the least area ratio changes sign, unsettled steps, rises of settled steps"""
import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
from sol import Mesh, Body
s0, n = int(sys.argv[1]), int(sys.argv[2])
for sch in ('C2', 'C'):
    for K1 in ((0., .5) if len(sys.argv) < 4 else (.5,)):
        for inner in ((0., .1) if len(sys.argv) < 4 else (.1,)):
            for v in (4., 10., 25.):
                flip = bad = steps = rise = inv = 0; first = ''; worst = -1.
                for sd in range(s0, s0 + n):
                    rng = np.random.default_rng(sd); m = Mesh([np.linspace(0, 1, 3), np.linspace(0, .8, 3)], K=1., K1=K1); b = Body(m, .5, scheme=sch, tol=1e-12, maxp=120, start='0', inner=inner)
                    X = m.X; k = rng.normal(size=(2, 9)); P = np.stack([X[:, 0]**i * X[:, 1]**j for i in range(3) for j in range(3)], 1) * 2.; u = P @ k.T; u -= u.mean(0); u *= v / np.sqrt((u**2).sum(1).mean()); b.set_vel(u); E = E0 = b.energy()
                    for i in range(12):
                        try: ok = b.step(.05)
                        except Exception: bad += 1; break
                        steps += 1; bad += not ok
                        J = float(1 + b.e * b.strain(b.y)[2].min()) if np.isfinite(b.y).all() else np.nan; En = b.energy()
                        if ok and J < 0: flip += 1; first = first or f'seed {sd} step {i} J {J:.3f} passes {b.passes} dE {(En - E) / E0:.1e}'
                        if ok: worst = max(worst, (En - E) / E0)
                        if not ok or J < 0: break
                        E = En
                print(sch, 'K1', K1, 'inner', inner, 'v', v, '| runs', n, 'steps', steps, 'settled+inside out', flip, 'unsettled', bad, 'worst rise when settled %.1e' % worst, first, flush=True)
