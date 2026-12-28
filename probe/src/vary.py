"""a light thin bar in heavy still water (body density 1), one setting changed at a time. python vary.py opt/opt/.."""
import sys, ast, bench, cl, mscene as ms
sc = bench.scene('v', [bench.body(1.85, .061, (3., 2.), 0., 0., ms.mat(1., rho=1.))], a=24., rho=1000.); r = bench.ref(sc, .6)
for o in sys.argv[1].split('/'):
    d = {k: ast.literal_eval(v) for k, v in (x.split('=') for x in o.split(',') if x)}; f = cl.solve(sc, 1., **d); z = bench.score(sc, f, r); print(o or 'S', z['single'], z['mix'], z['near'], f.info['unknowns'], flush=True)
    if not o:
        import numpy as np
        X = np.array([[3., 2.], [3., 2.0305], [3., 2.034], [3., 2.04], [3., 2.06], [3., 2.15], [3., 2.4], [3.9, 2.02], [3.93, 2.], [3.96, 2.], [4.05, 2.], [4.3, 2.]]); a, b = f.flow(X)[0], np.array([z[0] for z in [None] if z]) if 0 else None; R_ = __import__('mref').Ref(sc, .6).flow(X)[0]; print(np.c_[X, a, R_].round(5))
