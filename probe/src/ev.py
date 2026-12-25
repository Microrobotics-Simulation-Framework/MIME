"""a lattice line passes a pole of a body: jump of each arm; python ev.py case gap h place-of-line axis out"""
import sys, json, numpy as np, fo, cases, run
k, g, h, xp, ax, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]; sc = cases.C[k](g); r1 = run.ref(sc, g, 0); R = r1.resist(**fo.ARMS['S3']); o = []; D = fo.ARMS['D']
for d in (-1e-2, -1e-3, -1e-4, -1e-6, -1e-8, -1e-10, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2):
    X = fo.lines(sc.L[ax], h, 0.); X = X - X[np.argmin(abs(X - xp))] + xp + d; X = np.concatenate([[X[0] - h], X, [X[-1] + h]]); X = X[(X > -h) & (X < sc.L[ax] + h)]
    Y = fo.lines(sc.L[1 - ax], h, .43); r = fo.Rig(sc, *((X, Y) if ax == 0 else (Y, X)), h); l = [d, int(r.nb)]
    for q in (fo.ARMS['U'], D, dict(D, eps=1e-13), dict(D, eps=1e-10), dict(D, deg=2), fo.ARMS['S']):
        try: l += [round(float(100 * z), 3) for z in fo.spread(r.resist(**q), R)]
        except Exception as e: l += [None, None]
    print(k, g, h, l, flush=True); o.append(l); json.dump(o, open(out, 'w'))
