"""Drag against an independent reference, and how the answer depends on the strengths."""
import sys, json, numpy as np
from geo import *; from one import *; from ref import drag


def pose(kind, sd):
    r = np.random.default_rng(500 + sd); U = r.uniform; c = (U(.42, .58), U(.42, .58))
    if kind == 'disc': R = U(.12, .18); return ('disc', c, R), disc(c, R, 96)
    if kind == 'ell': R, a, th = U(.14, .18), U(.5, .8), U(0, 3); return ('disc', c, R, a, th), disc(c, R, 96, a, th)
    if kind == 'box': p = box(c, U(.22, .34), U(.12, .2), U(.15, 1.4)); return ('poly', p), p
    if kind == 'plate': p = box(c, U(.3, .45), .02, U(.15, 1.4)); return ('poly', p), p


if __name__ == '__main__':
    out, kind, seeds, Ns, cfg = sys.argv[1:6]; res = []
    for sd in range(*map(int, seeds.split(':'))):
        s, p = pose(kind, sd); R, mis = drag([s], n=30, deg=26); R2, _ = drag([s], n=20, deg=22); spread = np.linalg.norm(R - R2) / np.linalg.norm(R); R = .5 * (R + R.T)
        for N in map(int, Ns.split(',')):
            for c in cfg.split(','):
                fm, g, gd = (c.split('/') + ['', ''])[:3]; g = float(g or .01); gd = float(gd) if gd else g
                k = dict(sv=100 * gd) if fm[0] == 'B' else {}
                f = run(N, [(1, p)], fm, g=g, gd=gd, cen=(.5, .5), nq=8, **k); e = f.R[:2, :2] - R
                res.append(dict(kind=kind, seed=sd, N=N, cfg=c, err=float(np.linalg.norm(e) / np.linalg.norm(R)), sgn=float(np.trace(e) / np.trace(R)), Ety=float(np.trace(f.Ety[:2, :2]) / np.trace(R)), ref=spread, mis=float(mis), res=float(f.res)))
                print(kind, sd, N, c, '%.2e %.2e tie %.1e ref %.0e' % (res[-1]['err'], res[-1]['sgn'], res[-1]['Ety'], spread), flush=True)
        json.dump(res, open(out, 'w'))
