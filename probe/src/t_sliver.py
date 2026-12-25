"""a cut cell with a sliver child, fading.  args: out"""
import sys, json, numpy as np
from lev1d import Line, theta_of
N = 16; H = 1.0 / N; rec = []
for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10):
    for side in ('right child sliver', 'left child sliver'):
        c = 8
        wall = c * H + (0.5 + eps) * H if side[0] == 'r' else c * H + eps * H
        ln = Line(N, wall=wall)
        row = []
        for t in (0.0, 1e-8, 1e-4, 1e-2, 0.1, 0.5, 0.9, 0.99, 1 - 1e-4, 1.0):
            th = np.zeros(N); th[c] = t; th[c - 1] = t
            try:
                o = ln.step(0.5, th, 'fade', cond=True)
                row.append((t, float(o['F']), float(o['condA']), float(o['minS']), float(o['rowp'])))
            except Exception as e:
                row.append((t, float('nan'), float('nan'), float('nan'), str(e)[:40]))
        rec.append(dict(eps=eps, side=side, row=row))
        print('eps %.0e %s' % (eps, side)); print('   theta: F, condA, minS, parent row'); [print('   %-8g %.10e %.2e %.2e %s' % q) for q in row]
        sys.stdout.flush()
json.dump(rec, open(sys.argv[1], 'w'))
