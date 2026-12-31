"""rimjump.py: a body's fade that has not reached nought at the grid's rim (the fade read from the way function, the rim laid by the plain distance). Slow flow, triangle beside a disc, gap .1. The disc's fade is untouched."""
import weakrest as w, rule, numpy as np
from rule import *
old = rule.fade
for lev in (0, 1):
    for end in (.34, .50, .56, .64):                           # the triangles' grid ends at way .50
        def fields_fade(D, lim, k=[0]): k[0] += 1; return old(D, (.10, .34) if k[0] % 2 else (min(.1, end - .24), end))     # first call: disc, second: triangles
        rule.fade = fields_fade; p = Pair(*scene('ptri', .1, 0., lev), lev); O = w.ownmat(p); o = w.solve(p, 0., '1e-6', O, cond=True); base = o['R'] if end == .34 else base
        z = (end - .24 if end < .34 else .1); q = (.5 - .1) / (end - .1); f = 1 - q**3 * (10 - 15 * q + 6 * q * q) if q < 1 else 0
        print('level %d fade ends at way %.2f, left at the rim %.3f: forces off by %s %%, condition %.0e, area %.6f' % (lev, end, f, np.round(100 * (o['R'] / base - 1), 2), o['cond'], p.area), flush=True)
