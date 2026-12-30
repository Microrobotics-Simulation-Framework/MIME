"""area of the pieces and the moved field's energy against its old energy, with and without cuts at the old lines"""
import numpy as np, time, rule; from run9 import form
from two import *
s = form('box', .5, L=(12, 12), rho=100., rb=0., tip=0.); at = lambda t: np.array([4.45 + t, 5.05, .3 * 0 + 0 * t]); rate = lambda t: np.array([1., 0, 0])
for old in ('no', 'faces', 'all'):
    t0 = time.time(); s.images = rule.oldlines(s, at, rate, 0., .05, old) if old != 'no' else None; (x, y, w), o = s.points(at(.05)); s.images = None; print(old, s.pieces, len(x), 'area - exact %.1e' % (w.sum() + o[2].sum() - 144 + 3.2), 'least weight %.1e' % w.min(), 'sec %.1f' % (time.time() - t0))

import sys
for old in ('no', 'faces', 'all'):
    O = rule.march(s, .05, .15, lambda t: np.array([4.45 + t, 5.05, 0.]), lambda t: rate(t), old=old)
    for r in O: print(old, 't %.2f F %.6f sums %.2e loss1 %.2e book %.0e W %.3f' % (r['t'], r['F'][0], r['sums'], r['loss1'], r['book'], r['W']))
