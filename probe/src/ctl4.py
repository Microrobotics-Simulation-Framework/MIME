"""control of strong films with closed pockets: a comb flat over a floor, moved down; film law F = 12 / g^3 x integral of x^2 under the teeth, the rest falls like g. Also a cup over a floor and a box."""
import sys, time, numpy as np, ref, iface
from iface import *
room = wall(rect(0, 0, 9, 6))
def law(iv, g, c): return 12 / g ** 3 * sum(((b - c) ** 3 - (a - c) ** 3) / 3 for a, b in iv)
def one(name, s, iv, g, c, hs):
    for h in hs:
        t = time.time(); r = ref.rest(scene('', '', room, [s]), h); print('%-8s gap %g h %g: %.6e law %.6e ratio %.5f (ratio - 1) / gap %.2f; volume lost %.1e, res %.1e, n %d, %.0f s' % (name, g, h, r['R'][1, 1], law(iv, g, c), r['R'][1, 1] / law(iv, g, c), (r['R'][1, 1] / law(iv, g, c) - 1) / g, r['leak'], r['res'], r['n'], time.time() - t), flush=True)
hs = tuple(map(float, sys.argv[2].split(',')))
for g in map(float, sys.argv[1].split(',')):
    one('comb', comb((4.5, g + .6), 4, .25, .2, 1., .2), [(3.7 + .45 * i, 3.95 + .45 * i) for i in range(4)], g, 4.5, hs)
    one('cup', cup((4.5, g + .5), 1.4, 1., .2, np.pi), [(3.8, 4.), (5., 5.2)], g, 4.5, hs)
    one('box', box((4.5, g + .4), 1.6, .8), [(3.7, 5.3)], g, 4.5, hs)
