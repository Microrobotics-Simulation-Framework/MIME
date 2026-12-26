"""gen2.py SEED(hex): the harder set, added to poses.json and scenes.json: small ball at the wall, small box over a slab, thin plate, parallel slabs"""
import sys, json, math, numpy as np
from gen import *
def hard(kind, gap, r):
    U = r.uniform; cav = Ellipsoid(np.zeros(3), RC); d = np.array([0, 0, -1.])
    if kind in ('small_ball', 'thin_plate'):
        if kind == 'small_ball': p = Ellipsoid(np.zeros(3), U(.12, .3)); l = float(p.r[0])
        else: a = U(0, 2 * np.pi); p = Box(np.zeros(3), [U(.9, 1.3), U(.8, 1.1), U(.02, .05)], rot([math.cos(a), math.sin(a), 0], np.radians(U(8, 25)))); l = 1.
        b, mid = push_to_gap(Body([p.moved(np.array([U(-.5, .5), U(-.5, .5), 0]))], length=l), cav, d, gap); return [b.parts[0]], [l], mid, mid / np.linalg.norm(mid), 0
    A = Box([0, 0, -.7], [1.5, 1.4, .4])
    if kind == 'small_box': B = Box([U(-1, 1), U(-.9, .9), -.5], U(.12, .3, 3), rotation(r)); l = .3
    else: B = Box([U(-.3, .3), U(-.3, .3), -.4], [U(.7, .9), U(.6, .75), U(.25, .4)], rot([0, 0, 1], U(0, 3))); l = 1.
    B, y, x, g = bring(A, B, np.array([0, 0, 1.]), gap); assert abs(g / gap - 1) < 5e-3; mid = .5 * (x + y) if kind == 'small_box' else np.array([B.c[0], B.c[1], -.3 + gap / 2]); return [A, B], [1., l], mid, np.array([0, 0, -1.]), 1
if __name__ == '__main__':
    seed = int(sys.argv[1], 16); P, S = json.load(open('poses.json')), json.load(open('scenes.json')); k = 0
    for ik, kind in enumerate(('small_ball', 'small_box', 'thin_plate', 'slabs_flat')):
        for ig, g in enumerate((.1, .03, .01)):
            for i in range(2): r = np.random.default_rng([seed, 100 + ik, ig, i]); ps, ls, mid, n, m = hard(kind, g, r); pt = points(ps, m, mid, n, r); put(P, S, 'd%02d' % k, kind, g, ps, ls, mid, n, m, pt, rotation(r), r.random(3) - .5); k += 1
    json.dump(P, open('poses.json', 'w')); json.dump(S, open('scenes.json', 'w')); print(len(P), {k: [sum(x is not None for x in q) for q in v['points']] for k, v in P.items() if k[0] == 'd'})
