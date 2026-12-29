"""python bend7.py OUT SEED FIRST LAST key=val,..: slotted blocks in a bent pose (the block of fresh scene s<n> of seed + 2, its rest shape bent .3 to 1.2 rad over its length); lines and print as score.py"""
import sys, scenes7, score, slot, numpy as np
from scenes7 import *
def get(seed, name, f=1., **kw):
    n = int(name[1:]); g = slot.geom(seed+2, n); r = np.random.default_rng([seed, 9000, n]); a = r.uniform(.3, 1.2)*r.choice([-1, 1]); mu = 10**r.uniform(2, 5); turn = np.pi*(a < 0); s = Shape(rot(g['P'], turn)); c, w, y = g['S'][0]      # the bend routine takes positive bends only: a bend the other way is the same block turned over
    P = lambda q: rot(q, -turn); b = foot.Foot(s, Bend(g['C'], g['th'], abs(a)/g['A']), mu, hb=.5*f, loc=f, seg=.08, **kw); return FScene([b], h=f, rho=g['rho'], off=g['off']), dict(kind='slot bent', gap=float(min(z[1] for z in g['S'])), mu=[float('%.3g' % mu)], rho=float('%.3g' % g['rho']), bend=round(float(a), 2)), opened(P, c, y, g['H']/2)
score.get = get
if __name__ == '__main__': a, z = int(sys.argv[3]), int(sys.argv[4]); score.main(sys.argv[1], int(sys.argv[2]), ['p%d' % n for n in range(a, z)], dict(v.split('=') for v in sys.argv[5].split(',')))
