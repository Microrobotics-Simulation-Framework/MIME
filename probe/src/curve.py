"""curved and tilted films, five gaps a kind: disc over a floor (radius .9 and .35), two discs, tilted box over a floor, turned 0 or .4"""
import numpy as np, gen
from iface import *
GAP = (.1, .03, .01, .003, .001)
def one(k):
    j, i = divmod(k, 5); g = GAP[i]; r = np.random.default_rng([77, j]); w = gen.room()
    if j == 0: S = [gen.bring(w, [], disc((4.3, 3.), .9), (0, -1), g)]
    elif j == 1: S = [gen.bring(w, [], disc((4.6, 3.), .35), (0, -1), g)]
    elif j == 2: a = disc((3.2, 3.1), .8); S = [a, gen.bring(w, [a], disc((7., 3.3), .6, 1), (-1, 0), g)]
    else: S = [gen.bring(w, [], box((4.4, 3.), 2., .8, .04), (0, -1), g)]
    sc = scene('cu%d%d' % (j, i), 'curved', w, S)
    if j in (1, 2): sc = turned(sc, .4)
    return dict(sc, least=g, tries=0, off=r.uniform(0, 1, 2).tolist(), off2=r.uniform(0, 1, 2).tolist())
def scenes(): return [one(k) for k in range(20)]
