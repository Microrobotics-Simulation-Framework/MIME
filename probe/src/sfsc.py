"""scenes of this seat. sf_two_ANG_MUA_MUB: two wedges with one tip and one side in common, a sliver of fluid of 10 degrees left when ANG > 260 (as r6atc's); sf_lens_N_T_LAM: squeezed lens of N sides; sf_pair_G[_c]: two rigid boxes, one over the other, gap G (0 touches; c: upper one turned, touching with a corner); sf_floor_G: a rigid box over the floor"""
import math, numpy as np, arcsc
from mscene import *
def pie(c, deg, r, turn): k = max(2, int(math.ceil(deg/60))); a = turn+np.radians(np.linspace(0, deg, k+1)); return np.concatenate([[c], np.asarray(c)+r*np.stack([np.cos(a), np.sin(a)], 1)])
def get(n):
    k, *p = n.split('_')[1:]; f = [float(x) for x in p if x[0] in '0123456789.']
    if k == 'two': a = f[0]; b = min(350-a, 90.) if a > 200 else 180.-a if a < 160 else 60.; return scene(n, PLAIN, [(pie([3, 2.2], a, .8, .2), mat(f[1])), (pie([3, 2.2], b, .8, .2-math.radians(b)), mat(f[2]))])
    if k == 'lens': return scene(n, PLAIN, [(rot(arcsc.lens(int(f[0]), 1.8, f[1]), .7)+[3, 2.2], mat(2., lam=2.*f[2]))], [1])
    if k == 'pair': B = bar(3.2, 1.9+f[0]+.3, 1.2, .6); B = B if 'c' not in p else rot(B, .35, (3.2, 2.2)); B = B+[0, 1.9+f[0]-B[:, 1].min()]; return scene(n, PLAIN, [(bar(2.9, 1.65, 1.6, .5), mat(None)), (B, mat(None))])
    if k == 'floor': B = bar(3.2, .3, 1.2, .6); B = rot(B, .35) if 'c' in p else B; return scene(n, PLAIN, [(drop(B, f[0]), mat(None))])
    if k == 'three': return scene(n, PLAIN, [(bar(2.6, .8, .8, .6), mat(None)), (bar(3.4, .8, .8, .6), mat(None)), (bar(3., 1.35, 1.2, .5), mat(None))])
