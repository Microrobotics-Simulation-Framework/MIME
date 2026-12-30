"""brk7.py DIR: small things of every kind, for the size law of form 1c"""
import sys, os, json, numpy as np
from brk import pl, tr, C, rigid, scene, box, disc, check
S = {}
def add(n, B, **k): S[n] = scene(n, 'brk', B, **k)
ell = lambda s: np.array([[0, 0], [3, 0], [3, 1], [1, 1], [1, 3], [0, 3.]])*s
add('tiny-L', [pl(tr(ell(.06), C, .4), 'rigid')]); add('tiny-L-soft', [pl(tr(ell(.06), C, .4), 100.)])
q = lambda x0, x1, s, h=.05: pl(tr([[x0, -h], [x1, -h], [x1, h], [x0, h]], C, .3), s)
add('tiny-weld', [q(-.1, 0., 'rigid'), q(0., .1, 30.)], welds=[[0, 1]])
add('tiny-near', [pl(tr(box(.1, .07), C, .5), 'rigid'), pl(tr(disc(.05, 96), C+[.115, .0]), 100.)])
t = 2*np.pi*np.arange(3)/3; add('cluster', [pl(tr(disc(.06, 96), C+.09*np.array([np.cos(a), np.sin(a)])), s) for a, s in zip(t, ('rigid', 'rigid', 100.))])
if __name__ == '__main__':
    for k in S: json.dump(S[k], open(os.path.join(sys.argv[1], k+'.json'), 'w'), separators=(',', ':')); print(k, len(S[k]['loads']), *check(S[k]))
