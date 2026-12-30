"""brk3.py DIR: third set, drawn after the first two were read"""
import sys, os, json, numpy as np, gen8
from brk import pl, tr, C, body, rigid, scene, box, disc, check, bent
S = {}
def add(n, B, **k): S[n] = scene(n, 'brk', B, **k)
add('dumbbell', [pl(tr([[-.9, -.4], [-.25, -.4], [-.25, -.05], [.25, -.05], [.25, -.4], [.9, -.4], [.9, .4], [.25, .4], [.25, .05], [-.25, .05], [-.25, .4], [-.9, .4]], C, .3), 300.)])
a = .18; add('cross', [pl(tr([[-a, -.9], [a, -.9], [a, -a], [.9, -a], [.9, a], [a, a], [a, .9], [-a, .9], [-a, a], [-.9, a], [-.9, -a], [-a, -a]], C, .3), 100.)])
add('span', [pl(tr(box(7.94, .8), (4., 3.)), 100.)])
add('speck', [pl(tr(disc(.05, 96), C), 'rigid')]); add('speck-box', [pl(tr(box(.1, .07), C, .5), 'rigid')]); add('speck-soft', [pl(tr(box(.1, .07), C, .5), 100.)])
add('fill', [pl(tr(disc(2.85, 400), (4., 3.)), 'rigid')])
q = lambda x0, x1, s, h0=-.3, h1=.3: pl(tr([[x0, h0], [x1, h0], [x1, h1], [x0, h1]], C, .3), s); add('chain3', [q(-1.05, -.35, 1e3), q(-.35, .35, 3.), q(.35, 1.05, 1e5)], welds=[[0, 1], [1, 2]])
Ls = [[-.8, -.8], [.8, -.8], [.8, -.5], [-.5, -.5], [-.5, .8], [-.8, .8]]; add('L-dense', [pl(tr(Ls, C, .3), 1e3, rho=2000.)], rho=2000.); add('L-rigid', [pl(tr(Ls, C, .3), 'rigid')])
nd = [[-.9, -.08], [.9, 0], [-.9, .08]]; add('needle', [pl(tr(nd, C, .3), 'rigid')]); add('needle-soft', [pl(tr(nd, C, .3), 1e4)])
add('heavy', [pl(tr(box(1.4, .8), C, .3), 30., rho=2000.)])
add('twoL', [pl(tr(Ls, C, .3), 1e3), pl(tr(np.array(Ls)*.8*[-1, -1]+[.25, .25], C, .3), 100.)])
if __name__ == '__main__':
    for k in S: json.dump(S[k], open(os.path.join(sys.argv[1], k+'.json'), 'w'), separators=(',', ':')); print(k, len(S[k]['loads']), *check(S[k]))
