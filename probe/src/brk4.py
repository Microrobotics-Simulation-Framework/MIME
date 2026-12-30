"""brk4.py DIR: aimed at form 1b's rule for inner corners"""
import sys, os, json, numpy as np, gen8
from brk import pl, tr, C, rigid, scene, box, disc, check, st
S = {}
def add(n, B, **k): S[n] = scene(n, 'brk', B, **k)
u = lambda a: np.array([np.cos(a), np.sin(a)])
def vee(deg, L=1.2, t=.3): h = np.radians(deg)/2; a, b = u(h), u(-h); na, nb = np.array([-a[1], a[0]]), np.array([b[1], -b[0]]); return np.array([[0, 0], L*b, L*b+t*nb, [-min(t/np.sin(h), .5), 0], L*a+t*na, L*a])[::-1]
for d in (30, 60, 120, 150, 170): P = vee(d); add('ve%d' % d, [pl(tr(P-[.4, 0], C, .3), 1e3)])
add('star5', [pl(C+st(5, .3, .9), 1e4)])
Ls = [[-.8, -.8], [.8, -.8], [.8, -.5], [-.5, -.5], [-.5, .8], [-.8, .8]]
add('L-tuck', [pl(tr(Ls, C, .3), 1e3), pl(tr(tr(box(.5, .4), (-.5+.03+.25, -.5+.03+.2)), C, .3), 'rigid')])
add('L-ball', [pl(tr(Ls, C, .3), 1e3), pl(tr(tr(disc(.25, 160), (-.5+.02+.25, -.5+.02+.25)), C, .3), 'rigid')])
base = [[-.8, -.8], [.8, -.8], [.8, -.5], [-.5, -.5], [-.8, -.5]]; arm = [[-.8, -.5], [-.5, -.5], [-.5, .8], [-.8, .8]]
for n, s, t in (('L-weld', 1e3, 1e3), ('L-foot', 1e6, 1e2), ('L-arm', 1e2, 1e6), ('L-foot3', 3e3, 1e2)): add(n, [pl(tr(base, C, .3), s), pl(tr(arm, C, .3), t)], welds=[[0, 1]])
add('T-weld', [pl(tr([[-.9, -.1], [-.12, -.1], [.12, -.1], [.9, -.1], [.9, .12], [-.9, .12]], C, .3), 1e3), pl(tr([[-.12, -.8], [.12, -.8], [.12, -.1], [-.12, -.1]], C, .3), 1e3)], welds=[[0, 1]])
add('stair', [pl(tr([[-.8, -.6], [.8, -.6], [.8, -.3], [.4, -.3], [.4, 0], [0, 0], [0, .3], [-.4, .3], [-.4, .6], [-.8, .6]], C, .3), 1e3)])
add('L-1e6', [pl(tr(Ls, C, .3), 1e6)])
if __name__ == '__main__':
    for k in S: json.dump(S[k], open(os.path.join(sys.argv[1], k+'.json'), 'w'), separators=(',', ':')); print(k, len(S[k]['loads']), *check(S[k]))
