"""brk5.py DIR: small bodies of several sizes, thin parts, rows of joined bodies"""
import sys, os, json, numpy as np, gen8
from brk import pl, tr, C, rigid, scene, box, disc, check
S = {}
def add(n, B, **k): S[n] = scene(n, 'brk', B, **k)
for R in (.1, .2, .35): add('disc-%g' % R, [pl(tr(disc(R, 160), C), 'rigid')])
for a in (.2, .4): add('box-%g' % a, [pl(tr(box(a, .7*a), C, .5), 'rigid')])
add('rod', [pl(tr(box(1., .02), C, .5), 'rigid')]); add('two-specks', [pl(tr(disc(.05, 128), C), 'rigid'), pl(tr(disc(.05, 128), C+[.11, .003]), 'rigid')])
q = lambda x0, x1, s, h=.3: pl(tr([[x0, -h], [x1, -h], [x1, h], [x0, h]], C, .3), s)
add('link', [q(-1.05, -.35, 'rigid'), q(-.35, .35, 30.), q(.35, 1.05, 'rigid')], welds=[[0, 1], [1, 2]])
hd = lambda x0, x1, s: pl(tr([[x0, -.3], [x1, -.3], [x1, -.05], [x1, .05], [x1, .3], [x0, .3]] if x1 < 0 else [[x0, -.3], [x1, -.3], [x1, .3], [x0, .3], [x0, .05], [x0, -.05]], C, .3), s)
add('link-thin', [hd(-1.05, -.35, 'rigid'), q(-.35, .35, 1e3, .05), hd(.35, 1.05, 'rigid')], welds=[[0, 1], [1, 2]])
add('tail-thin', [pl(tr([[-.5, -.3], [0, -.3], [0, -.01], [0, .01], [0, .3], [-.5, .3]], C, .3), 'rigid'), pl(tr([[0, -.01], [1.2, -.01], [1.2, .01], [0, .01]], C, .3), 1e5)], welds=[[0, 1]])
add('whisker', [pl(tr([[-.6, -.4], [.6, -.4], [.6, .4], [.1, .4], [.1, .9], [.07, .9], [.07, .4], [-.6, .4]], C, .3), 1e4)])
if __name__ == '__main__':
    for k in S: json.dump(S[k], open(os.path.join(sys.argv[1], k+'.json'), 'w'), separators=(',', ':')); print(k, len(S[k]['loads']), *check(S[k]))
