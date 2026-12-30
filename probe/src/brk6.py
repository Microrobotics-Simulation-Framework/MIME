"""brk6.py DIR: how the outline is written down (number of sides, uneven, jittered, extra points), bumps, waves, near self-contact: for a law that reads the outline"""
import sys, os, json, numpy as np, gen8
from brk import pl, tr, C, rigid, scene, box, disc, check
S = {}; r = np.random.default_rng(5)
def add(n, B, **k): S[n] = scene(n, 'brk', B, **k)
for n in (40, 160, 640): add('soft-%d' % n, [pl(C+disc(.7*np.sqrt(np.pi/(n/2*np.sin(2*np.pi/n))), n), 100.)]); add('rig-%d' % n, [pl(C+disc(.7*np.sqrt(np.pi/(n/2*np.sin(2*np.pi/n))), n), 'rigid')])
t = np.sort(np.r_[2*np.pi*np.arange(80)/80, r.uniform(0, 2*np.pi, 80)]); t = t[np.r_[True, np.diff(t) > 1e-3]]; add('uneven', [pl(C+.7*np.c_[np.cos(t), np.sin(t)], 100.)])
t = 2*np.pi*np.arange(320)/320
for j in (1e-4, 5e-4): q = .7+j*r.standard_normal(320); add('jitter-%g' % j, [pl(C+q[:, None]*np.c_[np.cos(t), np.sin(t)], 100.)])
def edge(f, n=160, A=.8, H=.5): x = np.linspace(A, -A, n+1); return np.r_[[[-A, -H], [A, -H]], np.c_[x, H+f(x)]]
add('bump', [pl(tr(edge(lambda x: .02*np.exp(-(x/.25)**2)*(1-(x/.8)**2)), C, .3), 300.)]); add('dent', [pl(tr(edge(lambda x: -.02*np.exp(-(x/.25)**2)*(1-(x/.8)**2)), C, .3), 300.)])
add('wavy', [pl(tr(edge(lambda x: .05*np.sin(np.pi*x/.2), 240), C, .3), 300.)]); add('wavy-fine', [pl(tr(edge(lambda x: .012*np.sin(np.pi*x/.05), 640), C, .3), 300.)])
x = np.linspace(-.8, .8, 33)[1:-1]; add('box-points', [pl(tr(np.r_[[[-.8, -.6]], np.c_[x, 0*x-.6], [[.8, -.6], [.8, .6]], np.c_[x[::-1], 0*x+.6], [[-.8, .6]]], C, .3), 100.)])
def ring(g, Ro=.9, Ri=.6): a = g/2/Ri; b = g/2/Ro; f = lambda R, p, q, n: C+R*np.c_[np.cos(np.linspace(p, q, n+1)), np.sin(np.linspace(p, q, n+1))]; return np.r_[f(Ro, b, 2*np.pi-b, 140), f(Ri, 2*np.pi-a, a, 140)]
add('claw-.02', [pl(ring(.02), 1e3)]); add('claw-.002', [pl(ring(.002), 1e3)])
if __name__ == '__main__':
    for k in S: json.dump(S[k], open(os.path.join(sys.argv[1], k+'.json'), 'w'), separators=(',', ':')); print(k, len(S[k]['loads']), *check(S[k]))
