"""brk2.py DIR: the same slot laid at other places and angles of the lattice; the sharp tip over a floor; hollow corners"""
import sys, os, json, numpy as np, gen8
from brk import pl, tr, C, body, rigid, scene, box, check, dist
S = {}
def slot(n, w, th, c, stiff=9.6e4, y=-.1): S[n] = gen8.make('slot', None, name=n, A=2., H=1.2, w=w, s=.2, y=y, c=tuple(c), th=th, stiff=stiff, rho=0.)
r = np.random.default_rng(77)
for i in range(6): slot('ps%d' % i, .027, .4, C+r.uniform(-.25, .25, 2))                        # only the place changes
for i, t in enumerate((0., np.pi/2, .2, .7854, 1.1, 2.5)): slot('pt%d' % i, .027, float(t), C)       # only the angle
for i, w in enumerate((.02, .024, .03, .035, .042, .06)): slot('pw%d' % i, w, 0., C)              # only the width, along the lattice
def L(n, t, stiff, th=.3, cell=1.6): S[n] = scene(n, 'brk', [pl(tr([[-.8, -.8], [.8, -.8], [.8, -.8+t], [-.8+t, -.8+t], [-.8+t, .8], [-.8, .8]], C, th), stiff)])
for i, (t, s) in enumerate(((.15, 1e3), (.3, 1e2), (.3, 1e5), (.6, 1e3))): L('L%d' % i, t, s)
def tee(n, stiff): S[n] = scene(n, 'brk', [pl(tr([[-.9, -.1], [-.12, -.1], [-.12, -.8], [.12, -.8], [.12, -.1], [.9, -.1], [.9, .12], [-.9, .12]], C, .3), stiff)])
tee('tee-1e3', 1e3)
th = np.linspace(0, 1, 13); arcn = [[-.5+.12-.12*np.sin(a*np.pi/2)-0, 0] for a in th]
f = .15; q = np.c_[-.5+f-f*np.cos(np.pi/2*th[::-1]), -.5+f-f*np.sin(np.pi/2*th[::-1])]; q = np.array([[-.5+f-f*np.sin(a), -.5+f-f*np.cos(a)] for a in np.linspace(0, np.pi/2, 27)]); S['L-round'] = scene('L-round', 'brk', [pl(tr(np.r_[[[-.8, -.8], [.8, -.8], [.8, -.5]], q, [[-.5, .8], [-.8, .8]]], C, .3), 1e3)])
def tip(n, g, th, s='rigid', near=0.):
    P = box(2., .8); P = tr(P, (0, 0), th); P = P+[C[0], g-P[:, 1].min()]; k = P[:, 1].argmin(); a, b = P[k-1], P[(k+1) % 4]; z = P[k]; t = .5**np.arange(1, 14)*.5; u = lambda e: z+(e-z)/np.hypot(*(e-z))*t[:, None]; i = np.roll(P, -k, 0); S[n] = scene(n, 'brk', [pl(np.r_[[z], u(i[1])[::-1], i[1:], u(i[3])], s)])      # places on both sides near the tip, so the judge's triangles see the gap
tip('tip-1e-5', 1e-5, .5); tip('tip-1e-4', 1e-4, .5); tip('tip-1e-3', 1e-3, .5); tip('tip-1e-2', 1e-2, .5); tip('tip2-1e-4', 1e-4, .15); tip('tip3-1e-4', 1e-4, .785)
if __name__ == '__main__':
    for k in S: json.dump(S[k], open(os.path.join(sys.argv[1], k+'.json'), 'w'), separators=(',', ':')); print(k, len(S[k]['loads']), *check(S[k]))
