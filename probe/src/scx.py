"""attack scenes by name. at rest: scx-0-KIND_a_b..; marches: scy-0-KIND_g_mu_a"""
import math, numpy as np
from mscene import *
def rest_(n):
    k, *p = n.split('_'); p = [float(x) for x in p]
    if k == 'hinge': return scene(n, PLAIN, [(drop(bar(3, 0, 1.8, .2, math.radians(p[0])), 0.), mat(p[1]))])                         # one corner stands on the floor: a wedge of fluid, the body may rock
    if k == 'film': return scene(n, PLAIN, [(bar(3, p[0]+.2, 1.6, .4), mat(p[1]))])
    if k == 'plate': return scene(n, PLAIN, [(bar(3, p[0]+.025, 1.8, .05), mat(p[1]))])
    if k == 'twostiff': return scene(n, PLAIN, [(bar(2.6, 1.9, .8, .4), mat(p[0])), (bar(3.4, 1.9, .8, .4), mat(p[1]))])
    if k == 'stack': a = math.radians(p[0]); return scene(n, PLAIN, [(bar(3, 1.3, 2.4, .4), mat(1.)), (rot(np.array([[3, 1.5], [4.2, 1.5], [4.2, 1.7], [3, 1.7]]), a, (3, 1.5)), mat(p[1]))])         # a stiff bar standing on a soft block by one corner of the block's top
    if k == 'lens':                                                       # squeezed lens: sides, thickness, lam / mu
        import sown; return scene(n, PLAIN, [(rot(sown.lens(int(p[0]), 1.8, p[1]), .7)+[3, 2.2], mat(2., lam=2.*p[2]))], [1])
    if k == 'ring': P = rot(disc(0, 0, 1., int(p[0])), .4); q = np.hypot(*(np.roll(P, -1, 0)-P).T).sum(); l = p[3] if len(p) > 3 else None; return scene(n, PLAIN, [(P*p[1]/q+[3, 2.2], mat(p[2], lam=l))], [1] if l else [])      # ring_sides_length of outline_mu[_lam]
    raise KeyError(n)
class Any(dict):
    def __missing__(s, n): return rest_(n)
def rest(seed): return Any()
class March(dict):
    def __missing__(s, n):
        k, g, mu, a = n.split('_'); g, a = float(g), float(a); v = g/5; m = mat(None if mu == 'r' else float(mu), rho=a*v); o = []; P = bar(3, 2*g+.4, 1.6, .8); th = .3
        for i in range(12):                                                 # pushed down for 5 steps over told places, then the push stops (off) or turns sideways (side)
            y = min(i+1, 5)*v; x = max(i-4, 0)*v*(k == 'side'); s = scene(n, PLAIN, [(P+[x, -y], m)], fluid=mat(1., rho=a*v), a=1/v, noload=True); f = [0., -12*(1.6/(2*g-y))**3] if i < 5 else [20., 0.] if k == 'side' else None
            s['drive'] = [dict(loads(np.array(s['bodies'][0]['poly']), m, 0)[0], f0=(rot([f], th)[0]/1.28).tolist())] if f else []; o.append(s)
        return o
def paths(seed): return March()
