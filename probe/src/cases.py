"""Scenes of this test: rest scenes, driven and free paths, lines. python cases.py prints and checks them."""
import sys, copy, numpy as np, gen
from iface import *
SEED = gen.seed_from('e9235772f39dafd87726c016bf4d6b223e2368e7', 'second look')
NR = dict(films=8, slots=8, edges=6, thin=10, closing=7, births=6, rotor=5, posts=5, many=5)
REST = [(g, k) for g in NR for k in range(NR[g])]
DRIVEN = [('thin', 0), ('thin', 3), ('thin', 2), ('births', 2), ('births', 6), ('rotor', 0), ('rotor', 1), ('edges', 0), ('edges', 1), ('films', 0), ('films', 1), ('closing', 1), ('births', 3), ('posts', 0)]
def rest(n): g = [q for q in gen.GROUP if q[:2] == n[:2]][0]; return gen.one(SEED, g, int(n[3:]), False)
def nm(g, k, mv=False): return '%s%s%02d' % (g[:2], 'm' if mv else 'r', k)
RN = [nm(*z) for z in REST]
def area_(s): return area(np.array(s['rim'][0])) if s['rim'] else np.pi*s['disc'][2]**2
def freebies(k):
    """six bodies left to themselves under a constant load"""
    r = np.random.default_rng([SEED, 77, k]); w = wall(rect(0, 0, 9, 6)); c = (4.5+r.uniform(-.4, .4), 3.+r.uniform(-.3, .3)); u = lambda a: np.array([np.cos(a), np.sin(a)]); lg = gen.lg
    if k == 0: a = r.uniform(0, 3.1); S = [box(c, r.uniform(1.4, 2.4), lg(r, .03, .1), a)]; d = u(a+np.pi/2)            # plate, broadside
    if k == 1: a = r.uniform(0, 3.1); S = [box(c, r.uniform(1.4, 2.4), lg(r, .03, .1), a)]; d = u(a+r.uniform(.3, .9))   # plate, slanting
    if k in (2, 3):                                                                                                      # two bars, end to end; side by side
        t = lg(r, .05, .2); L = r.uniform(1.2, 1.8); g = lg(r, .05, .15); a = r.uniform(0, 6.28); d = u(a)
        S = [box((c[0]-(L+g)/2, c[1]), L, t), box((c[0]+(L+g)/2, c[1]+.2*t), L, t, 0., 1)] if k == 2 else [box((c[0], c[1]), L, t), box((c[0]+.4, c[1]+t+3*g), L, t, 0., 1)]
        if k == 3: d = u(r.uniform(-.3, .3))
    if k == 4: a = 1.2; q = r.uniform(.2, .5); th = r.uniform(0, 6); S = [poly([[a, 0], [-a, a*np.tan(q/2)*1.6], [-a, -a*np.tan(q/2)*1.6]], 0, c, th)]; d = u(th+r.uniform(-.4, .4))
    if k == 5: th = r.uniform(0, 1); S = [comb(c, 4, lg(r, .03, .1), r.uniform(.3, .5), .9, .15, th)]; d = u(th+r.uniform(0, 6))
    rho = [10., 100.][k % 2]; P = []; T = 1.5
    for s in S: m = rho*area_(s) if s['disc'] or k != 5 else rho*sum(area(np.array(q)) for q in s['conv']); e = np.ptp(np.array(s['rim'][0]), 0).max(); f = 8+4*m/T**2; P.append(dict(v=[0.]*3, a=[0.]*3, om=0., ph=0., free=dict(mass=m, inertia=m*e*e/12, load=(f*np.array([*d, 0.])).tolist())))
    return dict(scene('fr%02d' % k, 'free', w, S, P, rho, (), T), off=r.uniform(0, 1, 2).tolist(), off2=r.uniform(0, 1, 2).tolist())
def endon(k):
    """thin bodies pushed along their own length"""
    r = np.random.default_rng([SEED, 78, k]); w = wall(rect(0, 0, 9, 6)); t = gen.lg(r, .02, .1); a = 0. if k in (0, 3) else r.uniform(-.7, .7); c = np.array([4.2+r.uniform(-.3, .3), 3.+r.uniform(-.4, .4)]); L = r.uniform(1., 1.8); e = np.array([np.cos(a), np.sin(a)]); g = gen.lg(r, .02, .15)
    S = [box(c.tolist(), L, t, a)] if k < 2 else [box((c-e*(L+g)/2).tolist(), L, t, a), box((c+e*(L+g)/2).tolist(), L, t, a, 1)]
    return dict(scene('eo%02d' % k, 'endon', w, S, [dict(v=[*e.tolist(), 0.])]*len(S), [100., 10.][k % 2], (), 1.1), off=r.uniform(0, 1, 2).tolist(), off2=r.uniform(0, 1, 2).tolist())
MORE = ['thm06', 'thm09', 'thm12', 'thm15', 'thm05', 'thm08', 'bim10', 'bim14', 'bim18', 'bim22', 'rom02', 'rom03', 'eo00', 'eo01', 'eo02', 'eo03']
def path(n):
    if n[:2] == 'eo': return endon(int(n[2:]))
    if n[:2] == 'fr': return freebies(int(n[2:]))
    g = [q for q in gen.GROUP if q[:2] == n[:2]][0]; k = int(n[3:]); s = gen.one(SEED, g, k, True); s['rho'] = [10., 100.][(DRIVEN.index((g, k)) if (g, k) in DRIVEN else MORE.index(n)) % 2]; return s
PN = [nm(g, k, True) for g, k in DRIVEN]+['fr%02d' % k for k in range(6)]
def level(sc, l):
    """dt, steps: the fastest point moves 1/8, 1/32, 1/128 a step; free: 12, 48, 192 steps"""
    if l == 3: return 1/128, 56
    if 'free' in sc['paths'][0]: k = (12, 48, 192)[l]; return sc['travel']/k, k
    k = ((32, 128, 512) if sc['travel'] < .7 else (8, 32, 128))[l]; return 1/k, max(4, int(round(min(sc['travel'], 1.1)*k)))
# lines: all moving bodies of a scene are shifted together along a line of half a cell, 17 places; the number is the drag of body 0 in that direction
LINES = ['thm00', 'bim02', 'edm00', 'fim00', 'rom00', 'thm02']
def line(n):
    s = path(n); P = np.zeros((nbody(s), 3)); d = rate(s, 0.)[0]; d = d/np.hypot(*d[:2]) if np.hypot(*d[:2]) > 1e-9 else np.array([0., 0., 1.]); o = []
    for x in np.linspace(0, .5, 17): P[:] = x*d; o.append(scene('', '', s['wall'], placed(s, P), [dict(v=d.tolist())]*nbody(s), 1.))
    return o, d
def bare(sc): return dict({k: v for k, v in sc.items() if k not in ('least', 'tries', 'off', 'off2')}, name='', group='', travel=0., probe=[])
if __name__ == '__main__':
    print(SEED)
    for n in RN: s = rest(n); print(n, 'gap %.4f' % s['least'], nbody(s), nend(s))
    for n in PN+MORE:
        s = path(n); f = 'free' in s['paths'][0]; ts = (0.,) if f else np.linspace(0, level(s, 1)[0]*level(s, 1)[1], 33); print(n, s['rho'], nbody(s), nend(s), 'gap %.3f' % min(check(s, ts, 9e-3)[1]), check(s, ts, 9e-3)[0], 'steps', level(s, 1)[1], 'thick', [round(float(min(np.hypot(*(np.array(q)-np.roll(q, -1, 0)).T).min() for q in z['conv'])), 3) if z['conv'] else z['disc'][2] for z in s['solids']], [len(q) for z in s['solids'] for q in z['conv']][:3])
    for n in LINES: o, d = line(n); print(n, d.round(2), 'gap %.3f' % min(check(z, (0.,), 1e-3)[1][0] for z in o))
