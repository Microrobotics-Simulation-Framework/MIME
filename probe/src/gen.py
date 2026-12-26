"""Seeded scenes, one generator a group. NOT to be opened by a builder. python gen.py SEED prints a summary; scenes(seed) gives the list."""
import sys, json, copy, hashlib, numpy as np
from iface import *
GROUP = ('films', 'slots', 'edges', 'thin', 'closing', 'births', 'long', 'rotor', 'posts', 'many')
REST0 = dict(films=12, slots=12, edges=8, thin=10, closing=8, births=6, long=0, rotor=6, posts=6, many=10)          # first set, 78
PATH0 = dict(films=2, slots=2, edges=3, thin=3, closing=3, births=4, long=2, rotor=3, posts=3, many=4)             # first set, 29
REST = {k: 3*v for k, v in REST0.items()}; PATH = {k: 2*v for k, v in PATH0.items()}                               # 234 and 58
X, Y = 9., 6.
def lg(r, a, b): return float(10**r.uniform(np.log10(a), np.log10(b)))
def u2(a): return np.array([np.cos(a), np.sin(a)])
def shifted(s, d):
    s = copy.deepcopy(s); d = np.asarray(d, float); f = lambda p: (np.asarray(p, float).reshape(-1, 2)+d).tolist(); s['ref'] = f([s['ref']])[0]; s['rim'] = [f(p) for p in s['rim']]; s['conv'] = [f(p) for p in s['conv']]
    if s['disc']: s['disc'] = f([s['disc'][:2]])[0]+[s['disc'][2]]
    return s
def clear(w, S): return check(scene('', '', w, S, [{}]*(1+max(s['body'] for s in S))))[1][0]
def bring(w, S, s, d, g, far=8.):
    """solid s moved along d from where it is until its least gap to wall and S is g (it must start clear)"""
    d = np.asarray(d, float)/np.hypot(*d); f = lambda z: clear(w, S+[shifted(s, z*d)]); lo, hi = 0., None
    if f(0) <= g: raise ValueError('starts too near')
    for z in np.arange(.05, far, .05):
        if f(z) <= g: hi = z; break
        lo = z
    if hi is None: raise ValueError('meets nothing')
    for _ in range(60): m = (lo+hi)/2; lo, hi = (m, hi) if f(m) > g else (lo, m)
    return shifted(s, lo*d)
def blunt(r, body=0, c=(4.5, 3.), size=(.6, 1.2), al=False):
    a = r.uniform(*size); th = 0. if al else r.uniform(0, 2*np.pi); k = r.integers(3)
    if k == 0: return disc(c, a, body)
    if k == 1: return box(c, 2*a, 2*a*r.uniform(.35, 1), th, body)
    n = int(r.integers(3, 6)); z = np.sort((np.arange(n)+r.uniform(-.2, .2, n))*2*np.pi/n); return poly(a*np.stack([np.cos(z), np.sin(z)], 1), body, c, th)
def plate(r, body=0, c=(4.5, 3.), al=False, t=(.01, .1), L=(1., 2.6)): return box(c, r.uniform(*L), lg(r, *t), 0. if al else r.uniform(0, np.pi), body)
def far(s): return max(np.hypot(*(p-np.array(s['ref']))) for q in s['conv'] for p in np.array(q)) if s['conv'] else s['disc'][2]+np.hypot(s['disc'][0]-s['ref'][0], s['disc'][1]-s['ref'][1])
def unit(sc, times):
    """scale the driven motions so that the fastest point ever has speed 1"""
    m = max(np.hypot(*rate(sc, t)[k][:2])+abs(rate(sc, t)[k][2])*far([s for s in sc['solids'] if s['body'] == k][0]) for t in times for k in range(nbody(sc)))
    for p in sc['paths']: p['v'] = [x/m for x in p['v']]; p['a'] = [float(x) for x in p['a']]; p['om'] /= m
    sc['travel'] *= m if sc['group'] in ('long', 'rotor', 'closing', 'posts') else min(m, 1.6/sc['travel'])                  # the same way through space
    return sc
def rho(r): return float(r.choice([10., 100.]))
def room(): return wall(rect(0, 0, X, Y))


def films(r, k, mv):
    g = lg(r, 1e-3, .1) if not mv else lg(r, .01, .1); al = k % 2 == 0; w = room(); c = [r.uniform(3, 6), 3.]; pr = []
    if mv:
        s = [box(c, r.uniform(1.6, 2.6), r.uniform(.8, 1.4), 0. if k % 2 else r.uniform(.005, .05)), disc(c, r.uniform(.6, 1.))][k % 2 if r.random() < .5 else 0]; s = bring(w, [], s, (0, -1), g); return w, [s], [dict(v=[float(r.choice([-1, 1])), 0, 0])], 1.1, []
    j = k % 4
    if j == 0: S = [bring(w, [], blunt(r, 0, c, al=al), (0, -1), g)]
    elif j == 1: S = [bring(w, [], box(c, r.uniform(1.6, 2.8), r.uniform(.6, 1.6), float(r.choice([0, r.uniform(.002, .1)]))), (0, -1), g)]; p = np.array(S[0]['rim'][0]); pr = [((p[0]+p[1])/2*[1, .5]).tolist(), [float(p[0, 0]+.05), float(p[0, 1]/2)]]
    elif j == 2: a = shifted(blunt(r, 0, (3.2, 3.), al=al), (0, r.uniform(-.5, .5))); S = [a, bring(w, [a], blunt(r, 1, (7., 3.)), (-1, r.uniform(-.1, .1)), g)]
    else: a = bring(w, [], box((4., 2.5), r.uniform(1.6, 2.4), .8, 0.), (0, -1), g); S = [a, bring(w, [a], blunt(r, 1, (4.4, 4.6), (.5, .9)), (0, -1), lg(r, 1e-3, .1))]
    return w, S, None, 1., pr
def slots(r, k, mv):
    w0 = lg(r, .01, .4) if not mv else lg(r, .04, .3); t = lg(r, .03, .8); x = r.uniform(4., 5.); y = r.uniform(1.6, 4.); j = k % 3
    if j < 2 or mv:                                               # both sides of the room are open, so that what drives the fluid must pass the slot
        if mv: w0 = lg(r, .08, .3); t = lg(r, .03, .4)
        w = ledges(X, Y, [(x, x+t, y, 'low'), (x+(r.uniform(-.5, .5)*t if j else 0), x+t, Y-y-w0, 'up')], [LEFT(Y), RIGHT(X, Y)])
        if mv: g = r.uniform(.1, .2); L = r.uniform(.6, 1.); s = box((x-L/2-r.uniform(1.4, 1.7), Y/2+r.uniform(-.3, .3)*g), L, Y-2*g, 0.)      # nearly fills the room's height, moves towards the slot
        else: s = bring(w, [], blunt(r, 0, (1.7, y+r.uniform(-.6, .6)), (.5, .9)), (1, 0), r.uniform(.15, .8))
        return w, [s], [dict(v=[1., 0, 0])] if mv else None, 1.1, [[x+t/2, y+w0/2], [x+t/2, y+w0/4]]
    n = int(r.integers(2, 5)); a = r.uniform(.1, .35); w = room(); s = bring(w, [], comb((4.5, 3.), n, r.uniform(.05, .35), a, r.uniform(.6, 1.2), .3), (0, -1), lg(r, 3e-3, .1)); p = np.array(s['rim'][0]); m = (p[1]+p[4])/2; g = p[1, 1]
    return w, [s], None, 1., [[float(m[0]), float(g/2)], [float(m[0]), float(g+.05)], [float(m[0]), float(g+.4)]]
def edges(r, k, mv):
    a = r.uniform(.9, 1.4); tip = r.uniform(.12, .9); s = [poly([[a, 0], [-a, a*np.tan(tip/2)*1.6], [-a, -a*np.tan(tip/2)*1.6]], 0, (4.5, 3.), 0. if k % 2 else r.uniform(0, 6)), box((4.5, 3.), 2*a, r.uniform(.6, 1.6), 0. if k % 2 else r.uniform(0, 3))][k % 2 if r.random() < .5 else 0]
    w = room(); s = shifted(s, r.uniform(-.8, .8, 2)); 
    if not mv and k % 4 > 1: s = bring(w, [], s, u2(r.uniform(0, 6.28)), r.uniform(.1, .5))
    return w, [s], [dict(v=[*(u2(0. if k % 3 == 0 else r.uniform(0, 6.28))), 0. if k % 3 == 0 else r.uniform(-.6, .6)])], 1.1, []
def thin(r, k, mv):
    j = k % 3; al = k % 2 == 0
    if j == 0: w = room(); S = [shifted(plate(r, al=al), r.uniform(-.7, .7, 2))]; P = [dict(v=[*u2(r.uniform(0, 6.28)), 0.])]; pr = []
    elif j == 1:                                                  # a sealing fixed wall, a body beside it
        x = r.uniform(4.6, 5.4); t = lg(r, .01, .1); w = ledges(X, Y, [(x, x+t, Y, 'low')]); s = bring(w, [], blunt(r, 0, (2., r.uniform(2.2, 3.8)), al=al), (1, 0), r.uniform(.12, .5)); S = [s]; P = [dict(v=[0., 1., 0.])]; pr = [[x+t+.1, 3.], [x+t+.4, 3.]]
    else: w = room(); S = [shifted(comb((4.5, 3.), int(r.integers(3, 6)), lg(r, .02, .1), r.uniform(.25, .6), r.uniform(.6, 1.2), .2, 0. if al else r.uniform(0, 6)), 0*r.uniform(-.5, .5, 2))]; P = [dict(v=[1., 0., r.uniform(-.3, .3)])]; pr = []
    return w, S, P, .8, pr
def closing(r, k, mv):
    j = k % 3; g0, g1 = (r.uniform(.3, .5), lg(r, .01, .03)) if mv else (lg(r, 2e-3, .3),)*2; w = room()
    if j == 0: s = bring(w, [], blunt(r, 0, (4.5, 3.), (.5, .8)), (0, -1), g0); S = [s]; v = [[0., -1., 0.]]
    elif j == 1: a = disc((3., 3.), r.uniform(.5, .8)); S = [a, bring(w, [a], blunt(r, 1, (6.6, 3.1), (.4, .8)), (-1, 0), g0)]; v = [[.5, 0., 0.], [-.5, 0., 0.]]
    else:                                                         # a blunt end closes on the end of a fixed wall
        x = r.uniform(5., 6.); h = r.uniform(2.6, 3.4); w = ledges(X, Y, [(x, x+r.uniform(.1, .5), h, 'low')]); S = [bring(w, [], box((2.6, h-r.uniform(.1, .5)), 1.8, r.uniform(.3, .6), r.uniform(-.1, .1)), (1, 0), g0)]; v = [[1., 0., 0.]]
    return w, S, [dict(v=q) for q in v], g0-g1 if mv else 1., []
def births(r, k, mv):
    j = k % 4; g = lg(r, .02, .15); w = room()
    if j == 0:                                                    # a body's end passes over the end of a fixed wall
        x = r.uniform(5., 5.6); h = r.uniform(2.3, 3.); t = lg(r, .05, .3); w = ledges(X, Y, [(x, x+t, h, 'low')]); L = r.uniform(1.4, 2.4); s = box((x-L/2-(.5 if mv else r.uniform(-.3, .1)), h+g+.4), L, .8, 0.); return w, [s], [dict(v=[1., 0., 0.])], 1.1, [[x+t/2, h+g/2]]
    if j == 1: a = box((3.6, 3.), 1.4, 1.2, 0. if r.random() < .5 else r.uniform(0, 3)); S = [a, bring(w, [a], blunt(r, 1, (7., 3.), (.4, .8)), (-1, 0), g)]; return w, S, [dict(v=[-.5, 0., 0.]), dict(v=[.5, 0., 0.])], .5, []       # drawing apart
    if j == 2: L = r.uniform(1.2, 2.); t = r.uniform(.05, .3); return w, [box((4.-L/2, 3.), L, t, 0.), box((4.+g+L/2, 3.+r.uniform(-.3, .3)*t), L, t, 0., 1)], [dict(v=[.6, .8, 0.]), dict(v=[.6, .8, 0.])], 1.1, [[4+g/2, 3.]]       # two ends in line
    y = r.uniform(2.6, 3.2); return w, [box((3.4, y), 1.6, .7, 0.), box((5.6, y+.7+g), 1.6, .7, 0., 1)], [dict(v=[1., 0., 0.]), dict(v=[0., 0., 0.])], 1.4, []       # side passes side
def long(r, k, mv):
    w = room(); s = [box((4.5, 3.), r.uniform(1.4, 2.), r.uniform(.3, .6), 0.), poly([[1.1, 0], [-.6, .7], [-.6, -.7]], 0, (4.5, 3.))][k % 2]; T = 12.7
    return w, [s], [dict(v=[0., 0., 1.], a=[r.uniform(1., 1.8), r.uniform(.5, .9), 0.], om=r.uniform(.3, .6), ph=r.uniform(0, 6))], T, []
def rotors(r, k, mv):
    f = int(r.integers(3, 7)); tip = r.uniform(1.1, 1.5); H = 2*tip+2*r.uniform(.03, .15); op = k % 2 == 0; w = wall(rect(0, 0, 9., H), ends=[LEFT(H), RIGHT(9., H)] if op else ()); s = rotor((r.uniform(4., 5.), H/2), f, r.uniform(.35, .5), tip, lg(r, .05, .2), r.uniform(0, 6))
    return w, [s], [dict(v=[0., 0., 1.])], 1.2, [[s['ref'][0], .5*(H/2-tip)]]
def posts(r, k, mv):
    R = r.uniform(.4, .7); g = lg(r, .03, .2); t = lg(r, .03, .15); x = r.uniform(4.3, 4.8); y = r.uniform(2.6, 3.4); h = y-R-g; q = [(x, x+t, h, 'low'), (x, x+t, Y-y-R-g*r.uniform(.6, 1.), 'up')]
    if k % 3 == 2: d = r.uniform(.6, 1.2); q += [(x+d, x+d+t, h-r.uniform(0, .1), 'low'), (x+d, x+d+t, Y-y-R-g, 'up')]
    w = ledges(X, Y, q); return w, [disc((x-R-.1 if mv else x+t/2+r.uniform(-.4, .4), y), R)], [dict(v=[1., 0., 0.])], 2*R+t+.3, [[x+t/2, h+.02]]
def many(r, k, mv):
    j = k % 5; w = room()
    if mv: j = [0, 1, 3, 4][k % 4]
    if j == 0:
        c = np.array([3.3, 3.]); a = r.uniform(0, 1.5); th = lg(r, .08, .3); L = r.uniform(2.2, 2.8); s = frame(c, L, L*.9, L-2*th, L*.9-2*th, a); S = [s, disc(c+r.uniform(-.2, .2, 2), r.uniform(.3, .55), 1), cup((6.9, 3.), 1.4, 1.4, th, r.uniform(0, 6), 2)]; return w, S, [dict(v=[.6, 0., 0.]), dict(v=[.6, .1, 0.]), dict(v=[-.5, 0., .2])], .6, [c.tolist()]
    if j in (1, 2):                                               # a crowd
        n = int(r.integers(3, 6)); S = []
        for i in range(n):
            for _ in range(60):
                s = blunt(r, i, (r.uniform(1.2, 7.8), r.uniform(1.2, 4.8)), (.35, .7))
                if clear(w, S+[s]) > .05: S.append(s); break
        if j == 2 and len(S) > 1: S[-1]['body'] = -1
        m = len(S)-(j == 2); return w, S, [dict(v=[*(.6*u2(r.uniform(0, 6.28))), r.uniform(-.5, .5)]) for _ in range(m)], .5, []
    if j == 3:
        H = r.uniform(3., 4.5); w = wall(rect(0, 0, 9., H), ends=[LEFT(H), RIGHT(9., H)]); a = blunt(r, 0, (3., H/2), (.5, .9)); S = [a, bring(w, [a], blunt(r, 1, (7.2, H/2+.2), (.4, .8)), (-1, 0), r.uniform(.1, .8)), box((1.2, H*.3), .5, .4, r.uniform(0, 3), body=-1)]; return w, S, [dict(v=[1., 0., 0.]), dict(v=[0., 0., 1.])], .6, []
    a = bring(w, [], blunt(r, 0, (4.4, 2.), (.4, .7)), (0, -1), .3); b = bring(w, [a], blunt(r, 1, (4.6, 4.2), (.4, .7)), (0, -1), .25); m = [float(4*area(np.array(_o(s)))) for s in (a, b)]; a, b = [dict(s, ref=np.mean(_o(s), 0).tolist()) if s['conv'] else s for s in (a, b)]
    return w, [a, b], [dict(free=dict(mass=q, inertia=q*.15, load=[0., -8., 0.])) for q in m], 1., []
def _o(s):
    if s['disc']: z = np.arange(90)*2*np.pi/90; return np.array(s['disc'][:2])+s['disc'][2]*np.stack([np.cos(z), np.sin(z)], 1)
    return np.array(s['rim'][0])
MAKE = dict(films=films, slots=slots, edges=edges, thin=thin, closing=closing, births=births, long=long, rotor=rotors, posts=posts, many=many)


def one(seed, group, k, mv):
    for tr in range(200):
        r = np.random.default_rng([seed, GROUP.index(group), k, int(mv), tr])
        try: w, S, P, T, pr = MAKE[group](r, k, mv)
        except (ValueError, IndexError): continue
        sc = scene('%s%s%02d' % (group[:2], 'm' if mv else 'r', k), group, w, S, P if mv else None, rho(r) if mv else 0., pr, T); fr = any(free(sc))
        if mv and not fr: sc = unit(sc, np.linspace(0, T, 9))
        if fr: sc['rho'] = 1.
        if r.random() < .5: sc = turned(sc, float(r.uniform(-.7, .7)))
        ts = np.linspace(0, sc['travel'], 97 if group == 'long' else 33) if mv and not fr else (0.,); bad, G = check(sc, ts, 9e-3 if mv else 9e-4)
        if not bad: return dict(sc, least=float(min(G)), tries=tr, off=(r.uniform(0, 1, 2)).tolist(), off2=(r.uniform(0, 1, 2)).tolist())
    raise RuntimeError('no scene: %s %d' % (group, k))
def scenes(seed, mv=False): return [one(seed, g, k, mv) for g in GROUP for k in range((PATH if mv else REST)[g])]
def steps(sc):
    """three time steps: the fastest point moves 1/8, 1/32, 1/128 of the unit cell a step (long group: 1/4, 1/8, 1/16; ways shorter than .7: 1/32, 1/128, 1/512); a free body: travel is time, split in 16, 64, 256"""
    if any(free(sc)): return [(sc['travel']/n, n) for n in (16, 64, 256)]
    return [(1/n, int(round(sc['travel']*n))) for n in ((4, 8, 16) if sc['group'] == 'long' else (32, 128, 512) if sc['travel'] < .7 else (8, 32, 128))]
def first(name):
    """does a scene belong to the first set (78 at rest, 29 paths)?"""
    g = [q for q in GROUP if q[:2] == name[:2]][0]; return int(name[3:]) < (PATH0 if name[2] == 'm' else REST0)[g]
def seed_from(*frozen):
    """seed fixed by the two freeze commits: nobody chooses it"""
    return int(hashlib.sha256(' '.join(frozen).encode()).hexdigest()[:8], 16)
if __name__ == '__main__':
    for mv in (False, True):
        for s in scenes(int(sys.argv[1]), mv): print(s['name'], 'gap %.4f' % s['least'], 'tries', s['tries'], 'bodies', nbody(s), 'ends', nend(s), 'rho', s['rho'], 'travel %.2f' % s['travel'], 'steps', [n for _, n in steps(s)] if mv else '')
