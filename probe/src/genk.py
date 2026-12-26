"""Seeded plane scenes: many thin ends, plates and films at rest (gaps 1e-3 to 0.1), and paths of the same kinds.  python genk.py SEED"""
import sys, json, numpy as np
import genlead as G, genold as O
from genlead import lg, bring, blunt, shifted, room, u2, unit
from iface import *
REST = dict(ends=28, plates=20, small=8, films=12, closing=6, thin=8, births=8, tight=10, holes=4, edges=6)
PATH = dict(births=(0, 1, 2, 4, 6, 10, 14, 18, 22), thin=(0, 2, 3, 5, 6), edges=(0, 1, 2), films=(0,), closing=(0, 1))
def ends(r, k):
    """thin ends: two bars in line; a bar's end at a wall; at the side of a bar; fins over a floor"""
    g = lg(r, 1e-3, .1); t = lg(r, .01, .2); L = r.uniform(.8, 2.); w = room(); c = (r.uniform(3.6, 5.4), 3.+r.uniform(-.5, .5)); j = k % 4
    if j == 0: L2 = r.uniform(.6, 1.6); d = r.uniform(-.4, .4)*t; return w, [box((c[0]-L/2, c[1]), L, t, 0.), box((c[0]+g+L2/2, c[1]+d), L2, t, 0., 1)], [[c[0]+g/2, c[1]]]
    if j == 1: return w, [bring(w, [], box(c, t, L, r.uniform(-.3, .3)), (0, -1), g)], []
    if j == 2: a = box((c[0], 2.2), r.uniform(1., 2.), lg(r, .02, .3), r.uniform(-.3, .3)); return w, [a, bring(w, [a], box((c[0]+r.uniform(-.4, .4), 4.4), t, L, r.uniform(-.3, .3), 1), (0, -1), g)], []
    return w, [bring(w, [], comb(c, int(r.integers(2, 5)), t, r.uniform(.2, .6), r.uniform(.5, 1.1), .2), (0, -1), g)], []
def plates(r, k):
    """thin plates: along a wall; two face to face; across a channel; beside a post"""
    g = lg(r, 1e-3, .1); t = lg(r, .01, .1); L = r.uniform(.8, 2.4); w = room(); c = (r.uniform(3.6, 5.4), 3.); j = k % 4; a = float(r.choice([0., r.uniform(-.1, .1)]))
    if j == 0: return w, [bring(w, [], box(c, L, t, a), (0, -1), g)], []
    if j == 1: q = box((c[0], 2.4), L, t, r.uniform(-.3, .3)); return w, [q, bring(w, [q], box((c[0]+r.uniform(-.3, .3), 3.6), r.uniform(.8, 2.), t, a, 1), (0, -1), g)], []
    if j == 2: H = r.uniform(2.4, 4.); w = wall(rect(0, 0, 9., H), ends=[LEFT(H), RIGHT(9., H)]); f = lg(r, 5e-3, .3); return w, [box((c[0], H/2+(f-g)/2), t, H-g-f, 0.)], []
    x = r.uniform(4.6, 5.4); w = ledges(9., 6., [(x, x+t, r.uniform(2., 4.), 'low')]); return w, [bring(w, [], box((2.6, r.uniform(1.2, 2.6)), lg(r, .02, .1), L, a), (1, 0), g)], []
def small(r, k):
    """small bodies for the cell, free of walls or near one"""
    w = room(); s = blunt(r, 0, (r.uniform(3, 6), r.uniform(2, 4)), (.03, .25)); S = [bring(w, [], s, (0, -1), lg(r, 3e-3, .1)) if k % 2 else s]
    return w, S+([blunt(r, 1, (6.8, 3.), (.03, .25))] if k % 4 > 1 else []), []
NEW = dict(ends=ends, plates=plates, small=small, tight=O.tight, holes=O.holes)
def one(seed, group, k, mv):
    for tr in range(3000):
        r = np.random.default_rng([seed, 9091, (list(PATH) if mv else list(REST)).index(group), k, int(mv), tr])
        try:
            if mv: w, S, P, T, pr = G.MAKE[group](r, k, True)
            else: w, S, pr = NEW[group](r, k) if group in NEW else [G.MAKE[group](r, k, False)[i] for i in (0, 1, 4)]
        except (ValueError, IndexError): continue
        sc = scene('%s%s%02d' % (group[:2], 'm' if mv else 'r', k), group, w, S, P if mv else None, (100. if group in ('births', 'thin') else 10.) if mv else 0., pr, T if mv else 1.)
        if mv: sc = unit(sc, np.linspace(0, T, 9))
        if r.random() < .5: sc = turned(sc, float(r.uniform(-.7, .7)))
        bad, g = check(sc, np.linspace(0, sc['travel'], 33) if mv else (0.,), 9e-3 if mv else 9e-4)
        if not bad: return dict(sc, least=float(min(g)), tries=tr, off=r.uniform(0, 1, 2).tolist(), off2=r.uniform(0, 1, 2).tolist())
    raise RuntimeError('no scene: %s %d' % (group, k))
def scenes(seed, mv=False): return [one(seed, g, k, True) for g in PATH for k in PATH[g]] if mv else [one(seed, g, k, False) for g in REST for k in range(REST[g])]
def mass(s, rho):
    """mass and moment of inertia about the centre of area, which becomes the point the motion refers to"""
    if s['disc']: A = np.pi*s['disc'][2]**2; s['ref'] = s['disc'][:2]; return rho*A, rho*A*s['disc'][2]**2/2
    A = I = 0.; c = np.zeros(2); T = [np.array([p[0], p[i], p[i+1]]) for p in map(np.array, s['conv']) for i in range(1, len(p)-1)]
    for t in T: A += area(t); c += area(t)*t.mean(0)
    s['ref'] = (c/A).tolist()
    for t in T: I += area(t)/3*((((t+np.roll(t, -1, 0))/2-s['ref'])**2).sum())
    return rho*A, rho*I
def freed(sc):
    """the driven path with its drive taken off: bodies as heavy as the fluid, from rest, pushed by the constant load that would hold the old speeds in the first pose (by the second code, wide cells)"""
    import zpot; S = json.loads(json.dumps(sc)); S['rho'] = 10.; q = rate(sc, 0.); nb = nbody(sc); M = []
    for k in range(nb):
        s = next(z for z in S['solids'] if z['body'] == k); c = np.array(s['ref']); M.append(mass(s, S['rho'])); d = np.array(s['ref'])-c; q[k, :2] += q[k, 2]*np.array([-d[1], d[0]])
    S['paths'] = [dict(z, free=dict(mass=1., inertia=1., load=[0, 0, 0])) for z in S['paths']]; R = zpot.rest(S, 2., (.3, .4), count=False, tell=False)['R'][:3*nb, :3*nb]; f = (.5*(R+R.T)@q.ravel()).reshape(-1, 3)
    for k in range(nb): S['paths'][k]['free'] = dict(mass=M[k][0], inertia=M[k][1], load=f[k].tolist())
    S['name'] = 'F'+sc['name']; return S
if __name__ == '__main__' and len(sys.argv) > 2: json.dump([freed(s) for s in scenes(int(sys.argv[1]), True)], open('free_%s.json' % sys.argv[1], 'w')); sys.exit()
if __name__ == '__main__':
    for mv in (False, True):
        for s in scenes(int(sys.argv[1]), mv): print(s['name'], 'gap %.4f' % s['least'], 'tries', s['tries'], 'bodies', nbody(s), 'ends', nend(s), 'travel %.2f' % s['travel'])
