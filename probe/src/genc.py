"""Seeded plane scenes for a comparison of two codes at rest. scenes(seed) gives the list; python gen.py SEED prints a summary.
Groups of the older generator (genlead.py) with other counts, and three more: tight slots, solids with holes, rooms with open ends and thin gaps.
Every odd scene of films, slots, closing, holes, open has a least gap (or slot) under 0.01. Extra points: middles and quarter points of narrow gaps."""
import sys, numpy as np
import genlead as G
from genlead import lg, bring, blunt, shifted, clear, room, first, steps
from iface import *
from iface import _solid, _outline
REST = dict(films=44, slots=30, edges=10, thin=20, closing=20, births=12, rotor=14, posts=14, many=20, tight=36, holes=36, open=30)


def ring(c, n, R, t, body=0, turn=0.):
    """regular ring of n sides, t thick, with a closed hole"""
    z = np.arange(n)*2*np.pi/n; u = np.stack([np.cos(z), np.sin(z)], 1); a, b = R*u, (R-t)*u; j = np.roll(np.arange(n), -1)
    return _solid([[a[i], a[j[i]], b[j[i]], b[i]] for i in range(n)], [a, b[::-1]], (0, 0), body, c, turn)


def tight(r, k):
    """slots 0.002 to 0.03 wide between two posts, with open sides, so that the flow must pass; every third: a comb with narrow slots"""
    if k % 3 < 2:
        w0 = lg(r, 2e-3, .01) if k % 2 else lg(r, .01, .03); t = lg(r, .03, .8); x = r.uniform(4., 5.); y = r.uniform(1.6, 4.); w = ledges(9., 6., [(x, x+t, y, 'low'), (x+(r.uniform(-.4, .4)*t if k % 3 else 0), x+t, 6.-y-w0, 'up')], [LEFT(6.), RIGHT(9., 6.)])
        return w, [bring(w, [], blunt(r, 0, (1.7, y+r.uniform(-.6, .6)), (.5, .9)), (1, 0), lg(r, .01, .8))], [[x+t*.75, y+w0/2], [x+t*.75, y+w0/4], [x+t+.05, y+w0/2]]
    w = room(); a = lg(r, .01, .06); s = bring(w, [], comb((4.5, 3.), int(r.integers(2, 5)), r.uniform(.08, .35), a, r.uniform(.5, 1.1), .3), (0, -1), lg(r, 2e-3, .05)); p = np.array(s['rim'][0]); m = (p[1]+p[4])/2; g = p[1, 1]
    return w, [s], [[float(m[0]), float(g/2)], [float(m[0]), float(g+.05)], [float(m[0]), float(g+.3)]]
def holes(r, k):
    """a body inside the closed hole of another, or in a cup; close to its wall in every odd scene"""
    g = lg(r, 1e-3, .01) if k % 2 else lg(r, .01, .2); w = room(); j = k % 4; c = np.array([r.uniform(3.6, 5.4), 3.+r.uniform(-.3, .3)]); d = G.u2(r.uniform(0, 6.28)); t = lg(r, .04, .3)
    if k % 3 == 2: w = wall(rect(0, 0, 9., 6.), ends=[LEFT(6.), RIGHT(9., 6.)])
    if j == 0: L = r.uniform(2., 3.); o = frame(c, L, L*r.uniform(.7, 1), L-2*t, L*.7-2*t, r.uniform(0, 1.5)); q = blunt(r, 1, c, (.3, .5))
    elif j == 1: o = ring(c, int(r.integers(5, 13)), r.uniform(1.1, 1.6), t, 0, r.uniform(0, 1)); q = blunt(r, 1, c, (.3, .6))
    elif j == 2: a = r.uniform(1.2, 1.8); o = cup(c, a, a, t, r.uniform(0, 6.28)); q = disc(c, r.uniform(.2, .4), 1)
    else: o = frame(c, 2.4, 2.2, 2.4-2*t, 2.2-2*t, 0.); q = box(c, r.uniform(.6, 1.4), r.uniform(.4, 1.), 0., 1); d = np.array([0., -1.])
    S = [o, bring(w, [o], q, d, g)]
    if k % 5 == 4: S[0] = o = bring(w, [], o, (0, -1), lg(r, 2e-3, .05)); S = [o, bring(w, [o], shifted(q, np.array(o['ref'])-c), d, g)]
    return w, S, []
def opened(r, k):
    """channel with two open ends: a body near a wall, two bodies near each other, or a body that nearly blocks it"""
    g = lg(r, 1e-3, .01) if k % 2 else lg(r, .01, .15); H = r.uniform(2.6, 5.); w = wall(rect(0, 0, 9., H), ends=[LEFT(H), RIGHT(9., H)]); j = k % 3; x = r.uniform(3.4, 5.4)
    if j == 0: return w, [bring(w, [], blunt(r, 0, (x, H/2), (.5, .9)), (0, -1), g)], []
    if j == 1: a = blunt(r, 0, (3., H/2+r.uniform(-.2, .2)), (.4, .8)); return w, [a, bring(w, [a], blunt(r, 1, (7., H/2), (.4, .8)), (-1, 0), g)], []
    f = lg(r, 3e-3, .1); L = r.uniform(.5, 2.); return w, [box((x, H/2+(f-g)/2*.999), L, H-g-f, 0.)], [[x, g/2], [x, H-f/2]]
NEW = dict(tight=tight, holes=holes, open=opened)


def narrow(sc, most=24):
    """middles and quarter points of gaps under 0.1 between any two boundaries, at the narrowest place and beside it"""
    S = sc['solids']; T = [(sides(sc['wall']['rooms']), -9)]+[(sides(_outline(s)), i) for i, s in enumerate(S)]; o = []
    for i, s in enumerate(S):
        for p in _outline(s):
            if s['disc']: a = p
            else: q = np.roll(p, -1, 0); a = np.concatenate([u+(v-u)*np.linspace(0, 1, 61)[1:-1, None] for u, v in zip(p, q)])
            for E, l in T:
                if l >= i: continue
                D = segd(a, *E); d = D.min(1); m = d.min()
                if m > .1: continue
                n = np.flatnonzero(d < 2.5*m)
                for z in dict.fromkeys([int(d.argmin())]+[int(n[int(f*(len(n)-1))]) for f in (.2, .5, .8)]):
                    e = int(D[z].argmin()); u, v = E[0][e], E[1][e]; b = u+np.clip((a[z]-u)@(v-u)/max((v-u)@(v-u), 1e-300), 0, 1)*(v-u); o += [a[z]+f*(b-a[z]) for f in (.5, .25)]
    return [list(map(float, x)) for x in o[:most]]


def one(seed, group, k):
    odd = k % 2 and group in ('films', 'slots', 'closing', 'holes', 'open')
    for tr in range(3000):
        r = np.random.default_rng([seed, 4177, list(REST).index(group), k, tr])
        try: w, S, pr = NEW[group](r, k) if group in NEW else [G.MAKE[group](r, k, False)[i] for i in (0, 1, 4)]
        except (ValueError, IndexError): continue
        sc = scene('%sr%02d' % (group[:2], k), group, w, S, None, 0., pr, 1.)
        if r.random() < .5: sc = turned(sc, float(r.uniform(-.7, .7)))
        bad, g = check(sc, (0.,), 9e-4)
        if bad or (odd and group != 'slots' and min(g) >= .01): continue
        sc = dict(sc, probe=list(sc['probe'])+narrow(sc)); return dict(sc, least=float(min(g)), tries=tr, off=r.uniform(0, 1, 2).tolist(), off2=r.uniform(0, 1, 2).tolist())
    raise RuntimeError('no scene: %s %d' % (group, k))
def scenes(seed, mv=False): return G.scenes(seed, True) if mv else [one(seed, g, k) for g in REST for k in range(REST[g])]
if __name__ == '__main__':
    A = scenes(int(sys.argv[1])); print(len(A), 'under 0.01:', sum(s['least'] < .01 for s in A), 'ends', sum(nend(s) > 0 for s in A), 'holes', sum(any(len(q['rim']) > 1 for q in s['solids']) for s in A))
    for s in A: print(s['name'], 'gap %.4f' % s['least'], 'tries', s['tries'], 'bodies', nbody(s), 'ends', nend(s), 'probe', len(points(s)[0])-sum(points(s)[1] >= 0))
