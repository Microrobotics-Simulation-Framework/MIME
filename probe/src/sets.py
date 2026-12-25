"""sets.py: built scenes for the check of impossible motions: sealed(i), leaky(i), valid(i), each a dict as scene.py takes it, with the motions asked (columns)."""
import json, os
import numpy as np
from scene import ball, box, cap, rot

KIND = ('piston', 'gate', 'pocket', 'lid', 'shaft')


def pack(name, r, cav, R, bodies, move, mid, room):
    return dict(name=name, kind=name, cavity=dict(c=list(cav), r=float(r)), h=1.0, L=2, m=2.0, alpha=0.0, mu=None, mid=np.asarray(mid, float).tolist(), note=dict(room=room),
                bodies=[dict(centre=np.mean([p['c'] if 'c' in p else .5 * (np.array(p['p']) + p['q']) for p in b], 0).tolist(), length=2.0, parts=b) for b in bodies], move=np.asarray(move, float).tolist())


def build(seed, i, leak):
    """a room of size a (1e-3 to 10 cells) behind a body; leak: a way out 1e-3 cell wide"""
    r = np.random.default_rng((seed, i))
    k = KIND[i % 5]
    R = np.eye(3) if r.random() < .25 else rot(r)
    cav = r.uniform(-.9, .9, 3)
    g = 1e-3 if leak else 0.
    top = dict(piston=1.5, gate=8., pocket=1.2, lid=2.5, shaft=2.)[k]
    a = float(10**r.uniform(-3, np.log10(top)))
    P = lambda v: cav + R @ np.asarray(v, float)
    e = lambda v, w=(0, 0, 0): np.concatenate([R @ np.asarray(v, float), 2 * (R @ np.asarray(w, float))])
    o = np.zeros(6)
    t = .3 + .7 * r.random()                                         # wall thickness
    if k == 'piston':                                               # a square well a wide and a deep in a fixed block, a plug in its mouth
        D = 1.5 * a + .5
        W = [box(P([0, 0, -a / 2 - t / 2]), [a / 2 + t, a / 2 + t, t / 2 + 1e-3 * a], R)]
        for d in (0, 1):
            for s in (-1, 1):
                c, h = np.zeros(3), np.array([a / 2 + t] * 3)
                c[d], h[d] = s * (a / 2 + t / 2), t / 2
                c[2], h[2] = .25 * D, a / 2 + t + .25 * D
                W.append(box(P(c), h, R))
        ov = .05 * min(a, t)
        lo = a / 2
        B = [W, [box(P([-(g / 2), 0, lo + .4 * D + .1]) if leak else P([0, 0, lo + .4 * D + .1]), [a / 2 - g / 2 if leak else a / 2 + ov, a / 2 if leak else a / 2 + ov, .4 * D + .1], R)]]
        if leak:                                                    # the other three sides overlap, one side has the slit
            q = B[1][0]
            w = [-(a / 2 + ov), a / 2 - g]
            q['c'], q['half'] = P([sum(w) / 2, 0, lo + .4 * D + .1]).tolist(), [(w[1] - w[0]) / 2, a / 2 + ov, .4 * D + .1]
        mv = np.concatenate([o, e([0, 0, 1])])
        mid = P([0, 0, 0])
        rad = 7.
    elif k == 'gate':                                               # a slab through the vessel, the room behind it a deep (a cap)
        rad = 4.5
        z = rad - a - t / 2
        if leak and z > 0 and np.sqrt(rad**2 - z * z) < t:
            z = rad - t
        B = [[box(P([0, 0, z]), [9, 9, t / 2], R)], [ball(P([0, 0, z - 1.2 - t]), .5)]]
        if leak:                                                    # a lens as wide as the vessel there, its rim a leak short of the wall: wholly inside, so any motion is possible
            from scene import ell
            from parts import Ellipsoid
            lo, hi = .1, rad
            for _ in range(60):
                m = .5 * (lo + hi)
                lo, hi = (m, hi) if Ellipsoid(P([0, 0, z]), [m, m, t / 2], R).farthest(cav)[0] < rad - g else (lo, m)
            B[0] = [ell(P([0, 0, z]), [lo, lo, t / 2], R)]
        mv = np.concatenate([e([r.uniform(-1, 1), 0, 1.]), o])
        mid = P([0, 0, z])
    elif k == 'pocket':                                             # a big ball pressed on a square ring of bars that lies on a plate: the pocket under it is a wide
        rb = 1.5 * a + .4
        c = 2 * a
        W = [box(P([0, 0, -t / 2]), [a + t, a + t, t / 2 + 1e-3 * a], R)]
        for d in (0, 1):
            for s in (-1, 1):
                x, h = np.array([0, 0, .25 * a]), np.array([a / 2 + t, a / 2 + t, .25 * a + 1e-3 * a])
                x[d], h[d] = s * (a / 2 + t / 2), t / 2
                W.append(box(P(x), h, R))
        # the ball reaches the corners of the ring's hole when its height over the rim is sqrt(rb^2 - a^2/2)
        z = .5 * a + np.sqrt(rb**2 - a * a / 2) * (1 - 2e-3)
        if leak:
            z = .5 * a + rb + g
        B = [W, [ball(P([0, 0, z]), rb)]]
        mv = np.concatenate([o, e([0, 0, -1])])
        mid = P([0, 0, .25 * a])
        rad = 7.
    elif k == 'lid':                                                # a box shell, one side of it another body
        W = []
        for d in range(3):
            for s in (-1, 1):
                if d == 2 and s == 1:
                    continue
                x, h = np.zeros(3), np.full(3, a / 2 + .8 * t)
                x[d], h[d] = s * (a / 2 + t / 2), t / 2
                W.append(box(P(x), h, R))
        z = a / 2 + (.8 * t + g if leak else 0) + t / 2
        B = [W, [box(P([0, 0, z]), [a / 2 + (.7 * t), a / 2 + .7 * t, t / 2], R)]]
        mv = np.concatenate([o, e([0, 0, 1], [.3, 0, 0])])
        mid = P([0, 0, 0])
        rad = 7.
    else:                                                           # a round rod pushed into a round-ended hole made by the vessel's own wall: rod through the vessel, moving along itself
        rad = 4.
        q = max(a / 2, .05)
        B = [[cap(P([0, 0, 1.]), P([0, 0, 9.]), q)], [ball(P([1.8, 0, -1.]), .4)]]
        if leak:                                                    # its end stops a leak short of the wall: wholly inside
            B[0] = [cap(P([0, 0, 0.]), P([0, 0, np.sqrt(16.) - q - g]), q)]
        mv = np.concatenate([e([0, 0, 1]), o])
        mid = P([0, 0, 2.])
    c = pack('%s%d%s' % (k, i, 'L' if leak else ''), rad, cav, R, B, mv, mid, a)
    return c


sealed = lambda i: build(4001, i, False)
leaky = lambda i: build(4002, i, True)


def valid(i, seed=4003):
    r = np.random.default_rng((seed, 0))
    D = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'poses.json')))
    names = sorted(D)
    pick = r.permutation(len(names))[:160]
    if i < 160:
        c = dict(D[names[pick[i]]], name=names[pick[i]])
        c.setdefault('h', 1.0), c.setdefault('m', 2.0), c.setdefault('alpha', 0.0), c.setdefault('mu', None)
        c['L'], c['note'] = min(c['L'], 3), {}
    else:                                                           # a ball in a round shell, gap 0.3 to 1e-3
        r = np.random.default_rng((seed, 1, i))
        a, gap, v = float(r.choice([1., 2., 3., 4.5, 6.3])), 10**r.uniform(-3, -.5), r.standard_normal(3)
        v /= np.linalg.norm(v)
        cav = r.uniform(-.5, .5, 3)
        c = pack('shell%d' % i, 7., cav, np.eye(3), [[ball(cav + (7 - a - gap) * v, a)]], np.zeros(6), cav + 6.9 * v, 0)
    c['move'] = np.eye(6 * len(c['bodies'])).tolist()
    return c


def get(s):
    f, i = s.split(':')
    return dict(sealed=sealed, leaky=leaky, valid=valid, sealed2=lambda i: build(5001, i, False), leaky2=lambda i: build(5002, i, True), valid2=lambda i: valid(i, 5003))[f](int(i))
