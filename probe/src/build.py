"""build.py: scenes with a declared opening g > 0 or overlap -g > 0. Each: vessel, bodies (lists of parts), a point in every small room, motions all unit motions.
Parts are plain tuples: ('box', c, hs, R), ('ell', c, radii, R), ('cap', p, q, r)."""
import numpy as np

FAM = ('edges', 'corner', 'chain', 'eggs', 'piston', 'big', 'slit', 'plug', 'hollow', 'shaft', 'rod')


def turn(r):
    q = np.linalg.qr(r.standard_normal((3, 3)))[0]
    return q * np.sign(np.linalg.det(q))


def plates(a, t, d, skip=()):
    """six plates round the box |x_i| < a_i; each reaches d past the inner edge of the next, so that neighbours share only the bar d x d along the edge"""
    P = {}
    for k in range(3):
        for s in (-1, 1):
            if (k, s) in skip:
                continue
            c, h = np.zeros(3), np.asarray(a, float) + d
            c[k], h[k] = s * (a[k] + t / 2), t / 2
            P[k, s] = [c, h]
    return P


def draw(seed, i, fam=None, g=None, D0=.05):
    r = np.random.default_rng((seed, i))
    f = fam or FAM[i % len(FAM)]
    clean = f.endswith('+')                                          # an opening g all round the moving body: no two bodies overlap
    f = f.rstrip('+')
    R = np.eye(3) if r.random() < .15 else turn(r)
    x0 = r.uniform(-.8, .8, 3)
    a = r.uniform(.4, 1.1, 3)                                        # half sizes of the room
    t = r.uniform(.25, .6)
    if g is None:
        g = 10**r.uniform(-6, -1) * (1 if r.random() < .5 else -1)
    g0 = g
    d = max(-g, 0)                                                  # overlap everywhere; an opening g at one place only
    if g > 0:
        d = D0
    ves = ('ell', x0 + r.uniform(-.3, .3, 3), r.uniform(6.5, 7.5, 3), turn(r)) if r.random() < .5 else ('ell', x0, np.full(3, 7.), np.eye(3))
    B, seeds, half, way = [], [[0, 0, 0]], None, []
    bx = lambda c, h: ['box', np.asarray(c, float), np.asarray(h, float), np.eye(3)]
    if f == 'edges':
        P = plates(a, t, d)
        k, s, e, u = int(r.integers(3)), int(r.choice([-1, 1])), int(r.integers(1, 3)), int(r.choice([-1, 1]))
        e = (k + e) % 3
        A, Z = np.zeros(3), np.zeros(3)
        A[e] = Z[e] = u * (a[e] - g / 2)
        Z[k] = s * (a[k] + t + .3)
        way = [A, Z]
        if g > 0:                                                   # one plate stops short of its neighbour
            c, h = P[k, s]
            lo, hi = -(a[e] + d), a[e] - g
            c[e], h[e] = u * .5 * (lo + hi), .5 * (hi - lo)
        o = r.permutation(6)
        q = [bx(*v) for v in P.values()]
        B = [[q[j] for j in o[:3]], [q[j] for j in o[3:5]], [q[o[5]]]]
        if clean:
            P = plates(a, t, D0)
            c, h = P.pop((k, s))
            c[k] += s * (D0 + g)
            Z = np.zeros(3)
            Z[k] = s * (a[k] + D0 + g / 2)
            A = Z.copy()
            A[e] = u * (a[e] + D0 + .3)
            B, way = [[bx(*v) for v in P.values()], [bx(c, h)]], [Z, A]
        half = a.max() + t
    elif f == 'corner':                                             # a square lid turned by 45 degrees over a square hole; one corner of the hole is the only opening
        a[1] = a[0]
        P = plates(a, t, D0, skip=((2, 1),))
        H = np.sqrt(2) * a[0] * 1.15
        T = np.array([[1, -1, 0], [1, 1, 0], [0, 0, np.sqrt(2)]]).T / np.sqrt(2)       # columns: diagonals of the hole
        e = np.sqrt(2) * a[0]
        c = np.array([e - g - H, 0, 0])                              # the lid's side passes g before the hole's corner (or -g beyond)
        lid = ['box', T @ c + [0, 0, a[2] + t / 2], np.array([H, H * 1.1, t / 2]), T]
        way = [T @ [e - g / 2, 0, 0], T @ [e - g / 2, 0, 0] + [0, 0, a[2] + t + .3]]
        # walls end exactly below the lid with a small overlap: they reach up D0 into it
        for (k, s), (c_, h) in P.items():
            if k < 2:
                c_[2], h[2] = 0., a[2] + D0
        if clean:
            lid[1] = lid[1] + [0, 0, D0 + g]
            y = a[2] + D0 + g / 2
            way = [[0, 0, y], [*(T @ [e * 1.15 + t + .5, 0, 0])[:2], y]]
        B = [[bx(*v) for v in P.values()], [lid]]
        half = a.max() + t
    elif f in ('chain', 'eggs'):                                    # a ring of round pillars between two plates
        n = int(r.integers(5, 9))
        c = .5 * a[2]
        rad = r.uniform(.35, .6)
        T = 2 * np.pi / n
        sec = 1. if f == 'chain' else np.sqrt(1 - (c / (3 * c + .5))**2)
        want = lambda gap: 2 * sec * rad + gap                       # distance of neighbours' centres
        s_ = want(-d if g < 0 else -.1 * rad)
        # corners of a polygon with n - 1 equal sides s_ and one side of its own: found by bisection on the radius
        last = want(g) if g > 0 else s_
        lo, hi = s_ / 2 + 1e-9, 50.
        for _ in range(100):
            q = .5 * (lo + hi)
            v = (n - 1) * 2 * np.arcsin(min(s_ / 2 / q, 1)) + 2 * np.arcsin(min(last / 2 / q, 1))
            lo, hi = (q, hi) if v > 2 * np.pi else (lo, q)
        th = np.arange(n) * 2 * np.arcsin(min(s_ / 2 / q, 1))
        C = q * np.stack([np.cos(th), np.sin(th)], 1)
        if f == 'chain':
            pil = [['cap', np.array([*x, -c - rad]), np.array([*x, c + rad]), rad] for x in C]
        else:
            pil = [['ell', np.array([*x, 0]), np.array([rad, rad, 3 * c + .5]), np.eye(3)] for x in C]
        W = q + rad + .2
        m = .5 * (C[0] + C[-1])
        y = 0 if f == 'chain' else c - .2 * g
        way = [[0, 0, y], [*(m * (1 + 1.5 * rad / np.linalg.norm(m))), y]]
        tt = t + (0 if f == 'eggs' else 0)
        B = [[bx([0, 0, c + tt / 2], [W, W, tt / 2]), bx([0, 0, -c - tt / 2], [W, W, tt / 2])], pil[:n // 2], pil[n // 2:]]
        half = q + .3
    elif f == 'piston':
        P = plates(a, t, D0, skip=((2, 1),))
        D = a[2] + 1.
        for (k, s), (c_, h) in P.items():
            if k < 2:
                c_[2], h[2] = (D - a[2] - D0) / 2, (D + a[2] + D0) / 2
        w = np.array([a[0] + (D0 if g > 0 else d), a[1] + (D0 if g > 0 else d)])
        c, h = np.array([0, 0, a[2] + 1.]), np.array([w[0], w[1], 1.])
        if g > 0:
            c[0], h[0] = -.5 * (D0 + g), .5 * (2 * a[0] + D0 - g)
        if clean:
            c, h = np.array([0, 0, a[2] + 1.]), np.array([a[0] - g, a[1] - g, 1.])
        B = [[bx(*v) for v in P.values()], [bx(c, h)]]
        half = max(a.max() + t, a[2] + .5)
        way = [[a[0] - g / 2, 0, 0], [a[0] - g / 2, 0, a[2] + 2.2]]
    elif f == 'big':                                                # a slab right through a box vessel: rooms of over ten cells
        L = np.array([7., 6., 5.])
        ves = ('box', x0, L, None)
        z = r.uniform(-1., 1.)
        c, h = np.array([0, 0, z]), np.array([7 + .3 + d, 6 + .3 + d, t])
        if g < 0:
            c[0], h[0] = .15 - d / 2 + d, .5 * (14 + .3 + d) + d / 2      # one side only d deep in the wall
            c[0], h[0] = .5 * (7.3 - 7 - d), .5 * (14.3 + d)
        else:
            c[0], h[0] = .5 * (7.3 - 7 + g), .5 * (14.3 - g)
        B = [[bx(c, h)], [['ell', np.array([1., -2, z + 2.5 * (1 if r.random() < .5 else -1)]), np.array([.9, .6, .7]), turn(r)]]]
        seeds = [[0, 3, 4.5], [0, 3, -4.5]]
        half = 'all'
        way = [[-7 + g / 2, 3, 4.5], [-7 + g / 2, 3, -4.5]]
    elif f == 'slit':                                               # two rooms in one sealed box, a slit g between them
        a[0] = r.uniform(1.2, 1.6)
        P = plates(a, t, D0)
        w = .3 * r.random()
        c, h = np.array([w, 0, 0]), np.array([.12, a[1] + D0, a[2] + D0])
        if g > 0:
            c[1], h[1] = -.5 * (D0 + g), .5 * (2 * a[1] + D0 - g)
        else:
            c[1], h[1] = -.5 * (D0 - d), .5 * (2 * a[1] + D0 + d)
        E = P.pop((0, 1))
        B = [[bx(*v) for v in P.values()], [bx(*E)], [bx(c, h)]]
        if clean:
            B = [[bx(*v) for v in P.values()] + [bx(*E)], [bx([w, 0, 0], [.12, a[1] - g, a[2] - g])]]
        seeds = [[w - .5, 0, 0], [w + .5, 0, 0]]
        half = a.max() + t
        way = [[w - .5, a[1] - g / 2, 0], [w + .5, a[1] - g / 2, 0]]
    elif f == 'plug':                                               # a free ball in the square mouth of a box
        a[1] = a[0]
        P = plates(a, t, D0, skip=((2, 1),))
        e = np.sqrt(2) * a[0]
        rb = e * r.uniform(1.15, 1.5)
        z = np.sqrt(max(rb**2 - (e - g)**2, .01))                              # the ball's section at the rim ends g short of the corners
        ctr = r.random() < .5
        B = [[bx(*v) for v in P.values()], [['ell', np.array([0, 0, a[2] + D0 + z]), np.full(3, rb), np.eye(3)]]]
        seeds = [[0, 0, -a[2] * .8]]
        half = a.max() + t
        if a[2] + D0 + z - rb < -a[2] * .9:
            a2 = rb - z + .4
            B[0] = [bx(*v) for v in plates([a[0], a[1], a2], t, D0, skip=((2, 1),)).values()]
            B[1][0][1] = np.array([0, 0, a2 + D0 + z])
            seeds, half = [[0, 0, -a2 * .9]], max(a[0], a2) + t
        y = np.array([e - g / 2] * 2) / np.sqrt(2)
        b2 = B[1][0][1][2] - z                                       # height of the rim
        way = [[*y, seeds[0][2]], [*y, b2 + .05 * g], [*(y * (1 + 2 * t / a[0])), b2 + .05 * g]]
        if clean:
            z2 = np.sqrt(rb**2 - (a[0] - g)**2)
            B[1][0][1] = np.array([0, 0, b2 + z2])
            y = np.array([a[0] - g / 2, 0])
            way = [[*y, seeds[0][2]], [*y, b2 + .05 * g], [*(y * (1 + 2 * t / a[0])), b2 + .05 * g]]
    elif f == 'hollow':                                             # a hollow body; a square hole in its roof, off the middle, is the only way out; a lid lies over it; a small ball inside
        P = plates(a, t, D0, skip=((2, 1),))
        q, w = .3 * a[:2].min(), r.uniform(-.2, .2, 2) * a[:2].min()
        z = a[2] + t / 2
        roof = []
        for k in (0, 1):
            for s in (-1, 1):
                lo, hi = sorted([w[k] + s * q, s * (a[k] + D0)])
                c, h = np.array([0, 0, z]), np.array([a[0] + D0, a[1] + D0, t / 2])
                c[k], h[k] = .5 * (lo + hi), .5 * (hi - lo)
                roof.append(bx(c, h))
        c = np.array([*w, a[2] + t + g + .2])                       # lifted by g, or pressed in by -g
        B = [[bx(*v) for v in P.values()] + roof, [bx(c, [q * 1.4, q * 1.4, .2])], [['ell', np.array([.1, 0, -.2]) * a.min(), np.full(3, .3 * a.min()), np.eye(3)]]]
        seeds = [[-.8 * a[0], -.8 * a[1], -.8 * a[2]]]
        half = max(a.max() + t, a[2] + t + .1)
        y = a[2] + t + g / 2
        way = [[*w, a[2] * .95], [*w, y], [w[0] + 2 * q, w[1], y], [w[0] + 2 * q, w[1], y + .2]]
    elif f in ('shaft', 'rod'):                                     # through the vessel's wall at one side, or right across
        u = np.array([0, 0, 1.])
        q = r.uniform(.3, .9)
        p = np.array([*r.uniform(-1.5, 1.5, 2), 0])
        lo, hi = (r.uniform(-3, 2), 11.) if f == 'shaft' else (-11., 11.)
        w = r.random() < .5
        s = ['cap', p + lo * u, p + hi * u, q] if w else ['box', p + .5 * (lo + hi) * u, np.array([q, .7 * q, .5 * (hi - lo)]), np.eye(3)]
        B = [[s], [['ell', p + [2.8, .5, .3], np.array([.8, .5, .6]), turn(r)]]]
        seeds, half = [(p + [-2.5, 0, 0]).tolist()], 'all'
    P = lambda v: x0 + R @ np.asarray(v, float)

    def place(q):
        return ('cap', P(q[1]), P(q[2]), float(q[3])) if q[0] == 'cap' else (q[0], P(q[1]), np.asarray(q[2], float), R @ q[3])
    ves = ('box', x0, ves[2], R) if ves[0] == 'box' else ves
    if f in ('shaft', 'rod', 'big') or half == 'all':
        half = float(max(ves[2])) * 1.02 if ves[0] == 'ell' else 10.6
        mid = ves[1]
    else:
        mid = x0
    bodies = [[place(q) for q in b] for b in B]
    cen = [np.mean([(q[1] + q[2]) / 2 if q[0] == 'cap' else q[1] for q in b], 0) for b in bodies]
    if f in ('shaft', 'rod'):
        cen[0] = P([*p[:2], 0.])
    elif i % 2:                                                     # half of the scenes: turning points off the middle, so that turns ask for net flows too
        cen = [x + np.random.default_rng((seed, i, j)).uniform(-.6, .6, 3) for j, x in enumerate(cen)]
    f += '+' * clean
    return dict(name='%s-%d' % (f, i), fam=f, g=float(g0), vessel=ves, bodies=bodies, centre=cen, length=[1.] * len(bodies), seeds=[P(s) for s in seeds], way=[P(x) for x in [seeds[0]] + list(way)] if g > 0 and len(way) else None, mid=np.asarray(mid, float), half=float(half) * 1.05, through=f.rstrip('+') in ('shaft', 'rod', 'big'))
