"""scene.py: random scenes of rigid bodies in a ball cavity, as plain numbers; make(c) builds the rig.
kinds: pack trio corner plate bend tiny through film align (rooms and plates parallel to the lattice at round decimal places)
Every scene carries nest depth, lattice size, step mass and a viscosity field drawn apart from the shape."""
import math
import numpy as np
from geom import Rig, RULE
from parts import Ellipsoid, Capsule, Box, Body

KINDS = ('pack', 'trio', 'corner', 'plate', 'bend', 'tiny', 'through', 'film', 'align')


def rot(r, ang=None):
    """a turn: free, or by a given small angle about a random axis"""
    if ang is None:
        q = r.standard_normal(4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    a = r.standard_normal(3)
    a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + 2 * math.sin(ang / 2)**2 * K @ K


unit = lambda r: (lambda v: v / np.linalg.norm(v))(r.standard_normal(3))
ball = lambda c, a: dict(kind='ellipsoid', c=list(map(float, c)), axes=[float(a)] * 3, R=np.eye(3).tolist())
ell = lambda c, ax, R: dict(kind='ellipsoid', c=list(map(float, c)), axes=list(map(float, ax)), R=np.asarray(R).tolist())
box = lambda c, hs, R=np.eye(3): dict(kind='box', c=list(map(float, c)), half=list(map(float, hs)), R=np.asarray(R).tolist())
cap = lambda p, q, r_: dict(kind='capsule', p=list(map(float, p)), q=list(map(float, q)), r=float(r_))
lu = lambda r, a, b: float(10**r.uniform(a, b))


def gapw(r):
    """gap: exact contact, or log-uniform"""
    return 0.0 if r.random() < 0.1 else lu(r, -5, -0.5)


FORCE = False                                                       # True: walls exactly parallel to the lattice take a drawn small angle instead


def draw(seed, i, kind=None):
    r = np.random.default_rng((seed, i))
    k = kind or KINDS[i % len(KINDS)]
    cav = r.uniform(-0.99, 0.99, 3)
    B, mid, note = [], None, {}
    if k == 'pack':                                                 # balls dropped one on another until each is at a small gap from one before
        n = int(r.integers(4, 13))
        P = [(cav + r.uniform(-1.5, 1.5, 3), r.uniform(0.7, 1.8))]
        while len(P) < n:
            for _ in range(200):
                c0, a0 = P[r.integers(len(P))]
                a, g = r.uniform(0.6, 1.8), gapw(r)
                c = c0 + (a0 + a + g) * unit(r)
                if np.linalg.norm(c - cav) + a < 6.98 and all(np.linalg.norm(c - q) > a + b + 1e-9 for q, b in P if q is not c0):
                    if len(P) == 1:
                        mid = c0 + (a0 + g / 2) * (c - c0) / np.linalg.norm(c - c0)
                    P.append((c, a))
                    break
            else:
                break
        B = [[ball(c, a) for c, a in P[0::2]], [ball(c, a) for c, a in P[1::2]]]
    elif k == 'trio':                                               # three or four round bodies all near one point
        n, mid = int(r.integers(3, 5)), cav + r.uniform(-1.5, 1.5, 3)
        g, D = lu(r, -3, -0.3), []
        while len(D) < n:
            v = unit(r)
            if all(v @ w < 0.0 for w in D) or (n == 4 and all(v @ w < -0.2 for w in D)):
                D.append(v)
        T = []
        for v in D:
            a = r.uniform(0.6, 2.4)
            others = [w for w in D if w is not v]
            c = max(v @ w for w in others)
            T.append([v, a])
        # pushed together along their directions until the least gap is g
        t = max((T[p][1] + T[q][1]) / math.sqrt(2 - 2 * T[p][0] @ T[q][0]) for p in range(n) for q in range(p))
        t = t * (1 + 1e-12)
        for _ in range(60):
            e = min(np.linalg.norm(t * (T[p][0] - T[q][0])) - T[p][1] - T[q][1] for p in range(n) for q in range(p)) - g
            t -= e / 1.9
            if abs(e) < 1e-13:
                break
        B = [[ball(mid + t * v, a)] for v, a in T[:2]] + [[ball(mid + t * v, a) for v, a in T[2:]]]
    elif k == 'corner':                                             # a room corner of two or three walls, turned a little, and a body near it
        ang = r.choice([0.0, lu(r, -9, -1), None], p=[0.4, 0.4, 0.2])
        if FORCE and ang == 0:
            ang = float(10**np.random.default_rng((seed, i, 7)).uniform(-7, -1))
        R = np.eye(3) if ang == 0 else rot(r, ang)
        mid = cav + r.uniform(-1.5, 1.5, 3)
        t, W = r.uniform(0.4, 1.0), []
        for d in range(int(r.integers(2, 4))):
            hs = np.full(3, 9.0)
            hs[d] = t
            c = np.zeros(3)
            c[d] = -t
            W.append(box(mid + R @ c, hs, R))
        a, g = r.uniform(0.3, 1.8), np.array([lu(r, -4, 0) for _ in range(3)])
        c = R @ (a + g)
        b = ball(mid + c, a) if r.random() < 0.5 else box(mid + R @ (np.array([a, 0.7 * a, 1.2 * a]) + g), [a, 0.7 * a, 1.2 * a], R @ rot(r, lu(r, -9, -2)) if r.random() < 0.5 else R)
        B = [[b], W]
        note = dict(angle=ang)
    elif k == 'plate':                                              # a thin plate at a small angle, a ball over it
        ang = lu(r, -8, -0.5)
        R = rot(r, ang)
        t, mid = lu(r, -3, -0.5), cav + r.uniform(-1.5, 1.5, 3)
        hs = np.array([r.uniform(1.5, 4), r.uniform(1.5, 4), t])
        a, g = r.uniform(0.6, 2.5), lu(r, -3, 0)
        s = np.sign(r.standard_normal())
        B = [[box(mid, hs, R)], [ball(mid + s * R @ np.array([r.uniform(-1, 1), r.uniform(-1, 1), t + g + a]), a)]]
        note = dict(angle=ang, thick=2 * t)
    elif k == 'bend':                                               # a thick wall with a bent channel: two slabs whose square holes are shifted, a room between
        w, T = lu(r, -2, 0.3), r.uniform(0.5, 1.2)
        ang = r.choice([0.0, lu(r, -7, -1), None], p=[0.4, 0.3, 0.3])
        if FORCE and ang == 0:
            ang = float(10**np.random.default_rng((seed, i, 7)).uniform(-7, -1))
        R = np.eye(3) if ang == 0 else rot(r, ang)
        mid = cav + r.uniform(-1, 1, 3)
        W, sh = [], r.uniform(-1.2, 1.2, 2)
        gap = lu(r, -2, 0.0)
        for x, y in ((-(T + gap / 2), 0 * sh), (T + gap / 2, sh)):
            for d in (1, 2):
                for s in (-1, 1):
                    c, hs = np.array([x, 0, 0.0]), np.array([T, 9.0, 9.0])
                    c[d], hs[d] = y[d - 1] + s * (w / 2 + 4.5), 4.5
                    W.append(box(mid + R @ c, hs, R))
        a = r.uniform(0.3, 1.2)
        B = [[ball(mid + R @ np.array([2 * T + gap / 2 + a + lu(r, -2, 0), sh[0], sh[1]]), a)], W]
        note = dict(width=w, slot=gap, angle=ang)
    elif k == 'tiny':                                               # a large body with small ones close to its skin
        c0, a0 = cav + r.uniform(-1.5, 1.5, 3), r.uniform(2.5, 4.0)
        S = []
        for _ in range(int(r.integers(2, 9))):
            a, v = lu(r, -2.3, -0.4), unit(r)
            c = c0 + (a0 + a * (1 + gapw(r))) * v
            if np.linalg.norm(c - cav) + a < 6.9 and all(np.linalg.norm(c - q) > a + b for q, b in S):
                S.append((c, a))
        mid = S[0][0]
        if r.random() < 0.5:
            B = [[ell(c0, [a0, a0, a0], np.eye(3))], [ball(c, a) for c, a in S]]
        else:
            R = rot(r)
            hs = a0 * r.uniform(0.4, 0.75, 3)
            S2 = []
            for _, a in S:
                u = r.uniform(-1, 1, 3) * hs
                d = r.integers(3)
                u[d] = hs[d] + a * (1 + gapw(r))
                S2.append((c0 + R @ u, a))
            S2 = [q for i_, q in enumerate(S2) if all(np.linalg.norm(q[0] - p[0]) > q[1] + p[1] for p in S2[:i_])]
            mid = S2[0][0]
            B = [[box(c0, hs, R)], [ball(c, a) for c, a in S2]]
    elif k == 'through':                                            # bodies cut by the outer wall
        for j in range(2):
            v = unit(r)
            q = cav + 7 * v
            typ = r.integers(3)
            a = r.uniform(0.5, 2.0)
            if typ == 0:
                B.append([ball(q + r.uniform(-0.9, 0.9) * a * v, a)])
            elif typ == 1:
                B.append([box(q, [a, 0.6 * a, r.uniform(0.1, 1) * a], rot(r))])
            else:
                B.append([cap(q - r.uniform(1, 5) * v, q + 1.0 * v, 0.5 * a)])
            if j == 0:
                s = unit(r)
                s -= (s @ v) * v
                mid = q + a * s / np.linalg.norm(s)
                mid = cav + 7 * (mid - cav) / np.linalg.norm(mid - cav)
    elif k == 'film':                                               # two smooth bodies, one long, small gap
        c, R = cav + r.uniform(-1.5, 1.5, 3), rot(r)
        ax, g = r.uniform(0.5, 2.8, 3), lu(r, -4, -1)
        E_, v = Ellipsoid(c, ax, R), unit(r)
        x = R @ (ax**2 * (R.T @ v)) / math.sqrt(((ax * (R.T @ v))**2).sum())
        a, u = r.uniform(0.3, 1.5), np.cross(v, unit(r))
        u /= np.linalg.norm(u)
        L_ = r.uniform(0.5, 2.5)
        p = c + x + (g + a) * v
        B, mid = [[ell(c, ax, R)], [cap(p - L_ * u, p + L_ * u, a)]], c + x + 0.5 * g * v
        note = dict(gap=g)
    elif k == 'align':                                              # parts as a drawing has them: parallel to the axes, places in tenths; the sums made in doubles
        cav = np.round(cav, 1)
        q = lambda v: np.array([0.1 * round(10 * float(z)) for z in v])
        mid = q(cav + r.uniform(-2, 2, 3))
        hs = np.maximum(q(r.uniform(0.2, 2.0, 3)), 0.1)
        g, d = 0.1 * int(r.integers(1, 8)), int(r.integers(3))
        h2 = np.maximum(q(r.uniform(0.2, 2.0, 3)), 0.1)
        c2 = mid + q(r.uniform(-0.8, 0.8, 3))
        c2[d] = mid[d] + hs[d] + g + h2[d]
        B = [[box(mid, hs)], [box(c2, h2)]]
        if r.random() < 0.5:                                        # a shaft along an axis
            e = np.zeros(3)
            e[int(r.integers(3))] = 1.5
            B[1] = [cap(c2 - e, c2 + e, 0.1 * int(r.integers(2, 9)))]
            c2[d] = mid[d] + hs[d] + g + B[1][0]['r']
            B[1] = [cap(c2 - e, c2 + e, B[1][0]['r'])]
        mid = mid.copy()
        mid[d] += hs[d] + 0.5 * g
    if k != 'align' and r.random() < 0.25:                          # the nest somewhere else: size changes cut the narrow places
        mid = mid + r.uniform(-1.5, 1.5, 3)
    L = int(r.choice([1, 2, 3, 4, 5, 6, 8], p=[.12, .18, .3, .15, .15, .06, .04]))
    al = 0.0 if r.random() < 0.5 else lu(r, -6, 8)
    mu = None
    if r.random() < 0.3:
        mu = dict(ratio=lu(r, -4, 4), n=unit(r).tolist(), at=(np.asarray(mid) + r.uniform(-1, 1, 3)).tolist(), rho=lu(r, -3, 3))
    return dict(name='%s_%d' % (k, i), kind=k, seed=seed, i=i, cavity=dict(c=cav.tolist(), r=7.0), mid=np.asarray(mid, float).tolist(), h=1.0, L=L, m=float(r.choice([2.0, 3.0])), alpha=al, mu=mu,
                bodies=[dict(centre=np.mean([p['c'] if 'c' in p else 0.5 * (np.array(p['p']) + p['q']) for p in b], 0).tolist(), length=2.0, parts=b) for b in B], note=note)


def part(p):
    return Capsule(p['p'], p['q'], p['r']) if p['kind'] == 'capsule' else Box(p['c'], p['half'], np.array(p['R'])) if p['kind'] == 'box' else Ellipsoid(p['c'], p['axes'], np.array(p['R']))


class Scene(Rig):
    def __init__(s, c):
        s.c = c
        super().__init__([Body([part(p) for p in b['parts']], b['centre'], b['length']) for b in c['bodies']], Ellipsoid(c['cavity']['c'], c['cavity']['r']), c['mid'], c['h'], c['L'], c['m'], tol=c.get('tol', 1e-6), order=c.get('order', None if any(p['kind'] == 'box' for b in c['bodies'] for p in b['parts']) else 6))
        s.beta = c['alpha'] / s.hk(s.L)**2

    def side(s, X, a):
        m = s.c['mu']
        return np.where((X - np.array(m['at'])) @ np.array(m['n']) > 0, a, 1.0)

    def mu(s, X):
        return np.ones(len(X)) if s.c['mu'] is None else s.side(X, s.c['mu']['ratio'])

    def rho(s, X):
        return np.ones(len(X)) if s.c['mu'] is None else s.side(X, s.c['mu']['rho'])
