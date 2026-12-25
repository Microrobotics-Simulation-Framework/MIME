"""poly.py: a cavity made of convex six-sided pieces that meet in whole faces: two chambers joined by one duct with one mitred bend, turned and shifted against the lattice. Cells and squares are cut exactly (convex clipping); same interface as geom.Rig without a moving body."""
import itertools
import math
import numpy as np
import disc
from geom import Rig, G4, W4, GUARD, gauss01

G6, W6 = gauss01(6)
FACES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
CUBE = np.array(list(itertools.product((0, 1), repeat=3)), float)


def simplex(k):
    """Duffy points on the unit simplex: weights sum to 1"""
    g, w = (G4, W4) if k == 3 else (G6, W6)
    if k == 3:
        a, b, c = [x.ravel() for x in np.meshgrid(g, g, g, indexing='ij')]
        W = np.einsum('i,j,k->ijk', w, w, w).ravel() * a * a * b * 6
        return np.stack([1 - a, a * (1 - b), a * b * (1 - c), a * b * c], 1), W
    a, b = [x.ravel() for x in np.meshgrid(g, g, indexing='ij')]
    return np.stack([1 - a, a * (1 - b), a * b], 1), np.outer(w, w).ravel() * a * 2


S3, S2 = simplex(3), simplex(2)


def clip(P, n, c):
    """polygon P (k,3), keep n.x <= c; -> polygon and the points made on the plane"""
    s = P @ n - c
    if (s <= 0).all():
        return P, []
    if (s >= 0).all():
        return P[:0], []
    out, cut = [], []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        if s[i] <= 0:
            out.append(P[i])
        if (s[i] < 0 < s[j]) or (s[j] < 0 < s[i]):
            a, b = (i, j) if s[i] < s[j] else (j, i)                  # one formula for both walks of an edge
            x = P[a] + (P[b] - P[a]) * (s[a] / (s[a] - s[b]))
            out.append(x), cut.append(x)
    return np.array(out).reshape(-1, 3), cut


def solid(faces, n, c):
    """convex solid as a list of polygons, cut by a half space"""
    out, cap = [], []
    for P in faces:
        Q, x = clip(P, n, c)
        if len(Q) >= 3:
            out.append(Q)
        cap += x
    if len(cap) >= 3 and out:
        X = np.array(cap)
        m = X.mean(0)
        u = X[np.argmax(np.linalg.norm(X - m, axis=1))] - m
        u /= np.linalg.norm(u)
        v = np.cross(n / np.linalg.norm(n), u)
        X = X[np.argsort(np.arctan2((X - m) @ v, (X - m) @ u))]
        out.append(X)
    return out


class Poly(Rig):
    def __init__(s, pieces, walls, L=0, mid=None, m=1.0, h=1.0):
        """pieces: (normals, bounds) of convex sets with disjoint insides; walls: convex polygons (k,3) that bound their union"""
        s.pieces, s.walls = pieces, walls
        s.org, s.h, s.L, s.m = np.full(3, -8.0), h, L, m
        s.n0 = int(round(16 / h))
        s.o, s.n = [np.zeros(3, int)], [s.n0]
        for k in range(1, L + 1):
            hw, hp = m * h / 2**k, h / 2**(k - 1)
            lo = np.floor((mid - hw - s.org) / hp).astype(int)
            hi = np.ceil((mid + hw - s.org) / hp).astype(int)
            M = min(int((hi - lo).max()), s.n[k - 1])
            lo = np.clip(lo, s.o[k - 1], s.o[k - 1] + s.n[k - 1] - M)
            s.o.append(2 * lo), s.n.append(2 * M)
        s.C0, s.C1 = np.array([1e3, 0, 0]), np.zeros(3)
        s.wn = []
        for P in walls:
            e = np.roll(P, -1, 0) - P
            nn = sum(np.cross(P[i] - P[0], P[(i + 1) % len(P)] - P[0]) for i in range(1, len(P) - 1))
            nn = nn / np.linalg.norm(nn)
            s.wn.append((P, e, nn, np.cross(nn, e), (e**2).sum(1)))      # inward normals of the edges

    def fields(s, X):
        n = len(X)
        ph, g = np.zeros(n), np.zeros((n, 3))
        for P, e, nn, inn, ee in s.wn:
            r = X[:, None] - P[None]
            d = r[:, 0] @ nn
            ins = (np.einsum('nec,ec->ne', r, inn) >= 0).all(1)
            t = np.clip(np.einsum('nec,ec->ne', r, e) / ee, 0, 1)
            v = r - t[..., None] * e
            q = (v**2).sum(-1)
            v = v[np.arange(n), q.argmin(1)]
            v = np.where(ins[:, None], d[:, None] * nn, v)
            a = np.maximum(np.linalg.norm(v, axis=1), GUARD)
            ph += 1 / a
            g -= v / a[:, None]**3
        w = 1 / (1 + s.h * ph)
        return w, -s.h * w[:, None]**2 * g, np.zeros(n), np.zeros((n, 3))

    V = lambda s, X: np.zeros((len(X), 3, 6))
    gradV = lambda s: np.zeros((3, 3, 6))

    def bits(s, x0, h):
        """wet solids of a cell: (tensor rule fits, faces)"""
        C = x0 + h * CUBE
        for N, c in s.pieces:
            q = C @ N.T - c
            if (q.min(0) >= 0).any():
                continue
            if (q <= 0).all():
                yield True, C
                return
            F = [C[f] for f in FACES]
            for n, b in zip(N, c):
                F = solid(F, n, b)
                if len(F) < 4:
                    break
            else:
                yield False, F

    def cell(s, x0, h):
        """points, weights, box of the wet part"""
        P, W, lo, hi = [], [], np.full(3, np.inf), np.full(3, -np.inf)
        for whole, F in s.bits(x0, h):
            if whole:
                X = np.stack(np.meshgrid(G4, G4, G4, indexing='ij'), -1).reshape(-1, 3)
                return x0 + h * X, h**3 * np.einsum('i,j,k->ijk', W4, W4, W4).ravel(), x0.copy(), x0 + h
            A = np.concatenate(F)
            m, any_ = A.mean(0), False
            for Q in F:
                for i in range(1, len(Q) - 1):
                    T = np.array([m, Q[0], Q[i], Q[i + 1]])
                    v = abs(np.linalg.det(T[1:] - m)) / 6
                    if v > 0:
                        P.append(S3[0] @ T), W.append(S3[1] * v)
                        any_ = True
            if any_:
                lo, hi = np.minimum(lo, A.min(0)), np.maximum(hi, A.max(0))
        if not P:
            return None
        return np.concatenate(P), np.concatenate(W), np.maximum(lo, x0), np.minimum(hi, x0 + h)

    def face_quad(s, x0, h, d):
        E = (np.zeros((0, 3)), np.zeros(0))
        u, v = np.eye(3)[(d + 1) % 3] * h, np.eye(3)[(d + 2) % 3] * h
        P, W = [], []
        for N, c in s.pieces:
            Q = np.array([x0, x0 + u, x0 + u + v, x0 + v])
            q = Q @ N.T - c
            if (q.min(0) >= 0).any():
                continue
            for n, b in zip(N, c):
                Q = clip(Q, n, b)[0]
                if len(Q) < 3:
                    break
            else:
                m = Q.mean(0)
                for i in range(len(Q)):
                    T = np.array([m, Q[i], Q[(i + 1) % len(Q)]])
                    a = np.linalg.norm(np.cross(T[1] - m, T[2] - m)) / 2
                    if a > 0:
                        P.append(S2[0] @ T), W.append(S2[1] * a)
        return ((np.concatenate(P), np.concatenate(W)) if P else E), E


def find_leaves(self):
    """as disc.py, but the box of a cell's wet part is the true one"""
    r = self.rig
    self.leaves, self.drywet = [], 0
    for k in range(r.L + 1):
        h = r.hk(k)
        for J in itertools.product(range(r.n[k]), repeat=3):
            I = tuple(int(r.o[k][d]) + J[d] for d in range(3))
            if r.refined(k, I):
                continue
            x0 = r.org + h * np.array(I)
            q = r.cell(x0, h)
            if q is None:
                continue
            lf = disc.Leaf()
            lf.k, lf.I, lf.x0, lf.h, lf.q, lf.vol = k, I, x0, h, q[:2], float(q[1].sum())
            lf.a, lf.l = q[2], q[3] - q[2]
            lf.md = (((q[0] - x0) / h) * q[1][:, None]).sum(0) / lf.vol
            self.leaves.append(lf)
    self.leafid = {(lf.k, lf.I): i for i, lf in enumerate(self.leaves)}


disc.Disc.find_leaves = find_leaves


def turn(r, ang=None):
    if ang is None:
        q = r.standard_normal(4)
        w, x, y, z = q / np.linalg.norm(q)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    a = r.standard_normal(3)
    a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + 2 * math.sin(ang / 2)**2 * K @ K


def draw(seed, i):
    """one scene as plain numbers. angle: between the two arms, 60 to 170 degrees; gap in cells"""
    r = np.random.default_rng((seed, i))
    u = r.uniform
    # stratified: the gap over 0.3 to 1e-4 and the angle over its range, in separate orders over 60 scenes
    g60 = np.random.default_rng((seed, 999))
    pg, pa = g60.permutation(60), g60.permutation(60)
    gap = 10**(math.log10(.3) + (math.log10(1e-4) - math.log10(.3)) * (pg[i % 60] + u()) / 60)
    ang = 60 + 110 * (pa[i % 60] + u()) / 60
    duct = i % 4 == 3                                                # every fourth: a square duct in place of a wide slot
    b = gap if duct else u(.4, 1.3)
    tilt = 10**u(-7, -1) if i % 4 == 1 else None                      # every fourth: nearly in line with the lattice
    c = dict(i=i, seed=seed, gap=gap, angle=ang, width=b, duct=duct, tilt=tilt, L=int(r.choice([0, 1, 2], p=[.5, .3, .2])), arm=[u(.7, 1.4), u(.7, 1.4)], deep=[u(.8, 1.3), u(.8, 1.3)], side=[u(.5, 1.), u(.5, 1.)], tall=[u(.2, .6) for _ in range(4)], at=(u(-.5, .5, 3)).tolist(), R=turn(r, tilt).tolist())
    k = c['scale'] = [1., 1., 1.5, 1., 2.][i % 5]                      # larger scenes: everything but the gap
    if k > 1:
        for q in ('arm', 'deep', 'side', 'tall'):
            c[q] = [k * x for x in c[q]]
        if not duct:
            c['width'] *= k
    return c


def apart(r):
    return all((r.o[k + 1] > 2 * r.o[k]).all() and (r.o[k + 1] + r.n[k + 1] < 2 * (r.o[k] + r.n[k])).all() for k in range(1, r.L))


def harder(seed, i, kind):
    """second and third sets. deep: gaps 1e-4 to 1e-8 of a cell. line: the first arm in line with the lattice to 1e-9 .. 1e-3, one of its walls 1e-9 .. 1e-2 of a cell beside a lattice plane"""
    c = draw(seed, i)
    r = np.random.default_rng((seed, i, 77))
    u, g60 = r.uniform, np.random.default_rng((seed, 998)).permutation(24)
    lo, hi = (-8, -4) if kind == 'deep' else (-5, math.log10(.3))
    c['gap'] = 10**(lo + (hi - lo) * (g60[i % 24] + u()) / 24)
    if c['duct']:
        c['width'] = c['gap']
    c['kind'], c['nest'] = kind, 2.0
    if kind == 'line':
        c['tilt'] = 10**u(-9, -3)
        h2 = math.radians(c['angle']) / 2
        t, n = np.array([math.cos(h2), math.sin(h2), 0]), np.array([-math.sin(h2), math.cos(h2), 0])
        pm = np.eye(3)[r.permutation(3)]
        if np.linalg.det(pm) < 0:
            pm[2] *= -1
        R = turn(r, c['tilt']) @ pm.T @ np.stack([t, n, [0, 0, 1.]])  # first arm along a lattice axis
        c['off'] = float(r.choice([-1, 1]) * 10**u(-9, -2))
        # the wall at -gap/2 goes to a lattice plane plus off, at the middle of the arm
        sh = np.array([-.6 * math.cos(h2), 0, 0])
        x = np.array(c['at']) + R @ (sh + c['arm'][0] / 2 * t - c['gap'] / 2 * n)
        k = int(np.argmax(abs(R @ n)))
        at = np.array(c['at'])
        at[k] += round(x[k]) + c['off'] - x[k]
        c['at'], c['R'] = at.tolist(), R.tolist()
    return c


def make(c):
    R, at, g, b, h2 = np.array(c['R']), np.array(c['at']), c['gap'], c['width'], math.radians(c['angle']) / 2
    pieces, walls = [], []
    out = lambda X: at + (np.asarray(X, float)) @ R.T
    shift = -0.6 * math.cos(h2)                                       # brings the middle of the scene to the origin
    for q, s in ((0, 1.), (1, -1.)):
        t, n = np.array([math.cos(h2), s * math.sin(h2), 0]), np.array([-s * math.sin(h2), math.cos(h2), 0])     # along the arm; across it
        z = np.array([0, 0, 1.])
        n = n * s                                                     # n points away from the inside of the bend for both arms
        n = np.array([-math.sin(h2), s * math.cos(h2), 0])
        La, dp = c['arm'][q], c['deep'][q]
        lo = lambda e: -e * n[1] / t[1]                               # where the wall at offset e meets the mitre plane y = 0
        inn = 0.9 * min(La * math.tan(h2), 1.0)                       # the chamber's reach towards the other arm: stays on its own side
        inn = max(min(inn, c['side'][q] + .3), g)
        up, z0, z1 = c['side'][q] + g / 2, -c['tall'][2 * q] - b / 2, b / 2 + c['tall'][2 * q + 1]
        P = lambda a, e, zz: out(np.array([shift, 0, 0]) + a * t + e * n + zz * z)
        ey = np.array([0, -s, 0.])
        o = out(np.array([shift, 0, 0]))

        def half(v, lim):
            v = R @ v
            return v, lim + v @ o
        arm = [half(-n, g / 2), half(n, g / 2), half(ey, 0.), half(t, La), half(-z, b / 2), half(z, b / 2)]
        room = [half(-t, -La), half(t, La + dp), half(-n, inn), half(n, up), half(-z, -z0), half(z, z1)]
        for H in (arm, room):
            pieces.append((np.array([v for v, _ in H]), np.array([l for _, l in H])))
        for e in (-g / 2, g / 2):
            walls.append(np.array([P(lo(e), e, -b / 2), P(La, e, -b / 2), P(La, e, b / 2), P(lo(e), e, b / 2)]))
        for zz in (-b / 2, b / 2):
            walls.append(np.array([P(lo(-g / 2), -g / 2, zz), P(La, -g / 2, zz), P(La, g / 2, zz), P(lo(g / 2), g / 2, zz)]))
        A, B = La, La + dp
        rect = lambda a, e0, e1, y0, y1: np.array([P(a, e0, y0), P(a, e1, y0), P(a, e1, y1), P(a, e0, y1)])
        walls.append(rect(B, -inn, up, z0, z1))
        for e in (-inn, up):
            walls.append(np.array([P(A, e, z0), P(B, e, z0), P(B, e, z1), P(A, e, z1)]))
        for y in (z0, z1):
            walls.append(np.array([P(A, -inn, y), P(B, -inn, y), P(B, up, y), P(A, up, y)]))
        walls += [rect(A, -inn, -g / 2, z0, z1), rect(A, g / 2, up, z0, z1), rect(A, -g / 2, g / 2, z0, -b / 2), rect(A, -g / 2, g / 2, b / 2, z1)]
    mid = out(np.array([shift, 0, 0])) + 0.13
    m = c.get('nest', 1.0)
    rig = Poly(pieces, walls, c['L'], mid, m)
    while c.get('nest') and not apart(rig):                           # a region's surface may not lie on the next one's
        m += .25
        rig = Poly(pieces, walls, c['L'], mid, m)
    c['nest_used'] = m
    vols = []
    for q in (0, 1):
        La, dp = c['arm'][q], c['deep'][q]
        inn = max(min(0.9 * min(La * math.tan(h2), 1.0), c['side'][q] + .3), g)
        vols += [g * b * La, dp * (inn + c['side'][q] + g / 2) * (c['tall'][2 * q] + c['tall'][2 * q + 1] + b)]
    rig.volume = float(sum(vols))
    rig.rooms = [(R @ np.array([math.cos(h2), s, 0]) * 1, 0) for s in (1, -1)]
    rig.side = lambda X: (X - out(np.array([shift, 0, 0]))) @ (R @ np.array([0, 1., 0]))      # sign tells the arm
    rig.along = lambda X: np.stack([(X - out(np.array([shift, 0, 0]))) @ (R @ np.array([math.cos(h2), s * math.sin(h2), 0])) for s in (1, -1)], 1)
    return rig
