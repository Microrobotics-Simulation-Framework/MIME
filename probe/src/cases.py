"""Scenes: name -> f(gap) giving (scene, points in x with sizes, points in y with sizes) for the graded reference lattice."""
import numpy as np, ga
from ga import Disc, box, Scene, Poly


def auto(sc, g):
    """grading points: corners of bodies, and the closest points of every pair of shapes"""
    px, py = [], []; a = max(g, 1e-3)
    B = [q for q in sc.solid]; Lx, Ly = sc.L
    pol = [np.array([[0, 0], [Lx, 0], [Lx, Ly], [0, Ly]], float)]
    for q in B:
        if isinstance(q, Poly):
            t = min(.06, np.hypot(*(q.V[1:] - q.V[:-1]).T).min() / 2.5)
            for v in q.V: px.append((v[0], t)); py.append((v[1], t))
    def near(q, z):
        if isinstance(z, Disc): return z.c + (q - z.c) / np.hypot(*(q - z.c)) * z.R
        V = z.V; n = len(V); best = None
        for k in range(n):
            u, w = V[k], V[(k + 1) % n]; t = np.clip((q - u) @ (w - u) / ((w - u) @ (w - u)), 0, 1); p = u + t * (w - u)
            if best is None or np.hypot(*(q - p)) < best[0]: best = np.hypot(*(q - p)), p
        return best[1]
    walls = [ga.Seg((0, 0), (Lx, 0)), ga.Seg((Lx, 0), (Lx, Ly)), ga.Seg((Lx, Ly), (0, Ly)), ga.Seg((0, Ly), (0, 0))]
    al = B + walls
    for i, u in enumerate(B):
        for z in al[i + 1:]:
            S = [u.c] if isinstance(u, Disc) else list(u.V); T = [] if isinstance(z, ga.Seg) else [z.c] if isinstance(z, Disc) else list(z.V)
            for q in S:
                p = near(q, z); r = near(p, u); d = np.hypot(*(p - r))
                if 1e-9 < d < 1: add(px, py, p, r, d, u, z)
            for q in T:
                p = near(q, u); r = near(p, z); d = np.hypot(*(p - r))
                if 1e-9 < d < 1: add(px, py, p, r, d, u, z)
    return px, py


def add(px, py, p, r, d, u, z):
    n = np.abs(p - r) / max(d, 1e-300); sm = isinstance(u, Disc) or isinstance(z, Disc)
    R = min([q.R for q in (u, z) if isinstance(q, Disc)] + [3.]); c = (p + r) / 2; al = .35 * np.sqrt(d * R) if sm else .5 * d
    sx, sy = (max(d / 2, al * n[1]) if n[1] > .02 else d / 2), (max(d / 2, al * n[0]) if n[0] > .02 else d / 2)
    px.append((c[0], sx)); py.append((c[1], sy))


def tilt(c, a, b, t, g):
    """box turned by t with its lowest corner at height g"""
    q = box((c, 0), a, b, t); return box((c, g - q.V[:, 1].min()), a, b, t)


L = (11., 8.)
C = {
 'c1': lambda g: Scene(L, [([Disc((4.1, 2 + g), 2)], True)]),
 'c2': lambda g: Scene(L, [([Disc((3.1, 2 + g), 2)], True), ([Disc((7.1 + g, 2 + g), 2)], True)]),
 'cor4': lambda g: Scene(L, [([Disc((2 + g, 2 + g), 2)], True)]),
 'cor1': lambda g: Scene(L, [([Disc((2 + g, 2 + g), 2)], True)], 'one'),
 'flat': lambda g: Scene(L, [([box((4.6, .7 + g), 3., 1.4)], True)]),
 'tilt1': lambda g: Scene(L, [([tilt(4.6, 3., 1.4, .1, g)], True)]),
 'tilt5': lambda g: Scene(L, [([tilt(4.6, 3., 1.4, .5, g)], True)]),
 'tip': lambda g: Scene(L, [([tilt(4.6, 2., 2., np.pi / 4, g)], True)]),
 'edge': lambda g: Scene(L, [([box((4.6, 1.25 + g), .02, 2.5)], True)]),
 'blade': lambda g: Scene(L, [([box((4.6, 1.25 + g), .3, 2.5)], True)]),
 'plate': lambda g: Scene(L, [([box((4.6, .01 + g), 2.5, .02)], True)]),
 'plate2': lambda g: Scene(L, [([box((4.6, .05 + g), 2.5, .1)], True)]),
 'step': lambda g: Scene(L, [([Disc((5.1, 3.3 + g), 1.8)], True), ([box((3.6, .75), 3., 1.5)], False)]),
 'pist': lambda g: Scene((5., 7.), [([box((2.5, 3.2), 5 - 2 * g, 1.6)], True)]),
 'cav': lambda g: Scene((3. + 2 * g, 3. + 2 * g), [([Disc((1.5 + g, 1.5 + g), 1.5)], True)]),
 'cav1': lambda g: Scene((3. + 2 * g, 3. + 2 * g), [([Disc((1.5 + g, 1.5 + g), 1.5)], True)], 'one'),
 'lid4': lambda g: lid(g, 'four'), 'lid1': lambda g: lid(g, 'one'), 'gate': lambda g: gate(g),
 'co6': lambda g: Scene((17., 16.), [([Disc((6 + g, 6 + g), 6)], True)]),
 'u52': lambda g: Scene((19., 15.), [([Disc((6., 5 + g), 5)], True), ([Disc((6 + np.sqrt((7 + g)**2 - 9.), 2 + g), 2)], True)]),
 'u21': lambda g: Scene(L, [([Disc((3., 2 + g), 2)], True), ([Disc((3. + np.sqrt((3.2 + g)**2 - .64), 1.2 + g), 1.2)], True)]),
 'c3': lambda g: Scene(L, [([Disc((3.1, 2 + g), 2)], True), ([Disc((7.1 + g, 2 + g), 2)], True), ([Disc((5.1 + g / 2, 2 + g + (4 + g) * .75**.5), 2)], True)]),
 'r20': lambda g: r20(g),
 'four': lambda g: four(g),
 'boxes': lambda g: Scene(L, [([box((3., .8 + g), 2.6, 1.6)], True), ([box((5.4 + g, .8 + g), 2.2, 1.6)], True)]),
}


def lid(g, w):
    """a disc as a lid over a chamber in the floor, at the gap g from the two edges of the chamber"""
    d = 1.35; y = 1.8 + np.sqrt((1.9 + g)**2 - d * d)
    return Scene(L, [([Disc((4.35, y), 1.9)], True), ([box((1.5, .9), 3., 1.8)], False), ([box((8.35, .9), 5.3, 1.8)], False)], w)


def gate(g):
    """the same chamber, whose right side is a fixed block with a channel of height 2 g under it (length 1.6): the way out"""
    d = 1.35; y = 1.8 + np.sqrt((1.9 + g)**2 - d * d)
    return Scene(L, [([Disc((4.35, y), 1.9)], True), ([box((6.5, .9 + g), 1.6, 1.8 - 2 * g)], False, 'island'), ([box((1.5, .9), 3., 1.8)], False)])


def r20(g):
    """a small disc (radius 0.15) in the notch between a big one (radius 3) and the floor, gap g to both"""
    R, r = 3., .15; X = np.sqrt((R + r + g)**2 - (R - r)**2)
    return Scene(L, [([Disc((3.6, R + g), R)], True), ([Disc((3.6 + X, r + g), r)], True)])


def four(g):
    """three discs and a box, all near ones at the gap g"""
    a, b, c = 1.5, 1.2, 1.0; X = np.sqrt((a + b + g)**2 - (a - b)**2); A, B = np.array([2.2, a + g]), np.array([2.2 + X, b + g])
    d = B - A; D = np.hypot(*d); p, q = a + c + g, b + c + g; u = (p * p - q * q + D * D) / 2 / D; v = np.sqrt(p * p - u * u); d = d / D; Z = A + u * d + v * np.array([-d[1], d[0]])
    return Scene(L, [([Disc(A, a)], True), ([Disc(B, b)], True), ([Disc(Z, c)], True), ([box((B[0] + b + g + .9, .7 + g), 1.8, 1.4)], True)])


def ordinary(k):
    """drawn poses: one or two bodies, discs and boxes, gaps 0.5 to 3"""
    r = np.random.default_rng(1000 + k)
    while 1:
        B = []
        for _ in range(1 + k % 2):
            c = r.uniform((1, 1), (10, 7))
            B.append(Disc(c, r.uniform(.8, 2)) if r.random() < .5 else box(c, r.uniform(1, 3), r.uniform(.6, 2), r.uniform(0, np.pi)))
        def P(q): t = np.linspace(0, 1, 60); return np.array([q.c + q.R * np.array([np.cos(6.3 * s), np.sin(6.3 * s)]) for s in t]) if isinstance(q, Disc) else np.concatenate([q.V[i] + (q.V[(i + 1) % 4] - q.V[i]) * t[:, None] for i in range(4)])
        Q = [P(q) for q in B]; d = [min(p[:, 0].min(), L[0] - p[:, 0].max(), p[:, 1].min(), L[1] - p[:, 1].max()) for p in Q]
        if len(Q) == 2: d.append(np.hypot(*(Q[0][:, None] - Q[1][None]).transpose(2, 0, 1)).min())
        if len(Q) == 2 and (inside(B[0], B[1].c) or inside(B[1], B[0].c)): continue
        if .5 <= min(d) <= 3: return Scene(L, [([q], True) for q in B])


def inside(q, p):
    if isinstance(q, Disc): return np.hypot(*(p - q.c)) < q.R
    V = q.V; return all(np.cross(V[(i + 1) % 4] - V[i], p - V[i]) > 0 for i in range(4)) if 0 else all(((V[(i + 1) % 4] - V[i])[0] * (p - V[i])[1] - (V[(i + 1) % 4] - V[i])[1] * (p - V[i])[0]) > 0 for i in range(4))
