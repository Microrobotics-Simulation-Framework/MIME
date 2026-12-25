"""tsc.py: drawn scenes of the scorer. scene('family:i') -> rig, planes or None, words, ordinary. Own seed; no overlapping bodies; the tank walls are not on lattice planes."""
import numpy as np
import plan
from geom import Rig
from boxrig import BoxRig
from rigs import CapRig
SEED = 58113207
F = 99.


def unit(r):
    v = r.standard_normal(3); return v / np.linalg.norm(v)


def tank(r): return -r.uniform(4.15, 5.85, 3), r.uniform(4.15, 5.85, 3)


def nest(r, rig, near, L, m, share=0):
    """L nested regions round the point near: the first m unit cells a side, the others 4 parent cells. share: the next region lies on faces of the one outside it in so many directions"""
    o = np.clip(np.round(np.asarray(near) + 8 - m / 2 + r.uniform(-.5, .5, 3)).astype(int), 2, 14 - m); rig.L = L; rig.o.append(2 * o); rig.n.append(2 * m); D = r.permutation(3)[:share]; S = r.integers(0, 2, 3)
    for j in range(2, L + 1):
        a, n = rig.o[-1], rig.n[-1]; w = 4 if n > 6 or share == 0 else int(r.integers(2, 5)); lim = 0 if share else 1
        q = np.clip(np.round((np.asarray(near) + 8) * 2**(j - 1) - w / 2 + r.uniform(-.5, .5, 3)).astype(int), a + lim, a + n - w - lim)
        for d in range(3):
            if share:
                if d in D: q[d] = a[d] if S[d] == 0 else a[d] + n - w
                else: q[d] = np.clip(q[d], a[d] + 1, a[d] + n - w - 1)
        rig.o.append(2 * q); rig.n.append(2 * w)
    return rig


def body(r, c, lo, hi, small=1.):
    u = r.uniform; k = int(r.integers(3))
    if k == 0: a = u(.4, 1.7, 3) * small; return BoxRig([(c - a, c + a)], 0, None, 1., lo, hi), c + a * r.choice((-1, 1), 3), 'box %.2f %.2f %.2f' % tuple(a)
    if k == 1: R = u(.6, 1.9) * small; return CapRig([(c, c, R)], (), lo, hi), c + R * unit(r), 'ball %.2f' % R
    R, l, d = u(.4, 1.2) * small, u(.8, 2.8), unit(r); return CapRig([(c - d * l / 2, c + d * l / 2, R)], (), lo, hi), c + d * l / 2 + unit(r) * R, 'capsule %.2f %.2f' % (R, l)


def around(a, b, y, z, l, lz):
    """a slab a < x < b with one channel y..y+l, z..z+lz: four boxes that only touch"""
    return [((a, -F, -F), (b, y, F)), ((a, y + l, -F), (b, F, F)), ((a, y, -F), (b, y + l, z)), ((a, y, z + lz), (b, y + l, F))]


def turn(B, p): return [(np.array(a, float)[p], np.array(b, float)[p]) for a, b in B]


def scene(name):
    fam, i = name.split(':'); i = int(i); r = np.random.default_rng([SEED, sum(map(ord, fam)), i]); u = r.uniform; lo, hi = tank(r); L = 1 + i % 3; m = int(r.integers(3, 6)) if L < 3 else int(r.integers(3, 5)); c = u(-1.5, 1.5, 3); P = None
    if fam == 'ord':                                                     # one body, or two with a gap of 0.05 to 0.6
        if i % 4 < 2: g, near, w = body(r, c, lo, hi)
        elif i % 4 == 2:
            d = unit(r); R, S = u(.5, 1.3, 2); g_ = 10**u(-1.3, -.2); p = c - d * (R + g_ / 2); q = c + d * (S + g_ / 2); e = np.cross(d, unit(r)); e /= np.linalg.norm(e); l = u(0, 2); g = CapRig([(p, p, R), (q - e * l / 2, q + e * l / 2, S)], (), lo, hi); near = c; w = 'ball %.2f and capsule %.2f, gap %.2f' % (R, S, g_)
        else:
            g_ = u(.05, 1.5); g = Rig(u(-.5, .5, 3), unit(r), 4 - g_, h=1., L=0); near = g.C0 + 3 * g.d; w = 'ball in a ball, gap %.2f' % g_
        return nest(r, g, near, L, m), P, '%s, %d finer, %d wide' % (w, L, m), True
    if fam == 'chan':                                                    # a slab with a channel or a slit, width 10^-0.5 to 10^-6.5
        l = 10**-(.5 + 6 * (i + u()) / 16); a = u(-2, 1); t = u(.3, 1.6); y, z = u(-2.2, 2.2, 2); slit = i % 4 == 3; lz = u(1, 3) if slit else l; p = r.permutation(3); L = i % 3; B = turn(around(a, a + t, y, z, l, lz), p); near = np.array([a + t * r.integers(2), y, z + lz / 2])[p]; g = BoxRig(B, 0, None, 1., lo, hi)
        return (nest(r, g, near, L, m) if L else g), P, 'channel %.1e by %.1e, length %.2f, %d finer' % (l, lz, t, L), False
    if fam == 'film':                                                    # a film 1e-2 to 1e-5 between two boxes, a box and the tank, or a ball and a box; long ones cross several cells
        e = 10**-(2 + 3 * (i // 4 + u()) / 4); L = 1 + i % 2; p = r.permutation(3); m = min(m, 4); a, b = u(.6, 1.6, 2); y = u(1.2, 3., 2); s = u(-.4, .4, 2); x = c[0]; k = i % 4
        if k < 2: B = turn([((x - e / 2 - a, *(-y)), (x - e / 2, *y)), ((x + e / 2, *(s - y)), (x + e / 2 + b, *(s + y)))], p); g = BoxRig(B, 0, None, 1., lo, hi); near = np.array([x, y[0], y[1]])[p]; w = 'two boxes %.1f by %.1f' % tuple(2 * y)
        elif k == 2: d = p[0]; q = c.copy(); h = u(.5, 1.6, 3); q[d] = hi[d] - e - h[d]; g = BoxRig([(q - h, q + h)], 0, None, 1., lo, hi); near = q.copy(); near[d] = hi[d]; w = 'box and tank wall'
        else: R = u(.8, 1.6); q = np.array([x + e / 2 + R, 0, 0]); B = turn([((x - e / 2 - a, *(-y)), (x - e / 2, *y))], p); g = CapRig([(q[p], q[p], R)], B, lo, hi); near = np.array([x, 0, 0])[p]; w = 'ball %.2f on a box' % R
        return nest(r, g, near, L, m), P, '%s, film %.1e, %d finer' % (w, e, L), False
    if fam == 'deep':                                                    # a film 1e-5.5 to 1e-8 inside the middle of the room, away from lattice planes, long in one or two directions
        e = 10**-(5.5 + 2.5 * (i + u()) / 8); x = float(r.choice((-1., 0., 1.))) + u(.3, .7); y = np.array([u(2.4, 3.4), u(2.4, 3.4) if i % 2 else u(.6, .9)]); a, b = u(.6, 1.4, 2); s = u(-.3, .3, 2); p = r.permutation(3); L = 1 + i // 2 % 2; g = BoxRig(turn([((x - a, *(-y)), (x, *y)), ((x + e, *(s - y)), (x + e + b, *(s + y)))], p), 0, None, 1., lo, hi); near = np.array([x, u(-1, 1), u(-.5, .5)])[p]
        return nest(r, g, near, L, 3), P, 'two boxes %.1f by %.1f, film %.1e inside, %d finer' % (*(2 * y), e, L), False
    if fam == 'join':                                                    # regions that share a face in 1, 2 or 3 directions
        g, near, w = body(r, c, lo, hi); L = 2 + i % 2; m = int(r.integers(3, 5)); return nest(r, g, near, L, m, 1 + i % 3), P, '%s, %d regions sharing faces in %d directions' % (w, L, 1 + i % 3), False
    if fam == 'sliv':                                                    # a solid corner fills a whole tile but for a sheet, a column or a cube at its inner corner: 1e-3 to 1e-10 of the tile. Even: the planes are given and the tile is cut as said; odd: the form picks its planes
        k = 1 + i // 2 % 3; v = 10**-(3 + 7 * (i // 2 + u()) / 10); p = np.array([1., 1., 1.]) if i % 4 < 2 else np.array([2., 1., 2.]); s = r.choice((-1, 1), 3); far = hi * (s > 0) - lo * (s < 0); e = np.ones(3); T = np.minimum(far, 5) - p; e = far - p; q = r.permutation(3); e[q[:k]] = (v)**(1 / k) * T[q[:k]]; B = []; off = u(.2, .5)
        # solid = {x > p - off} less {x < p + e in the k directions}: inside the tile x > p only the box p..p+e is wet
        a = p - off; b = np.full(3, F)
        for d in q[:k]:
            A, C = a.copy(), b.copy(); A[d] = p[d] + e[d]; B.append((A, C)); b = b.copy(); b[d] = p[d] + e[d]
        # k 1: a sheet over the tile's face; 2: a column; 3: a cube at the corner, which has no way on but the tile's inner faces
        B = [(np.where(s > 0, A, -C), np.where(s > 0, C, -A)) for A, C in B]; near = s * p; L = 1 + i % 2 if i % 4 < 3 else 1; m = 3
        P = [tuple(sorted((float(s[d] * p[d]), float(-s[d] * 2)))) for d in range(3)] if i % 2 == 0 else None
        while True:
            z = BoxRig(B, 0, None, 1., lo, hi); g = nest(r, z, near + s * u(-1.5, .5, 3), L, m)
            if P is None or not plan.hits(g, P): break
        return g, P, 'tile cut to %.1e of itself in %d directions, at %s, planes %s, %d finer' % (v, k, (s * p).tolist(), 'given' if P else 'own', L), False
    if fam == 'tiny': lo, hi = -r.uniform(2.6, 2.9, 3), r.uniform(2.6, 2.9, 3); g = BoxRig([((-.6, -.5, -.7), (.5, .6, .4))], 0, None, 1., lo, hi); return nest(r, g, np.full(3, 1.), 1, 2), [(-1., 1.)] * 3 if i % 2 else None, 'small test', False
    raise KeyError(fam)
