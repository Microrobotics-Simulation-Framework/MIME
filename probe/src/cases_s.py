"""cases.py: drawn scenes with one to three finer regions. scene('family:i') -> rig, tile planes, words, ordinary?"""
import numpy as np
from geom import Rig
from boxrig import BoxRig
from rigs import CapRig
SEED = 271806
LO, HI, F = np.array([-5.52, -5.38, -5.61]), np.array([5.44, 5.63, 5.29]), 99.
TP = (-2, 2)


def unit(r, least=0.):
    while True:
        v = r.standard_normal(3)
        v /= np.linalg.norm(v)
        if abs(v).min() >= least:
            return v


def nest(r, rig, o, m, k, near, apart=None):
    """k regions: the first of m unit cells a side from lattice index o, each next one of 4 parent cells a side, strictly inside, as near to the point as it can be"""
    o = np.array(o, int)
    rig.L = k
    rig.o.append(2 * o), rig.n.append(2 * m)
    for j in range(2, k + 1):
        a, n = rig.o[-1], rig.n[-1]
        i = np.round((near + 8) * 2**(j - 1) - 2 + r.uniform(-.7, .7, 3)).astype(int)
        q = np.clip(i, a + 1, a + n - 5)
        if apart is not None:                                        # so many parent cells from the outer region's low face, in the first directions
            q[:apart[0]] = a[:apart[0]] + apart[1]
        rig.o.append(2 * q), rig.n.append(8)
    return rig


def about(r, near, m):
    return np.clip(np.round(near + 8 - m / 2 + r.uniform(-.8, .8, 3)).astype(int), 2, 14 - m)


def body(r, i, c):
    """a capsule or a box, and a point on it"""
    u = r.uniform
    if i % 2:
        a = u(.3, 1.8, 3)
        return BoxRig([(c - a, c + a)], 0, None, 1., LO, HI), c + a * r.choice((-1, 1), 3), 'box half %.2f %.2f %.2f' % tuple(a)
    R, L, d = u(.5, 1.6), u(0, 3), unit(r)
    return CapRig([(c - d * L / 2, c + d * L / 2, R)], (), LO, HI), c + d * L / 2 * r.choice((-1, 1)) + unit(r) * R, 'capsule radius %.2f length %.2f' % (R, L)


def wall(a, b, ch, lo=(-F, -F), hi=(F, F)):
    """boxes of a slab a < x < b with square channels (y, z, l)"""
    B, y0 = [], lo[0]
    for y, z, l in sorted(ch):
        B += [((a, y0, lo[1]), (b, y, hi[1])), ((a, y, lo[1]), (b, y + l, z)), ((a, y, z + l), (b, y + l, hi[1]))]
        y0 = y + l
    return B + [((a, y0, lo[1]), (b, hi[0], hi[1]))]


def scene(name):
    fam, i = name.split(':')[:2]
    i = int(i)
    r = np.random.default_rng([SEED, sum(map(ord, fam)), i])
    u = r.uniform
    k = 1 + i % 3
    m = int(r.integers(3, 6))
    if fam == 'ball':                                                # ball 3 in a ball 7
        g = 10**u(-1.3, .4)
        return Rig(u(-.5, .5, 3), unit(r), 4 - g, h=1., L=k), TP, 'ball gap %.2e, %d finer' % (g, k), True
    if fam in ('cap', 'box'):
        g, near, w = body(r, fam == 'box', u(-1.4, 1.4, 3))
        return nest(r, g, about(r, near, m), m, k, near), TP, w + ', %d finer, %d wide' % (k, m), True
    if fam == 'pair':                                                # film between two bodies, finer cells round it
        thin = i < 4 and i % 4 > 1
        g = 10**(u(-3, -1.5) if thin else u(-1.3, -.5))
        c = u(-1.3, 1.3, 3)
        if i % 2:                                                    # two capsules or balls
            d, e = unit(r), unit(r)
            e = np.cross(d, e) / np.linalg.norm(np.cross(d, e))
            R, S, L = u(.6, 1.4), u(.6, 1.4), u(0, 2.5)
            p, q = c - d * (g / 2 + R), c + d * (g / 2 + S)
            rig, w = CapRig([(p, p, R), (q - e * L / 2, q + e * L / 2, S)], (), LO, HI), 'ball and capsule'
        else:
            a, b, p = u(.5, 1.5, 3), u(.5, 1.5, 3), r.permutation(3)
            x, y = c - (a[0] + g / 2) * np.eye(3)[0], c + (b[0] + g / 2) * np.eye(3)[0]
            y = y + np.r_[0, u(-.4, .4, 2)]
            rig, w = BoxRig([((x - a)[p], (x + a)[p]), ((y - b)[p], (y + b)[p])], 0, None, 1., LO, HI), 'two boxes'
            c = c[p]
        return nest(r, rig, about(r, c, m), m, k, c), TP, w + ' gap %.1e, %d finer' % (g, k), not thin
    if fam == 'tface':                                               # region faces on tile planes in 1, 2, 3, 1 directions
        n = (1, 2, 3, 1)[i % 4]
        g, near, w = body(r, i, u(-1.4, 1.4, 3))
        o = about(r, near, m)
        for d in r.permutation(3)[:n]:
            p = int(r.choice(TP)) + 8
            o[d] = p if r.integers(2) else p - m
        return nest(r, g, o, m, 1 + i % 2, near), TP, w + ', region %s + %d, on a tile face in %d directions, %d finer' % (o - 8, m, n, 1 + i % 2), False
    if fam == 'wall':                                                # region across the outer wall in 1, 2, 1 directions
        n = (1, 2, 1)[i % 3]
        g, near, w = body(r, i, u(-1.4, 1.4, 3))
        o = about(r, near, m)
        for d in r.permutation(3)[:n]:
            o[d] = 2 if r.integers(2) else 14 - m
            near[d] = -5.4 if o[d] == 2 else 5.4
        return nest(r, g, o, m, 1 + i % 2, near), TP, w + ', region %s + %d, across the outer wall in %d directions, %d finer' % (o - 8, m, n, 1 + i % 2), False
    if fam == 'meet':                                                # nested regions whose faces coincide (0, 1), or lie one parent cell apart (2, 3)
        g, near, w = body(r, i, u(-1.4, 1.4, 3))
        n = (1, 3, 1, 3)[i % 4]
        return nest(r, g, about(r, near, 4), 4, 2 + (i % 4 > 1), near, (n, int(i % 4 > 1))), TP, w + ', regions %s in %d directions, %d finer' % ('one cell apart' if i % 4 > 1 else 'with a common face', n, 2 + (i % 4 > 1)), False
    if fam == 'room':
        k, p = 1 + i % 2, r.permutation(3)
        x, y, z, t = u(-1.6, 1.6), u(-2, 2), u(-2, 2), u(.25, .7)
        l = 10**(-2 - 5 * (i + u()) / 5) if i < 5 else 0.
        near = np.array([x, y, z])
        if i < 5:
            t = 1.1 if i == 4 else t
            B, w = wall(x - t, x + t, [(y, z, l)]), 'channel %.1e' % l
        elif i == 5:
            B, w = [((x - t, -F, -F), (x + t, F, F))], 'closed slab, two rooms'
        else:                                                        # a hollow box, closed (6) or with one channel (7)
            c, a, t = u(-1, 1, 3), u(.7, 1.3, 3), .4
            lo, hi = c - a - t, c + a + t
            B = []
            for d in range(3):
                for s in (0, 1):
                    q0, q1 = lo.copy(), hi.copy()
                    if s:
                        q0[d] = hi[d] - t
                    else:
                        q1[d] = lo[d] + t
                    B.append((q0, q1))
            w, near = 'closed room in a hollow box', c + a * r.choice((-1, 1), 3)
            if i == 7:
                l = 10**u(-5, -3)
                y, z = c[1:] + u(-.5, .5, 2)
                B[1:2] = wall(hi[0] - t, hi[0], [(y, z, l)], lo[1:], hi[1:])
                w, near = 'hollow box, channel %.1e' % l, np.array([hi[0], y, z])
        o = about(r, near, m)
        if i == 4:                                                   # the region's face cuts the channel across
            o[0] = int(np.floor(x)) + 8
        o, near = o[p], near[p]
        B = [(np.array(a, float)[p], np.array(b, float)[p]) for a, b in B]
        return nest(r, BoxRig(B, 0, None, 1., LO, HI), o, m, k, near), TP, w + ', region %s + %d, %d finer' % (o - 8, m, k), False
    if fam == 'sliv':                                                # slivers at the face, edge or corner of a finer region
        j, k = i % 4, 1 + i // 2 % 2
        v = 10**(-3 - 9 * (j + u()) / 4)
        X, s = r.integers(-1, 2, 3).astype(float), r.choice((-1, 1), 3)
        o = np.where(s > 0, X, X - m).astype(int) + 8                # region: the cube from its corner X in the directions s
        if i < 4:                                                    # a box; the fluid left beside the region's face has thickness e, inside it (odd) or outside
            n = 1 + j // 2
            e = v**(1 / n)
            a, c = u(.5, 1.5, 3), X + s * u(.8, 1.4, 3)
            for d in range(n):
                q = s[d] if j % 2 else -s[d]
                c[d] = X[d] + q * (e + a[d])
            rig, w = BoxRig([(c - a, c + a)], 0, None, 1., LO, HI), 'box %.1e from %d face(s), %s' % (e, n, 'fine side' if j % 2 else 'coarse side')
        else:                                                        # a ball just short of the region's corner; the cell on its side keeps a corner of volume v
            q = s if j % 2 else -s
            n = abs(unit(r, .4)) * q
            e = (6 * v * abs(n).prod())**(1 / 3)
            R = u(1.2, 1.9)
            c = X + n * (R + e)
            rig, w = CapRig([(c, c, R)], (), LO, HI), 'ball short of the corner, volume %.1e, %s' % (v, 'fine side' if j % 2 else 'coarse side')
        return nest(r, rig, o, m, k, X + .3 * s), TP, w + ', region %s + %d, %d finer' % (o - 8, m, k), False
    raise KeyError(fam)
