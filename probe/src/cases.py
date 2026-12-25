"""cases.py: drawn scenes of a second seat. scene(name) -> rig, tile planes, words"""
import numpy as np
from geom import Rig
from boxrig import BoxRig
from rigs import CapRig
SEED = 610427
LO, HI, F = np.array([-5.55, -5.35, -5.65]), np.array([5.65, 5.45, 5.35]), 99.
TP = (-2, 2)


def unit(r, least=0.):
    while True:
        v = r.standard_normal(3)
        v /= np.linalg.norm(v)
        if abs(v).min() >= least:
            return v


def wall(a, b, ch):
    """boxes of a slab a < x < b with square channels (y, z, l), their y ranges apart"""
    B, y0 = [], -F
    for y, z, l in sorted(ch):
        B += [((a, y0, -F), (b, y, F)), ((a, y, -F), (b, y + l, z)), ((a, y, z + l), (b, y + l, F))]
        y0 = y + l
    return B + [((a, y0, -F), (b, F, F))]


def turn(r, B):
    p = r.permutation(3)
    return [(np.array(a, float)[p], np.array(b, float)[p]) for a, b in B]


def cap(r, R, L, c=None):
    d = unit(r)
    c = r.uniform(-1.2, 1.2, 3) if c is None else c
    return c - d * L / 2, c + d * L / 2, R


def scene(name):
    q = name.split(':')
    fam, i = q[0], int(q[1])
    t = float(q[2]) if len(q) > 2 else None                          # another size at the same draw, for paths
    r = np.random.default_rng([SEED, sum(map(ord, fam)), i])
    u = r.uniform
    if fam == 'ball':                                                # ball 3 in a ball 7
        g = 10**u(-1, .4)
        R = Rig(u(-.5, .5, 3), unit(r), 4 - g, h=1., L=0)
        if t is not None:                                            # the inner ball moved by t in one fixed direction
            R.C0 = R.C0 + t * unit(np.random.default_rng([SEED, 3, i]))
        return R, TP, 'gap %.2e%s' % (g, '' if t is None else ' moved %.0e' % t)
    if fam == 'cap':
        R, L = u(.5, 1.7), u(0, 4)
        return CapRig([cap(r, R, L)], (), LO, HI), TP, 'radius %.2f length %.2f' % (R, L)
    if fam == 'box':
        c, a = u(-1.5, 1.5, 3), u(.3, 2.2, 3)
        return BoxRig([(c - a, c + a)], 0, None, 1., LO, HI), TP, 'half %.2f %.2f %.2f' % tuple(a)
    if fam == 'plate':
        h = u(.05, .5)
        c, a = u(-2, 2, 3), np.array([h / 2, u(1, 3), u(1, 3)])
        return BoxRig(turn(r, [(c - a, c + a)]), 0, None, 1., LO, HI), TP, 'thickness %.2f' % h
    if fam == 'pair':
        g = u(.05, .5)
        a, b, c = u(.5, 1.6, 3), u(.5, 1.6, 3), u(-1, 1, 3)
        e = c + u(-1, 1, 3)
        e[0] = c[0] + a[0] + b[0] + g
        s = np.array([(c[0] + e[0]) / 2 - u(-.5, .5), 0, 0])
        return BoxRig(turn(r, [(c - s - a, c - s + a), (e - s - b, e - s + b)]), 0, None, 1., LO, HI), TP, 'gap %.2f' % g
    if fam in ('vert', 'edge'):                                      # a round body just short of a lattice vertex (edge): the cell behind it keeps a corner (an edge) of the wanted volume
        k = 3 if fam == 'vert' else 2
        v = t or 10**(-3 - 11 * (i + u()) / (10 if k == 3 else 5))
        X = np.array(r.choice((-2, 2), 3) if i % 2 else r.integers(-1, 2, 3), float)
        n = unit(r, .4)
        n = abs(n) * np.where(X != 0, np.sign(X), np.sign(n))
        if k == 2:
            d = int(r.integers(3))
            n[d] = 0
            n /= np.linalg.norm(n)
        m = np.abs(n[n != 0]).prod()
        e = (v * (6 if k == 3 else 2) * m)**(1 / k)
        R = u(1.5, 2.1)
        c = X - n * (R + e)
        w = np.eye(3)[d] * u(.6, 1.2) if k == 2 else 0 * n
        return CapRig([(c - w, c + w, R)], (), LO, HI), TP, 'wanted volume %.1e, off by %.1e, %s' % (v, e, 'at a tile corner' if i % 2 else 'inside a tile')
    if fam == 'nook':                                                # outer walls just past lattice planes: slivers of a face, an edge and a corner together
        v = t or 10**(-3 - 11 * (i + u()) / 10)
        s = r.dirichlet((4, 4, 4))
        e = np.clip(v**s, 1.0e-5, .5)
        lo, hi = LO.copy(), HI.copy()
        if i % 2:
            hi = np.array([2., 2., 2.]) + e                          # the last tiles hold nothing but slivers
            B = [cap(r, u(.6, 1.2), u(0, 1.5), u(-2.2, -.8, 3))]
        else:
            lo = np.array([-5., -5., -5.]) - e
            B = [cap(r, u(.6, 1.5), u(0, 3))]
        return CapRig(B, (), lo, hi), TP, 'corner volume %.1e, walls past by %.1e %.1e %.1e, %s' % (e.prod(), *e, 'tile planes' if i % 2 else 'lattice planes')
    if fam == 'room':
        z, th = u(-3, 3, 4), u(.25, .8, 4)
        lg = lambda j, m, a=-2., b=-7.: 10**(a + (b - a) * (j + u()) / m)
        x = float(r.choice(TP)) + u(-.2, .2)
        if i < 9:                                                    # one channel, wall across a tile plane
            l = t or lg(i, 9)
            B, w = wall(x - th[0], x + th[1], [(z[0], z[1], l)]), 'one channel %.1e' % l
        elif i < 12:                                                 # the channel itself split by tile planes
            l = t or lg(i - 9, 3)
            y0 = float(r.choice(TP)) - l * u(.3, .7)
            z0 = z[1] if i < 11 else float(r.choice(TP)) - l * u(.3, .7)
            B, w = wall(x - th[0], x + th[1], [(y0, z0, l)]), 'channel split by a tile %s %.1e' % ('face' if i < 11 else 'edge', l)
        elif i < 16:                                                 # three rooms in a row
            l, m = t or lg(i - 12, 4), 10**u(-6, -2)
            B = wall(-2 - th[0], -2 + th[1], [(z[0], z[1], l)]) + wall(2 - th[2], 2 + th[3], [(z[2], z[3], m)])
            w = 'three rooms, channels %.1e and %.1e' % (l, m)
        else:                                                        # two channels of unlike width: a flow may go round
            l, m = 10**u(-2.5, -1), t or lg(i - 16, 4, -3.)
            B, w = wall(x - th[0], x + th[1], [(-3 + u(-.5, .5), z[1], l), (1 + u(-.5, .5), z[2], m)]), 'two channels %.1e and %.1e' % (l, m)
        return BoxRig(turn(r, B), 0, None, 1., LO, HI), TP, w
    if fam == 'film':
        g = t or 10**(-1 - 5 * (i % 5 + u()) / 5)
        x = float(r.choice(TP)) if i < 5 else float(r.integers(-1, 2)) + u(-.45, .45)
        f = u(.2, .8)
        a, b = np.array([x - f * g - u(1, 2), *u(-3.5, -2.3, 2)]), np.array([x - f * g, *u(2.3, 3.5, 2)])
        c, d = np.array([x + (1 - f) * g, *u(-3.5, -2.3, 2)]), np.array([x + (1 - f) * g + u(1, 2), *u(2.3, 3.5, 2)])
        return BoxRig(turn(r, [(a, b), (c, d)]), 0, None, 1., LO, HI), TP, 'film %.1e %s' % (g, 'on a tile face' if i < 5 else 'across tile faces')
    if fam == 'fine':                                                # finer regions: 0, 1, 2 levels
        k = i % 3
        if i < 3:
            return Rig(np.array([.2, -.1, .3]), np.array([1., 0, 0]), 3.6, h=1., L=k), TP, 'ball, finer levels %d' % k
        return BoxRig([((-1.3, -1.1, -.7), (.6, .9, 1.2))], k, [((6, 6, 6), 4), ((14, 14, 14), 4)][:k] or None, 1., LO, HI), TP, 'box, finer levels %d' % k
    if fam == 'cran':                                                # two outer walls just past tile planes: tiles that hold nothing but slivers, two cells or more each
        v = t or 10**(-3 - 9 * (i + u()) / 5)
        s = u(.3, .7)
        hi = HI.copy()
        hi[:2] = 2 + np.clip([v**s, v**(1 - s)], 1e-5, .5)
        return CapRig([cap(r, u(.6, 1.2), u(0, 1.5), u(-2.2, -.8, 3))], (), LO, hi), TP, 'edge area %.1e, walls past tile planes by %.1e %.1e' % (np.prod(hi[:2] - 2), *(hi[:2] - 2))
    if fam == 'levb':                                                # a finer region round a drawn ball in a ball, 1 or 2 levels
        g = 10**u(-1, .3)
        k = 1 + i % 2
        return Rig(u(-.5, .5, 3), unit(r), 4 - g, h=1., L=k), TP, 'ball gap %.2f, finer levels %d' % (g, k)
    if fam == 'levc':                                                # a finer region round a drawn box or capsule: region sides inside tiles
        k, o, m = 1, (7, 7, 7) if i % 2 else (5, 5, 5), 2 if i % 2 else 6
        c, a = u(-.3, .3, 3), u(.3, .6 if i % 2 else 1.8, 3)
        return BoxRig([(c - a, c + a)], k, [(o, m)], 1., LO, HI), TP, 'box, one finer level on %d..%d' % (o[0] - 8, o[0] - 8 + m)
    raise KeyError(fam)
