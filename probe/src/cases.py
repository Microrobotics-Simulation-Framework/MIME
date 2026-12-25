"""cases.py: drawn scenes with one, two or no finer regions. scene(name) -> rig, tile planes, words. Names 'old/..' are the scenes of cases0.py with their seed."""
import numpy as np
from geom import Rig
from boxrig import BoxRig
from rigs import CapRig
import cases0
SEED = 940251
OLD = 835207
LO, HI = np.array([-5.45, -5.6, -5.3]), np.array([5.35, 5.7, 5.55])
TP = (-2, 2)


def unit(r):
    v = r.standard_normal(3)
    return v / np.linalg.norm(v)


def boxes(r, k, near):
    """k nested regions of 4 parent cells a side, the first round or beside the point near, the second strictly inside the first"""
    R = []
    if k > 0:
        o = np.clip(np.round(near + r.uniform(-1.5, 1.5, 3)).astype(int) + 6, 3, 9)
        R.append((tuple(int(x) for x in o), 4))
    if k > 1:
        R.append((tuple(int(x) for x in 2 * o + r.integers(1, 4, 3)), 4))
    return R


def scene(name):
    if name.startswith('old/'):
        cases0.SEED = OLD
        return cases0.scene(name[4:])
    fam, k, i = name.split(':')
    k, i = int(k), int(i)
    r = np.random.default_rng([SEED, sum(map(ord, fam)), k, i])
    u = r.uniform
    if fam == 'ball':                                                # ball 3 in a ball 7, finer cells round the gap
        g = 10**u(-1.3, .4)
        return Rig(u(-.5, .5, 3), unit(r), 4 - g, h=1., L=k), TP, 'ball gap %.2e, finer regions %d' % (g, k)
    c = u(-1.3, 1.3, 3)
    if fam == 'cap':
        R, L, d = u(.5, 1.7), u(0, 3.5), unit(r)
        rig, w = CapRig([(c - d * L / 2, c + d * L / 2, R)], (), LO, HI), 'capsule radius %.2f length %.2f' % (R, L)
        near = c + d * L / 2 * r.choice((-1, 1)) + unit(r) * R
    else:
        a = u(.3, 2., 3)
        rig, w = BoxRig([(c - a, c + a)], 0, None, 1., LO, HI), 'box half %.2f %.2f %.2f' % tuple(a)
        near = c + a * r.choice((-1, 1), 3)
    B = boxes(r, k, near)
    rig.L = k
    for o, m in B:
        rig.o.append(2 * np.array(o, int)), rig.n.append(2 * m)
    return rig, TP, w + ', finer regions %d %s' % (k, [(o, m) for o, m in B] if k else '')
