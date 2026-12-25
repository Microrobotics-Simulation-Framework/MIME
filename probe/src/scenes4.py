"""scenes by name. y:GAP:H:L ball in a ball, film of GAP cells (off centre by 0.3 of it), cells of size H, L finer levels; r:SEED:GAP:L random ball radius and pose, film GAP everywhere on average;
th:fl:GAP:H:S one straight film in a row of cells; th:cap:... a capsule in a capsule vessel (capsule.py); others: mine.py"""
import os
import numpy as np


def mix(name):
    """N:SEED:I = mine.py's B:I (ball in a shell, 3 to 7 levels) from another seed"""
    import mine
    q = name.split(':'); mine.SEED = int(q[1])
    return 'B:' + q[2]


def rnd(name):
    q = name.split(':'); g = np.random.default_rng((40426, int(q[1])))
    d = g.standard_normal(3)
    return .98 * (g.random(3) - .5), d / np.linalg.norm(d), float(q[2]), .9 * g.random() * float(q[2]), int(q[3])


def setup(name):
    import cases, mine
    q = name.split(':')
    old = name
    if q[0] == 'N':
        old = mix(name)
    os.environ['CUT'] = '1e-12'
    os.environ['BODY_R'] = str(7 - float(q[1]) * float(q[2]) if q[0] == 'y' else 7 - float(q[2]) if q[0] == 'r' else 3.0 if q[0] == 'th' else mine.radius(old))
    cases.radius, cases.make = (lambda n: float(os.environ['BODY_R'])), make         # core.py sets the radius from this before geom is read


def make(name):
    q = name.split(':')
    if q[0] == 'y':
        from geom import Rig
        g, h = float(q[1]), float(q[2])
        return Rig([.13, -.21, .34], [.48, .6, .64], .3 * g * h, h, int(q[3]), 3.0)
    if q[0] == 'r':
        from geom import Rig
        o, d, g, e, L = rnd(name)
        return Rig(o, d, e, 1.0, L, 3.0)
    if q[:2] == ['th', 'fl']:
        import boxrig
        g, h, S = float(q[2]), float(q[3]), float(q[4])
        return boxrig.BoxRig([], 0, None, h, np.array([-S - .4 * h, -S - .3 * h, .21 * h]), np.array([S + .3 * h, S + .4 * h, (.21 + g) * h]))
    if q[:2] in (['th', 'cap'], ['th', 'rod']):
        import capsule
        return capsule.make(name)
    import mine
    return mine.make(mix(name) if q[0] == 'N' else name)
