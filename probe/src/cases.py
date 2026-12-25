"""the solved scenes: ball radius 1.6 in a ball cavity of radius 6 with rods, or with one thin plate"""
import json
import numpy as np
from parts import Ellipsoid, Capsule, Box, Body, rotation
from scenes import scene, A, RC

HALF = (1.7, 1.1, .08)


def plate(seed, hs=HALF, gap=.16):
    """a thin plate, its flat face at `gap` from the ball, off its middle"""
    g = np.random.default_rng([2513, seed])
    off = g.random(3)
    cav = Ellipsoid(off, RC)
    c = off + .6 * (g.random(3) - .5)
    m, t = g.standard_normal(3), g.standard_normal(3)
    m /= np.linalg.norm(m)
    t -= (t @ m) * m
    t /= np.linalg.norm(t)
    q = np.column_stack([t, np.cross(m, t), m])
    x = c + (A + gap + hs[2]) * m + q[:, :2] @ (.5 * (g.random(2) - .5) * np.array(hs[:2]))
    p = Box(x, hs, q)
    assert p.farthest(off)[0] < RC - .1
    return [Body([Ellipsoid(c, A)], length=A), Body([p], length=1.6)], cav


TURN = rotation(np.random.default_rng(8))
MOVE = np.array([.37, .21, .13])


def hard(name):
    """a scene of hard.json (narrow gaps, plates, boxes); the plain ones, which sit along the lattice about the origin, are turned and moved"""
    g = json.load(open('hard.json'))[name]
    Q, d = (TURN, MOVE) if name.startswith('c_') else (np.eye(3), np.zeros(3))
    X = lambda p: Q @ np.array(p) + d
    o = []
    for b in g['bodies']:
        if b['kind'] == 'capsule':
            p = Capsule(X(b['p']), X(b['q']), b['r'])
        elif b['kind'] == 'box':
            p = Box(X(b['c']), b['half'], Q @ np.array(b['R']))
        else:
            assert max(b['axes']) == min(b['axes'])
            p = Ellipsoid(X(b['c']), b['axes'][0])
        o.append(Body([p], X(b['centre']), b['length']))
    return o, Ellipsoid(X(g['cavity']['c']), g['cavity']['r'])


def get(name):
    """rSN: scene S with N rods of radius .16; fSN: fresh rods (radius .1, other gaps); pS: plate scene S"""
    if '_' in name:
        return hard(name)
    if name[0] == 'r':
        return scene(int(name[1]), int(name[2]))
    if name[0] == 'f':
        return scene(int(name[1]), int(name[2]), r=.1, gaps=(.05, .3, .01, .1, .2, .4))
    return plate(int(name[1]))


REF = dict(r11='rods_1_1_r016', r13='rods_1_3_r016', r16='rods_1_6_r016', r21='rods_2_1_r016', r23='rods_2_3_r016')


def record(bodies, cav):
    o = []
    for b in bodies:
        p = b.parts[0]
        if isinstance(p, Capsule):
            q = dict(kind='capsule', p=p.p0.tolist(), q=p.p1.tolist(), r=p.rad)
        elif isinstance(p, Box):
            q = dict(kind='box', c=p.c.tolist(), half=p.hs.tolist(), R=p.R.tolist())
        else:
            q = dict(kind='ellipsoid', c=p.c.tolist(), axes=p.r.tolist(), R=p.R.tolist())
        q.update(centre=b.centre.tolist(), length=b.length)
        o.append(q)
    return dict(cavity=dict(c=cav.c.tolist(), r=float(cav.r[0])), bodies=o)


if __name__ == '__main__':
    json.dump({n: record(*get(n)) for n in ('p1', 'p2', 'f31', 'f42')}, open('scenes.json', 'w'), indent=0)
