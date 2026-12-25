"""Named scenes: body shapes at a random turn, pushed to a given least gap. scene(kind, gap, seed) -> Rig, info."""
import numpy as np
from geom import Rig, Body, Ellipsoid, Capsule, Box, rotation, push_to_gap, math

KINDS = ('sphere', 'ellipsoid', 'capsule', 'box', 'plate', 'two', 'finned', 'mixed')


def shape(kind, rng):
    R = rotation(rng)
    o = np.zeros(3)
    if kind == 'sphere':
        b = Body([Ellipsoid(o, 3.0)], length=3.0)
    elif kind == 'ellipsoid':
        b = Body([Ellipsoid(o, [3.0, 2.0, 1.4], R)], length=3.0)
    elif kind == 'capsule':
        b = Body([Capsule(-1.8 * R[0], 1.8 * R[0], 1.2)], length=3.0)
    elif kind == 'box':
        b = Body([Box(o, [2.2, 1.6, 1.1], R)], length=3.0)
    elif kind == 'plate':
        b = Body([Box(o, [2.4, 1.9, 0.15], R)], length=3.0)
    elif kind == 'finned':
        b = Body([Capsule(-1.8 * R[:, 0], 1.8 * R[:, 0], 0.9), Box(o, [1.5, 2.1, 0.2], R)], length=3.0)
    if len(b.parts) == 1:
        b.volume = b.parts[0].volume
    return b


def scene(kind, gap, seed, h=1.0, L=3, m=3.0, order=None, **kw):
    rng = np.random.default_rng([1224, KINDS.index(kind), seed])
    off, d = rng.random(3), rng.standard_normal(3)
    d /= np.linalg.norm(d)
    cav = Ellipsoid(off, 7.0)
    if kind in ('two', 'mixed'):
        if kind == 'two':
            a = kw.get('a', 1.6)
            mid = off + 0.5 * (rng.random(3) - 0.5)
            bs = [Body([Ellipsoid(mid + s * (a + gap / 2) * d, a)], length=a) for s in (-1, 1)]
        else:                                                     # a box corner or edge above a ball
            mid = off + 0.5 * (rng.random(3) - 0.5)
            q = shape('box', rng)
            f = Box(np.zeros(3), 0.6 * q.parts[0].hs, q.parts[0].R)
            v = f.vert[int(np.argmin(f.vert @ d))]
            f = Body([f.moved(mid + 0.5 * gap * d - v)], length=1.6)
            bs = [Body([Ellipsoid(mid - (1.6 + gap / 2) * d, 1.6)], length=1.6), f]
        for b in bs:
            b.volume = b.parts[0].volume
    else:
        b, mid = push_to_gap(shape(kind, rng).moved(off), cav, d, gap)
        if kind != 'finned':
            b.volume = b.parts[0].volume
        bs = [b]
    r = Rig(bs, cav, mid, h, L, m, order=order)
    return r, dict(kind=kind, gap=gap, seed=seed, off=off.tolist(), d=d.tolist(), bodies=[[p.record() for p in b.parts] for b in bs], spin_centres=[b.centre.tolist() for b in bs],
                   spin_lengths=[b.length for b in bs])
