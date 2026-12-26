import numpy as np
import scene


def make(q, h, L):
    c = np.array([0.031, -0.047, 0.023])
    ang = 0.3
    R = scene.rot(np.random.default_rng(5), ang)
    slab = lambda d, y, t=0.35: scene.box(c + R @ (y * np.eye(3)[d]), np.where(np.arange(3) == d, t, 9.0), R)
    T1 = 0.9                                                         # thicker than a cell's diagonal: no cell holds fluid on both sides
    b = c + R @ np.array([1.25, 1.1, 0.2])
    if q == 'S0':
        W = [scene.box(c + R @ np.array([-0.6, 0, 0]), [0.35, 0.9, 1.1], R)]
    elif q == 'S1':
        W = [slab(0, -0.2)]
    elif q == 'S2':
        W = [slab(0, -0.2), slab(1, -0.3)]
    elif q == 'T1':
        W = [slab(0, -0.7, T1)]
    elif q == 'T2':
        W = [slab(0, -0.7, T1), slab(1, -0.7, T1)]
    elif q == 'S3':
        W = []
        for d in (1, 2):
            for s in (-1, 1):
                p, f = np.array([-0.2, 0, 0]), np.array([0.35, 9.0, 9.0])
                p[d], f[d] = s * (0.8 + 4.5), 4.5
                W.append(scene.box(c + R @ p, f, R))
    else:
        W = []
        for d in range(3):
            for s in (-1, 1):
                f = np.full(3, 1.65)
                f[d] = 0.4
                W.append(scene.box(c + R @ (s * 1.25 * np.eye(3)[d]), f, R))
        b = c + R @ np.array([0.1, 0.05, 0.02])
    B = [[scene.ball(b, 0.5)], W]
    return dict(name=q, kind=q, seed=0, i=0, cavity=dict(c=c.tolist(), r=3.0), mid=(b - 0.3).tolist(), h=h, L=L, m=2.0, alpha=0.0, mu=None,
                bodies=[dict(centre=(b if j == 0 else c).tolist(), length=2.0, parts=p) for j, p in enumerate(B)], note={})


