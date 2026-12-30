"""Scenes for one rigid body in a closed 3-D room. Units: viscosity 1, whole cell 1, body speed about 1.
scene(name) -> dict:
  room  : dict(kind='box', lo, hi) or dict(kind='ball', cen, rad)
  body  : dict(kind='box', half) or dict(kind='ball', rad)
  path  : dict(c0, d, tilt=(axis, degrees), spin=(wx, wy, wz)); centre c0 + d*s(t), s = t + wob*(1-cos(2 pi t/per))  (wob 0 unless given)
  rho, dt, steps, start ('slow': resting slow flow at t = 0 with the body's speed at t = 0; 'still': fluid at rest)
pose(scene, t) -> centre (3), rotation matrix (3, 3) body to room;  rate(scene, t) -> velocity (3), angular velocity (3)
probes(scene) -> fixed points in the room (some may be swept by the body)"""
import numpy as np
ROOM = dict(kind='box', lo=(0., 0., 0.), hi=(8., 6., 6.)); BOX = dict(kind='box', half=(1., .8, .6)); ROUND = dict(kind='ball', cen=(3., 3., 3.), rad=3.); BALL = dict(kind='ball', rad=1.)
RHO = dict(thin=.1, mid=10., dense=1000.); DT = dict(a=.1, b=.05, c=.025)


def rot(axis, ang):
    """rotation by ang (radians) about axis"""
    a = np.asarray(axis, float); n = np.sqrt(a @ a)
    if n == 0 or ang == 0: return np.eye(3)
    a = a / n; X = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(ang) * X + (1 - np.cos(ang)) * X @ X


BASE = dict(
    straight=dict(room=ROOM, body=BOX, path=dict(c0=(2.4, 3.07, 2.9), d=(1., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),
    middle=dict(room=ROOM, body=BOX, path=dict(c0=(2.4, 3., 3.), d=(1., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),        # side force and turn must be nought
    lattice=dict(room=ROOM, body=BOX, path=dict(c0=(2.4, 3., 2.9), d=(1., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),       # only to compare the references
    oblique=dict(room=ROOM, body=BOX, path=dict(c0=(2.6, 2.3, 2.45), d=(.8, .48, .36), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),
    turned=dict(room=ROOM, body=BOX, path=dict(c0=(2.4, 3.07, 2.9), d=(1., 0., 0.), tilt=((0, 0, 1), 30.), spin=(0, 0, 0))),
    tilted=dict(room=ROOM, body=BOX, path=dict(c0=(2.4, 3.07, 2.9), d=(1., 0., 0.), tilt=((1., 2., 3.), 35.), spin=(0, 0, 0))),
    slant=dict(room=ROOM, body=BOX, path=dict(c0=(2.55, 2.2, 2.9), d=(np.cos(np.pi / 6), .5, 0.), tilt=((0, 0, 1), 30.), spin=(0, 0, 0))),       # turned, along its own long axis
    turning=dict(room=ROOM, body=BOX, path=dict(c0=(4.03, 3.07, 2.9), d=(0., 0., 0.), tilt=((0, 0, 1), -35.), spin=(0, 0, 1.))),
    free=dict(room=ROOM, body=BOX, path=dict(c0=(2.7, 2.8, 2.9), d=(0., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),
    near=dict(room=ROOM, body=BOX, path=dict(c0=(1.1, 3.07, 2.9), d=(0., 1., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),          # gap .1, sliding along the wall
    corner=dict(room=ROOM, body=BOX, path=dict(c0=(1.1, .9, .7), d=(0., 1., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),          # .1 from three walls
    round=dict(room=ROUND, body=BALL, path=dict(c0=(3., 3., 2.2), d=(0., 0., 1.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),        # the reference seat's
    tank=dict(room=dict(kind='box', lo=(0., 0., 0.), hi=(40 / 3, 40 / 3, 64 / 3)), body=BALL, path=dict(c0=(20 / 3, 20 / 3, 17.), d=(0., 0., -1.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),
    ballcar=dict(room=ROUND, body=BALL, path=dict(c0=(2.2, 3.05, 2.9), d=(1., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),
    ballopen=dict(room=dict(kind='ball', cen=(6., 6., 6.), rad=6.), body=BALL, path=dict(c0=(5.2, 6.05, 5.9), d=(1., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0)), start='still'),      # nearly open: room six balls wide
    ballspin=dict(room=ROUND, body=BALL, path=dict(c0=(3., 3., 3.), d=(0., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 1.)), start='still'))


# added by R7SC3 after the freeze: the ball's path turned to the direction DRAWN (drawn numbers, made unit length), and two stops near a wall
DRAWN = np.array([-.577, .391, .453]) / np.linalg.norm([-.577, .391, .453])
BASE.update(
    skew=dict(room=ROUND, body=BALL, path=dict(c0=tuple(3 - .8 * DRAWN), d=tuple(DRAWN), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),
    ballstop=dict(room=ROUND, body=BALL, path=dict(c0=tuple(3 + 1.65 * DRAWN), d=tuple(DRAWN), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))),
    boxstop=dict(room=ROOM, body=BOX, path=dict(c0=(6.65, 3.07, 2.9), d=(1., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0))))


BASE['tiny'] = dict(room=dict(kind='box', lo=(0., 0., 0.), hi=(5., 4., 4.)), body=BOX, path=dict(c0=(1.9, 2.07, 1.9), d=(1., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0)))
BASE['tinyturn'] = dict(room=dict(kind='box', lo=(0., 0., 0.), hi=(5., 4., 4.)), body=BOX, path=dict(c0=(2.53, 2.07, 1.9), d=(0., 0., 0.), tilt=((0, 0, 1), -35.), spin=(0, 0, 1.)))
BASE['small'] = dict(room=dict(kind='box', lo=(0., 0., 0.), hi=(6., 5., 5.)), body=BOX, path=dict(c0=(2.1, 2.57, 2.4), d=(1., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0)))        # half cells fit a runner here
BASE['ballstopz'] = dict(room=ROUND, body=BALL, path=dict(c0=(3., 3., 4.65), d=(0., 0., 1.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0)))        # as ballstop, along the third axis
BASE['turnby'] = dict(room=ROOM, body=BOX, path=dict(c0=(4.03, 3.07, 2.9), d=(0., 0., 0.), tilt=((0, 0, 1), -float(np.degrees(.3))), spin=(0, 0, 1.)))        # soft start: level with the grid exactly at t = .5
for _k, _a in dict(rest0=0., rest1=-.25, rest2=-.6, rest3=-1.5, rest4=-3., rest5=.6).items():
    BASE[_k] = dict(room=ROOM, body=BOX, path=dict(c0=(4.03, 3.07, 2.9), d=(0., 0., 0.), tilt=((0, 0, 1), _a), spin=(0, 0, 1.)))


def scene(name):
    """'<base>-<thin|mid|dense>-<a|b|c>' (density .1, 10, 1000; step .1, .05, .025), 32 steps; or 'fresh<seed>-<..>-<..>'"""
    b, r, d = name.split('-'); s = fresh(int(b[5:])) if b.startswith('fresh') else {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE[b].items()}
    s.setdefault('start', 'slow'); s.update(name=name, rho=RHO[r], dt=DT[d], steps=32)
    if b == 'ballcar' and d == 'a': s['steps'] = 16
    return s


def fresh(seed):
    """a box picked by a seed, steps b and c only: sides 1.2 to 2.4 in tenths, any tilt of 10 to 40 degrees about any axis (every third seed: level), carried at speed 1 along one of its own axes; gap to the walls at least .6 on the whole path"""
    g = np.random.default_rng(seed)
    while True:
        half = g.integers(12, 25, 3) / 20; ax = g.normal(size=3); ang = 0. if seed % 3 == 0 else float(np.round(g.uniform(10, 40), 2)); R = rot(ax, np.radians(ang)); d = R[:, g.integers(3)] * (1 if g.random() < .5 else -1); e = np.abs(R) @ half + .6; L = 1.6
        lo = e + np.maximum(-d * L, 0); hi = np.array([8., 6., 6.]) - e - np.maximum(d * L, 0)
        if (hi > lo).all(): c0 = g.uniform(lo, hi); break
    return dict(room=ROOM, body=dict(kind='box', half=tuple(half.tolist())), path=dict(c0=tuple(c0.tolist()), d=tuple(d.tolist()), tilt=(tuple(ax.tolist()), ang), spin=(0, 0, 0)))


def pose(s, t):
    p = s['path']; w = p.get('wob', 0.); u = t + w * (1 - np.cos(2 * np.pi * t / p.get('per', 1.))); W = np.array(p['spin'], float)
    return np.array(p['c0'], float) + np.array(p['d'], float) * u, rot(W, np.sqrt(W @ W) * t) @ rot(p['tilt'][0], np.radians(p['tilt'][1]))


def rate(s, t):
    p = s['path']; w = p.get('wob', 0.); k = 2 * np.pi / p.get('per', 1.); return np.array(p['d'], float) * (1 + w * k * np.sin(k * t)), np.array(p['spin'], float)


def volume(s): b = s['body']; return 8 * np.prod(b['half']) if b['kind'] == 'box' else 4 / 3 * np.pi * b['rad'] ** 3


def reach(s): b = s['body']; return float(np.sqrt(np.sum(np.square(b['half'])))) if b['kind'] == 'box' else b['rad']


def probes(s):
    """27 points for a box room, 27 for a round one"""
    if s['room']['kind'] == 'box': g = [np.array(a) for a in ((1.13, 4.21, 6.87), (.93, 2.71, 5.07), (.87, 3.33, 5.13))]
    else: g = [3 + np.array(a) for a in ((-1.41, .23, 1.37), (-1.33, .17, 1.47), (-1.29, .31, 1.43))]
    return np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)


def planes(c, half, room, d=.05):
    """places to read a flow: the two middle planes of a box, outside it"""
    g = [np.arange(d / 2, w, d) for w in room]; o = []
    for ax in (2, 1):
        a, b = [i for i in range(3) if i != ax]; A, B = np.meshgrid(g[a], g[b], indexing='ij'); X = np.empty((A.size, 3)); X[:, a], X[:, b], X[:, ax] = A.ravel(), B.ravel(), c[ax]; o.append(X)
    X = np.concatenate(o); return X[~(np.abs(X - c) <= np.asarray(half) + 1e-9).all(1)]
BASE['tinyball'] = dict(room=dict(kind='box', lo=(0., 0., 0.), hi=(5., 4., 4.)), body=BALL, path=dict(c0=(1.9, 2.07, 1.9), d=(1., 0., 0.), tilt=((0, 0, 1), 0.), spin=(0, 0, 0)))
