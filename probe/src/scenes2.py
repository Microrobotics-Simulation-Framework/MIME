"""More scenes: a ball at a wall, two bodies, a finned screw in a round-ended tube. Same units and equation as scenes.py (viscosity 1, whole cell 1).
scene2(name) -> dict: room, bodies [dict(kind='ball', rad) | dict(kind='box', half)], paths [dict(c0, d, tilt)] one a body, rho, dt, steps, start='slow'
poses(s, t) -> [(centre, rotation body to room)] ; rates(s, t) -> [(V, w)] ; probes2(s) -> fixed points in the room
name = base-density-step as in scenes.py: density thin .1, mid 10, dense 1000; step a .1 (16 steps), b .05 (32 steps), c .025 (32 steps: the last half of the path only).
Every path ENDS at the same place whatever the step: position = end - d (T - t), T = steps dt (1.6, 1.6, .8).
Screw (at rest, no density): see screw(), level(), screw_room()."""
import numpy as np
from scenes import rot, RHO, DT
BALL = dict(kind='ball', rad=1.); W = (6., 6., 5.); P = (7., 6., 6.); Q = (8., 6., 6.)
box = lambda hi: dict(kind='box', lo=(0., 0., 0.), hi=hi)
_a, _b = dict(kind='box', half=(1., .8, .6)), dict(kind='box', half=(.8, .6, .7))
# base: room, bodies, places at the END of the path, speeds, common turn about z (degrees)
BASE2 = dict(
    fall=(W, [BALL], [(3.13, 2.91, 1.1)], [(0, 0, -1.)]),                                            # straight at the wall z = 0: gap 1.7 (step c: .9) to .1
    graze=(W, [BALL], [(3.73, 2.91, 1.1)], [(.8, 0, -.5)]),                                         # along and towards the wall: gap .9 (.5) to .1
    slide=(W, [BALL], [(3.83, 2.91, 1.1)], [(1., 0, 0)]),                                            # along the wall at gap .1
    close=(P, [BALL, BALL], [(2.475, 3.07, 2.9), (4.525, 3.07, 2.9)], [(.5, 0, 0), (-.5, 0, 0)]),      # two balls head on: gap 1.65 (.85) to .05. Mirror plane x = 3.5
    drift=(P, [BALL, BALL], [(2.475, 3.57, 3.1), (4.525, 3.57, 3.1)], [(.3, .8, .2), (-.3, .8, .2)]),   # side by side and closing: gap 1.01 (.53) to .05
    passw=(Q, [_a, _b], [(4., 1.93, 2.9), (4., 3.63, 3.2)], [(1., 0, 0), (-1., 0, 0)]),                # two boxes passing, gap between their sides .3
    passn=(Q, [_a, _b], [(4., 1.93, 2.9), (4., 3.43, 3.2)], [(1., 0, 0), (-1., 0, 0)]),                # the same, gap .1
    facem=(P, [_a, _a], [(2.45, 3.07, 2.9), (4.55, 3.07, 2.9)], [(.5, 0, 0), (-.5, 0, 0)]),           # equal boxes, mirrored: only to compare the two reference programs
    face=(Q, [_a, _b], [(2.97, 2.93, 2.9), (4.97, 3.13, 3.2)], [(.5, 0, 0), (-.5, 0, 0)]))             # two boxes face to face: gap 1.8 (1.0) to .2


def scene2(name):
    b, r, d = name.split('-'); d, last = d[0], d[1:]; room, bod, end, V = BASE2[b][:4]; n = int(last) if last else 16 if d == 'a' else 32; T = n * DT[d]              # 'b3': only the last 3 steps of b (to check a reference)
    return dict(name=name, room=box(room), bodies=[dict(x) for x in bod], paths=[dict(c0=tuple(np.array(e, float) - np.array(v, float) * T), d=tuple(map(float, v)), tilt=((0, 0, 1), 0.)) for e, v in zip(end, V)], rho=RHO[r], dt=DT[d], steps=n, start='slow')


def drop(name):
    """free ball (radius 1, twice as heavy as its fluid by volume, turns freely) in the room of 'fall', let go from rest in fluid at rest at gap .9 and pulled along and towards the wall z = 0 by a constant force W (weight less buoyancy, so no hydrostatic pressure anywhere). name = drop-<thin|mid|dense>-<b|c>
    step: place c_n = c_(n-1) + dt V_(n-1); then the speeds U_n = (V, w) at that place from mass (U_n - U_(n-1)) / dt = (W, 0) - (F_n, T_n), with F_n, T_n the force and torque ON THE FLUID as in all scenes"""
    _, r, d = name.split('-'); rho = RHO[r]; m = 2 * rho * 4 / 3 * np.pi
    return dict(name=name, room=box(W), bodies=[BALL], c0=np.array([2.6, 2.91, 1.9]), W=np.array(dict(thin=(24., 0, -60.), mid=(40., 0, -90.), dense=(4000., 0, -6000.))[r]), mass=np.r_[m, m, m, np.full(3, .4 * m)], rho=rho, dt=DT[d], steps=32, start='still', paths=[dict(c0=(2.6, 2.91, 1.9), d=(0, 0, 0), tilt=((0, 0, 1), 0.))])


def poses(s, t): return [(np.array(p['c0'], float) + np.array(p['d'], float) * t, rot(p['tilt'][0], np.radians(p['tilt'][1]))) for p in s['paths']]


def rates(s, t): return [(np.array(p['d'], float), np.zeros(3)) for p in s['paths']]


def reach2(s): return [b['rad'] if b['kind'] == 'ball' else float(np.linalg.norm(b['half'])) for b in s['bodies']]


def probes2(s):
    h = np.array(s['room']['hi']); g = [h[0] * np.array((.141, .526, .859)), h[1] * np.array((.155, .452, .845)), h[2] * np.array((.067, .335, .855))]; return np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)


# ---- finned screw ----
def screw(p=4):
    """rod of radius r0 round the segment |z| < l (round ends), one fin: r0 + a T(z) ((1 + cos(th - 2 pi z / pitch)) / 2)^p, T = (1 - (z/l)^4)^2; the fin's top is .3 from the tube of radius R. p = 4: fin .78 thick at half height; p = 16: .4"""
    return dict(r0=.6, a=1.1, p=p, pitch=3., l=3., R=2.)


def level(s, X):
    """body frame (axis z, centre 0): negative inside, zero on the surface, smooth outside the axis; about the distance times a factor of 1 to 2 near the surface"""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]; f = np.clip(z, -s['l'], s['l']); T = (1 - (f / s['l']) ** 4) ** 2
    return np.sqrt(x * x + y * y + (z - f) ** 2) - s['r0'] - s['a'] * T * ((1 + np.cos(np.arctan2(y, x) - 2 * np.pi * f / s['pitch'])) / 2) ** s['p']


def screw_room(s, X):
    """distance to the vessel's wall (positive in the vessel): the tube has the same segment and radius R, so round ends too"""
    f = np.clip(X[..., 2], -s['l'], s['l']); return s['R'] - np.sqrt(X[..., 0] ** 2 + X[..., 1] ** 2 + (X[..., 2] - f) ** 2)


SCREW_CEN = np.array([2.5, 2.5, 5.5]); PLACES = np.radians([0., 13., 29., 41., 58., 77.])                  # vessel centre from the lattice's origin (axis along z); turning places
