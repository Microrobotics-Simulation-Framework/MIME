"""Scenes of tests 1 and 2: s -> (scene, poses, lattice corner)."""
import numpy as np
from iface import scene, wall, rect, box, disc
OFF = np.array([.37, .21]); C = np.array([4.3, 3.1]); ROOM = wall(rect(0, 0, 9, 6))


def one(s): return scene('t', 't', ROOM, [s])
def swirl(X):
    """a smooth old flow, no slip at the room's walls, largest speed 1"""
    x, y = X[:, 0], X[:, 1]; f, g = x*(9-x), y*(6-y); return np.stack([f**2*2*g*(6-2*y), -g**2*2*f*(9-2*x)], 1)/64727.


def line(sc, d, turn=0., off=OFF): d = np.array(d, float); return lambda s: (sc, np.array([[d[0]*s, d[1]*s, turn*s]]), off)
_b = lambda t=0., c=C: one(box(c, 2.4, 1.6, t))
def _along():
    c = C.copy(); c[1] = OFF[1]+2+.8                              # lower side on the lattice line y = 2.21
    return lambda s: (_b(0., c), np.array([[0, 0, .1*(s-.5)]]), OFF)
def _carried(s): d = np.array([1., .6])*s; o = one(box(C+d, 2.4, 1.6, .3)); o['wall'] = wall(rect(d[0], d[1], 9+d[0], 6+d[1])); return o, np.zeros((1, 3)), OFF+d
MOVE = dict(side=line(_b(), (1, 0)), corner=line(_b(.3), (1, .6)), disc=line(one(disc(C, .8)), (1, .6)), split=line(one(box(C, 2.2, .05, 1.4)), (0, 1)), along=_along(),
            shift=lambda s: (_b(.3), np.zeros((1, 3)), OFF-np.array([1, .6])*s), carried=_carried)
def low(t): u = np.array([[-1.2, -.8], [1.2, -.8]])@np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); return -u[:, 1].min()
GAP = dict(gap=lambda g: (_b(0., (4.3, .8+g)), np.zeros((1, 3)), OFF), touch=lambda g: (_b(.3, (4.3, low(.3)+g)), np.zeros((1, 3)), OFF))
FILM = dict(level=GAP['gap'], disc=lambda g: (one(disc((4.3, 1+g), 1.)), np.zeros((1, 3)), OFF), tilt=lambda g: (_b(.1, (4.3, low(.1)+g)), np.zeros((1, 3)), OFF))
LONG = dict(level=2.4, disc=2., tilt=2.4)


from iface import poly
def rounded(c, lx, ly, r, n):
    """box with round corners: arcs as n sides, corners of the polygon on the arc"""
    p = []
    for (x, y), t0 in (((lx/2-r, ly/2-r), 0), ((-lx/2+r, ly/2-r), 1), ((-lx/2+r, -ly/2+r), 2), ((lx/2-r, -ly/2+r), 3)): t = np.pi/2*(t0+np.arange(n+1)/n); p += np.stack([x+r*np.cos(t), y+r*np.sin(t)], 1).tolist()
    return poly(p, 0, c, 0., (0, 0))
W = lambda s: (one(s), np.zeros((1, 3)), OFF)
FILM.update(round=lambda g: W(rounded((4.3, .8+g), 2.4, 1.6, .3, 8)), plate=lambda g: W(box((4.3, .025+g), 2.2, .05)), nook=lambda g: W(box((1.2+g, .8+g), 2.4, 1.6)))
