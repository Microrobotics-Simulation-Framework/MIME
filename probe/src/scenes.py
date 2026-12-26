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
def rounded(a=2.4, b=1.6, r=.3, n=6):
    P = []
    for (x, y, t0) in ((a/2-r, -b/2+r, -np.pi/2), (a/2-r, b/2-r, 0), (-a/2+r, b/2-r, np.pi/2), (-a/2+r, -b/2+r, np.pi)): P += [[x+r*np.cos(t0+np.pi/2*k/n), y+r*np.sin(t0+np.pi/2*k/n)] for k in range(n+1)]
    return P
import iface as _i
FILM['round'] = lambda g: (one(_i.poly(rounded(), 0, (4.3, .8+g), 0., (0, 0))), np.zeros((1, 3)), OFF)
LONG = dict(round=2.4, level=2.4, disc=2., tilt=2.4)
# mean force (x, y; torque) over the first cell of travel at speed 1 from rest, density 100: 2 x the least energy at a = 100 (second form, h = 1): what a foretold force jump is measured against
FORCE = dict(side=(609., 985., 247.), corner=(661., 956., 247.), disc=(354., 335., 38.), split=(597., 75., 112.), along=(609., 984., 247.)); FORCE['shift'] = FORCE['corner']

def bx(c, a, b, t=0.): return one(box(c, a, b, t))
FILM['nook'] = lambda g: (bx((1.2+g, .8+g), 2.4, 1.6), np.zeros((1, 3)), OFF)
FILM['plate'] = lambda g: (bx((4.3, .025+g), 2.4, .05), np.zeros((1, 3)), OFF)
FILM['thick'] = lambda g: (bx((4.3, .25+g), 2.4, .5), np.zeros((1, 3)), OFF)
LONG.update(nook=2.4, plate=2.4, thick=2.4)
def _lo(P, t): P = np.array(P, float); u = P@np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); return -u[:, 1].min()
def _r(a, b): return [[-a/2, -b/2], [a/2, -b/2], [a/2, b/2], [-a/2, b/2]]
TRI = [[0., -.6], [1.1, .4], [-1.1, .2]]
FILM['tplate'] = lambda g: (bx((4.3, _lo(_r(2.4, .05), .1)+g), 2.4, .05, .1), np.zeros((1, 3)), OFF)
FILM['slat'] = lambda g: (bx((4.3, _lo(_r(2., .2), .3)+g), 2., .2, .3), np.zeros((1, 3)), OFF)
FILM['tall'] = lambda g: (bx((4.3, 1.+g), .3, 2.), np.zeros((1, 3)), OFF)
FILM['tri'] = lambda g: (one(_i.poly(TRI, 0, (4.3, .6+g), 0., (0, 0))), np.zeros((1, 3)), OFF)
LONG.update(tplate=2.4, slat=2., tall=.3, tri=2.2)
