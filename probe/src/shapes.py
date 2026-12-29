"""Scenes for the tetrahedral program: solids, stiffness, loads, written from the word description.
Room 8 x 6 x 6. A load = list of (body, piece names, total force F, matrix M, centre): force per volume (F + M (x - centre)) / volume of those pieces.
half=True: only 0 < y < 3 is meshed; each load is even or odd in y - 3."""
import numpy as np
from netgen.occ import *
ex, ey, ez = np.eye(3)
Z3 = np.zeros((3, 3))
def mat(*t):
    M = np.zeros((3, 3))
    for i, j, v in t: M[i, j] = v
    return M
SPIN_Y = mat((0, 2, 1), (2, 0, -1)); SHEAR_XZ = mat((0, 2, 1), (2, 0, 1)); STRETCH = np.diag([-1., -1, 2])
SPIN_Z = mat((0, 1, -1), (1, 0, 1)); SHEAR_XY = mat((0, 1, 1), (1, 0, 1)); LIFT_Y = mat((2, 1, 1))


def turn(axis, ang):
    """right-handed rotation matrix from a unit quaternion"""
    a = np.array(axis, float); a /= np.linalg.norm(a); w = np.cos(ang / 2); x, y, z = a * np.sin(ang / 2)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Body:
    """box of half sizes h centred at c, cut across its first axis at `cuts`; optional rotation or bend radius (axis along y, ends up)"""
    def __init__(s, name, ratio, c, h, cuts=(), axis=None, ang=0., rad=0., cutz=()):
        s.name, s.ratio, s.c, s.h, s.rad, s.axis, s.ang = name, ratio, np.array(c, float), np.array(h, float), rad, axis, ang
        k = [-h[0], *cuts, h[0]]; kz = [-h[2], *cutz, h[2]]; s.pieces = [(f'{name}{i}{j}', a, b, lo, hi) for i, (a, b) in enumerate(zip(k[:-1], k[1:])) for j, (lo, hi) in enumerate(zip(kz[:-1], kz[1:]))]; s.vol = {n: (b - a) * 2 * h[1] * (hi - lo) for n, a, b, lo, hi in s.pieces}
    def solids(s):
        out = []; h, c = s.h, s.c
        for n, a, b, lo, hi in s.pieces:
            if s.rad:
                R = s.rad; P = lambda q1, q3: gp_Pnt(c[0] + (R - q3) * np.sin(q1 / R), c[1] - h[1], c[2] + R - (R - q3) * np.cos(q1 / R)); m = (a + b) / 2
                w = Wire([ArcOfCircle(P(a, -h[2]), P(m, -h[2]), P(b, -h[2])), Segment(P(b, -h[2]), P(b, h[2])), ArcOfCircle(P(b, h[2]), P(m, h[2]), P(a, h[2])), Segment(P(a, h[2]), P(a, -h[2]))]); g = Face(w).Extrude(2 * h[1] * gp_Vec(0, 1, 0))
            else:
                g = Box((c[0] + a, c[1] - h[1], c[2] + lo), (c[0] + b, c[1] + h[1], c[2] + hi))
                if s.ang: g = g.Rotate(Axis(tuple(c), gp_Dir(*map(float, s.axis))), np.degrees(s.ang))
            out.append((n, g))
        return out
    def on_cut(s, p):
        """is the point p on one of the cuts across the first axis"""
        d = np.array(p) - s.c
        if s.rad: q = s.rad * np.arctan2(d[0], s.rad - d[2])
        elif s.ang: q = (turn(s.axis, s.ang).T @ d)[0]
        else: q = d[0]
        return any(abs(q - a) < 1e-6 for _, a, *_ in s.pieces[1:] if a > -s.h[0])
    def load(s, F=(0, 0, 0), M=Z3, only=None):
        ps = [p[0] for p in s.pieces] if only is None else [s.pieces[i][0] for i in only]; return (ps, np.array(F, float), np.array(M, float), s.c, sum(s.vol[p] for p in ps))


EVEN = {'push_x', 'push_z', 'spin_y', 'shear_xz', 'stretch_z', 'corner', 'squeeze', 'slide', 'bend', 'pull', 'x_low', 'z_low', 'x_high', 'z_high', 'shear_low', 'stretch_high'}


def block_loads(b, front):
    L = dict(push_x=[b.load(ex)], push_y=[b.load(ey)], push_z=[b.load(ez)], spin_y=[b.load(M=SPIN_Y)], shear_xz=[b.load(M=SHEAR_XZ)], stretch_z=[b.load(M=STRETCH)], spin_z=[b.load(M=SPIN_Z)], shear_xy=[b.load(M=SHEAR_XY)])
    L['corner'] = [b.load(ex, only=front)]; return L
def sheet_loads(b):
    return dict(push_x=[b.load(ex)], push_y=[b.load(ey)], push_z=[b.load(ez)], spin_y=[b.load(M=SPIN_Y)], spin_z=[b.load(M=SPIN_Z)], shear_xy=[b.load(M=SHEAR_XY)],
                bend=[b.load(.5 * ez, only=[0]), b.load(-ez, only=[1]), b.load(.5 * ez, only=[2])], pull=[b.load(-ex, only=[0]), b.load(ex, only=[2])], twist=[b.load(M=-LIFT_Y, only=[0]), b.load(M=LIFT_Y, only=[2])])


def scene(name):
    """-> bodies, loads, al, half"""
    k, *a = name.split('-'); v = [None if t == 'None' else float(t) for t in a] if k != 'fresh' else None; H = (1, .8, .6); half = True
    if k == 'press':
        r, g, al = v; c = np.array([3.87, 3, 3.06]); b = Body('block', r, c, H, (0,), cutz=(0,)); d = (.6 + g + .2) * ez; lo, hi = Body('low', None, c - d, (1.45, 1.17, .2)), Body('high', None, c + d, (1.45, 1.17, .2)); B = [b, lo, hi]
        L = dict(squeeze=[lo.load(ez), hi.load(-ez)], slide=[lo.load(-ex), hi.load(ex)], **block_loads(b, [3]))
    elif k == 'block': r, t, al = v; b = Body('block', r, (3.87, 3, 3.06), H, (0,), ey, t, cutz=(0,)); B = [b]; L = block_loads(b, [3])
    elif k == 'cant': r, al = v; b = Body('block', r, (3.87, 3.11, 3.06), H, (0,), (1, 2, 3), .35, cutz=(0,)); B = [b]; L = block_loads(b, [3]); half = False
    elif k == 'floor': r, g, al = v; b = Body('block', r, (3.87, 3, .6 + g), H, (0,), cutz=(0,)); B = [b]; L = block_loads(b, [3])
    elif k == 'tfloor': r, _, t, g, al = v; b = Body('block', r, (3.87, 3, g + np.sin(t) + .6 * np.cos(t)), H, (0,), ey, t, cutz=(0,)); B = [b]; L = block_loads(b, [3])
    elif k == 'sheet': r, t, R, g, al = v; b = Body('sheet', r, (3.87, 3, 3.06 if g is None else g + t / 2), (2, 1.5, t / 2), (-1, 1), rad=R); B = [b]; L = sheet_loads(b)
    elif k == 'two':
        r, r2, g, al = v; b = Body('low', r, (3.6, 3, 2.4), (1, .8, .5)); d = Body('high', r2, (4.1, 3, 3.3 + g), (.9, .6, .4)); B = [b, d]
        L = dict(x_low=[b.load(ex)], z_low=[b.load(ez)], x_high=[d.load(ex)], z_high=[d.load(ez)], squeeze=[b.load(ez), d.load(-ez)], slide=[b.load(ex), d.load(-ex)], shear_low=[b.load(M=SHEAR_XZ)], stretch_high=[d.load(M=STRETCH)])
    elif k == 'fresh':                         # three drawn scenes of another scorer, numbers written out
        r, al, c, h, R = {'sheet-553872': (15.9, 1e4, (3.767, 3, 2.975), (1.792, 1.502, .0485), 0), 'sheet-971161': (2.1, 1e4, (3.645, 3, .224), (1.728, 1.222, .042), 0), 'bent-500034': (3.2, 1e4, (4.05, 3, .2465), (1.631, 1.454, .0425), 3.242)}['-'.join(a)]
        b = Body('sheet', r, c, h, (-h[0] / 2, h[0] / 2), rad=R); B = [b]; L = sheet_loads(b)
    else: raise ValueError(name)
    return B, L, al, half

