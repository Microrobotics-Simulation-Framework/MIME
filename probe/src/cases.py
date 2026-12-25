"""Geometries for the tests."""
import numpy as np
from att2d import Model, Body, rect, plate


def tree_point(P, L):
    """Refine the cells that contain point P (lattice units), to depth L."""
    def ref(lev, i, j):
        Wh = 1.0 / 2 ** lev
        return i * Wh <= P[0] <= (i + 1) * Wh and j * Wh <= P[1] <= (j + 1) * Wh
    return ref


def tree_block(x0, y0, x1, y1, inner=None):
    """Level 1 in the block; level 2 in the inner block (if given)."""
    def ref(lev, i, j):
        Wh = 1.0 / 2 ** lev
        cx, cy = (i + .5) * Wh, (j + .5) * Wh
        if lev == 0:
            return x0 < cx < x1 and y0 < cy < y1
        if lev == 1 and inner is not None:
            return inner[0] < cx < inner[2] and inner[1] < cy < inner[3]
        return False
    return ref


def wedge(tip, ang, half, R=30.0):
    """A wedge body with its tip at 'tip', axis direction 'ang' (pointing into the body), half angle."""
    t = np.array(tip, float)
    a, b = ang - half, ang + half
    return Body([t, t + R * np.array([np.cos(a), np.sin(a)]), t + R * np.array([np.cos(b), np.sin(b)])])


def case(name, s=1e-3, N=6):
    """Returns (N, bodies, refine, Lmax, comment)."""
    r2 = tree_block(2, 2, 4, 4)
    if name == 'hang':        # wedge tip just inside a coarse cell beside a hanging face
        return N, [wedge((2 - s, 3.5 - 0.7 * s), np.pi + 0.3, 1.2)], r2, 1
    if name == 'hangfine':    # wedge wets only a sliver of a fine cell on a hanging face
        return N, [wedge((2 + s, 2.5 + 0.6 * s), 0.4, 1.3)], r2, 1
    if name == 'corner3':     # levels 0, 1, 2 meet at the corner (3, 3); a wall through its neighbourhood
        def ref(lev, i, j):
            Wh = 1.0 / 2 ** lev
            x, y = i * Wh, j * Wh
            if lev == 0:
                return not (i == 2 and j == 2) and 2 <= i <= 3 and 2 <= j <= 3
            return lev == 1 and x == 3.0 and y == 3.0
        return N, [wedge((3 + s, 3 + 0.4 * s), 0.9, 1.1)], ref, 2
    if name == 'jump2':       # a level-2 block against level-0 cells (two-level jump at a face)
        def ref(lev, i, j):
            Wh = 1.0 / 2 ** lev
            x = i * Wh
            return (lev == 0 and i == 3 and j in (2, 3)) or (lev == 1 and x == 3.0)
        return N, [wedge((3 - s, 3.3), np.pi - 0.2, 0.5)], ref, 2
    if name == 'twobit':      # a thin plate through cells and through a hanging face
        return N, [plate((1.3, 1.1), (3.7, 4.9), max(s, 1e-12))], r2, 1
    if name == 'regions2':    # a plate from wall to wall: two fluid regions
        return N, [plate((-1, 1.37), (7, 4.21), 0.21)], r2, 1
    if name == 'regions3':    # two plates: three regions, one of them thin
        return N, [plate((-1, 1.37), (7, 4.21), 0.21), plate((2.41, -1), (3.3, 7), 0.13)], r2, 1
    if name == 'pocket':      # three plates close a triangle of fluid inside the refined block
        return N, [plate((2.2, 2.3), (3.9, 2.45), 0.1), plate((3.8, 2.2), (2.9, 3.9), 0.1), plate((3.1, 3.9), (2.2, 2.2), 0.1)], r2, 1
    if name == 'sliver':      # a wedge whose side passes a lattice vertex at distance s (a face wet by s)
        return N, [wedge((3 - s, 0.4), np.pi / 2 + 1e-3, 0.02)], r2, 1
    if name == 'sliverhang':  # the same at a hanging face
        return N, [wedge((2 - s, 0.4), np.pi / 2 + 1e-3, 0.02)], r2, 1
    if name == 'tips':        # two wedges tip to tip: a throat of width s between two halves
        c = np.array([3.37, 3.41])
        return N, [wedge(c + (0, s / 2), np.pi / 2, 1.3), wedge(c - (0, s / 2), -np.pi / 2, 1.3)], tree_point(c, 1), 1
    if name == 'tips0':
        c = np.array([3.37, 3.41])
        return N, [wedge(c + (0, s / 2), np.pi / 2, 1.3), wedge(c - (0, s / 2), -np.pi / 2, 1.3)], (lambda *a: False), 0
    if name == 'slit':        # a channel of width s and length 1.4 along the lattice between two halves
        return N, [rect(2.3, -1, 3.7, 3.4), rect(2.3, 3.4 + s, 3.7, 7)], (lambda *a: False), 0
    if name == 'slitob':      # the same, oblique (17 degrees)
        e = np.array([np.cos(0.3), np.sin(0.3)])
        n = np.array([-e[1], e[0]])
        c = np.array([3.03, 3.11])
        A = Body([c - .7 * e, c + .7 * e, c + .7 * e - 9 * n, c - .7 * e - 9 * n])
        Bb = Body([c - .7 * e + s * n, c + .7 * e + s * n, c + .7 * e + 9 * n, c - .7 * e + 9 * n])
        return N, [A, Bb], (lambda *a: False), 0
    if name == 'plain':
        return N, [wedge((3 - s, 3.3), np.pi - 0.2, 0.5)], (lambda *a: False), 0
    raise KeyError(name)


def make(name, s=1e-3, N=6, **kw):
    N, bodies, ref, L = case(name, s, N)
    return Model(N, bodies, ref, L, **kw)
