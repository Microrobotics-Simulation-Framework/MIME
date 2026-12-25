"""cases_t.py: thin films lying inside one tile, away from its faces. scene('film:e:L:kind') with the thickness 10^-e, L finer regions round the film.
kind i: 3.4 long both ways, inside the middle tile; l: long in y through three tiles; w: a film between a box and the outer wall's side, closed at two ends by walls (loaded along its length)."""
import numpy as np
from boxrig import BoxRig
LO, HI = np.array([-5.52, -5.38, -5.61]), np.array([5.44, 5.63, 5.29])


def scene(name):
    _, e, L, kind = name.split(':'); e = 10.**-float(e); L = int(L); x = .37
    y0, y1 = (-1.72, 1.66) if kind == 'i' else (-4.6, 4.7); z0, z1 = -1.63, 1.71
    B = [((-1.4, y0, z0), (x, y1, z1)), ((x + e, y0 + .05, z0), (1.6, y1, z1 - .04))]
    if kind == 'w': B += [((-1.4, y0, z0 - .8), (1.6, y1, z0)), ((-1.4, y0, z1 - .04), (1.6, y1, z1 + .8))]
    r = BoxRig(B, 0, None, 1., LO, HI); r.L = L
    if L > 0: r.o.append(2 * np.array([7, 5, 7])); r.n.append(10)
    if L > 1: r.o.append(2 * np.array([15, 11, 15])); r.n.append(12)
    return r, (-2, 2), 'film %.0e, kind %s, %d finer' % (e, kind, L), False
