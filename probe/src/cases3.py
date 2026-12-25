"""cases3.py: the 24 fresh poses (seed 30312; off uniform (24, 3), then d normal (24, 3) made unit) and the families of the depth sweep.
A case name: FAMILY POSE L [shift], e.g. b3L5, d4s1L6. gap, centre of the nest and lattice shift follow from the family and L."""
import re, numpy as np
g = np.random.default_rng(30312); OFF = g.random((24, 3)); DIR = g.standard_normal((24, 3)); DIR /= np.linalg.norm(DIR, axis=1)[:, None]
SH = [t * np.array([1., .6180, -.3820]) for t in (0., .05, .11, .23)]       # of the lattice cell, h = 1; every level's strips change, the film does not
def case(k):
    m = re.fullmatch(r'([a-z])(\d+)(?:s(\d))?L(\d)', k); f, p, s, L = m[1], int(m[2]), int(m[3] or 0), int(m[4]); off, d = OFF[p] + (SH[s] if f != 'f' else 0.), DIR[p]
    # a: gap 3, nest centred on the body's surface point nearest the cavity (one curved wall, no film); o: gap 3, nest in the middle of the open fluid (no wall in the deep levels)
    # b, d: gap 0.03, nest in the middle of the gap; c: gap 0.03 x 2^(3 - L); e: gap 0.03, nest on the body's surface point on the side AWAY from the gap (film present, deep levels at a wall without film)
    # f: the nest at the gap as b, gap 0.03 / 2^s at any L (parts the gap from the depth in c)
    gap = dict(a=3., o=3., b=.03, d=.03, e=.03, c=.03 * 2.**(3 - L), f=.03 * 2.**-s)[f]; ecc = 4 - gap; C0 = off + ecc * d; nest = dict(a=C0 + 3 * d, e=C0 - 3 * d).get(f, C0 + (3 + gap / 2) * d)
    return dict(off=off, d=d, ecc=float(ecc), gap=float(gap), L=L, nest=nest)
