"""The present code unchanged, plus the share of the power held by the joins of its pressures at rest."""
import numpy as np, present
from present import path
def rest(sc, h=1., off=(0., 0.), t=0., pts=None):
    k = {}; f = present.marks
    def g(S, u, p, s): k['tie'] = np.einsum('ij,ij->j', p, S.C@p); return f(S, u, p, s)
    present.marks = g
    try: o = present.rest(sc, h, off, t, None)
    finally: present.marks = f
    return dict(o, tie=k['tie'])
