import numpy as np
from bf import *
from audit import BOD
def setup2(seed,bname):
    rg = np.random.default_rng(seed)
    me = Mesh(14, 14, [(4, 4, 8, 9), (10, 10, 14, 14)])
    ang, off = BOD[bname]; body = (ang + rg.random() * 2 * np.pi, off * (0.9 + 0.2 * rg.random()))
    c0 = np.array([7.4, 6.4]) + rg.random(2); th = rg.random() * 2 * np.pi; dr = np.array([np.cos(th), np.sin(th)])
    return me, body, c0, dr
