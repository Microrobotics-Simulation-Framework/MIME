"""Poses: turned first about x, then y, then z (lab). Lowest corner at the gap."""
import numpy as np
ANG = dict(s=(0, 0, 0), t3=(0, .3, 0), m=(.3, .2, .4), e=(.785, .08, .4), c=(.7853981634, .6154797087, .4), c2=(.6, .5, .4))
def R(name):
    x, y, z = ANG[name]; c, s = np.cos, np.sin
    return np.array([[c(z), -s(z), 0], [s(z), c(z), 0], [0, 0, 1]]) @ np.array([[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]]) @ np.array([[1, 0, 0], [0, c(x), -s(x)], [0, s(x), c(x)]])
def cen(name, g, b=(1, 1, 1)): return [0., 0., float(g + np.abs(R(name)[2]) @ np.array(b))]
