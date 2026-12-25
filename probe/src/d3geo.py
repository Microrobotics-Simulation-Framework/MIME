"""bodies from the plain numbers of a pose."""
import numpy as np
from geom import Body, Ellipsoid, Capsule, Box


def bodies(c):
    out = []
    for b in c['bodies']:
        P = []
        for p in b['parts']:
            if p['kind'] == 'capsule':
                P.append(Capsule(p['p'], p['q'], p['r']))
            elif p['kind'] == 'box':
                P.append(Box(p['c'], p['half'], np.array(p['R'])))
            else:
                P.append(Ellipsoid(p['c'], p['axes'], np.array(p['R'])))
        out.append(Body(P, b['centre'], b['length']))
    return out
