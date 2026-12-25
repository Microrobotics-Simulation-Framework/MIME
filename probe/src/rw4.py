"""The closing hole once more: 'closed' is now two TOUCHING plates (the limit of the weight), not one plate.
rw4.py hole N a-b forms es out (as rw3.py) ; rw4.py pinch N a-b forms s out (step from closed to s, 3 s)
"""
import sys, json
import numpy as np
import rw2
import rw3


def hole(N, e, par):
    h = 1.0 / N
    s = _hole(N, max(e, 0.25), par)
    a = s[0][1]
    return [s[0], (a + e * h,) + s[1][1:]]


_hole = rw3.hole
rw3.hole = hole
_geo = rw2.geometry


def geometry(kind, N, e, par):
    if kind == 'pinch':
        s = _geo(kind, N, 0.25, par)
        return [s[0], (s[0][1] + e / N,) + s[1][1:]]
    return _geo(kind, N, e, par)


rw2.geometry = geometry
if __name__ == '__main__':
    mode, N = sys.argv[1], int(sys.argv[2])
    a, b = [int(v) for v in sys.argv[3].split('-')]
    forms, fo = sys.argv[4].split(','), open(sys.argv[6], 'a')
    es = [float(t) for t in sys.argv[5].split(',')]
    for sd in range(a, b):
        if mode == 'hole':
            for v in es:
                for o in rw3.solve_hole(N, v, sd, forms):
                    print(json.dumps(o), file=fo, flush=True)
        else:
            s = es[0]
            res = [rw2.solve('pinch', N, e, sd, forms) for e in (0.0, s, 3 * s)]
            for k, fm in enumerate(forms):
                E = [r[k]['E'] for r in res]
                J = (E[1] - E[0]) - 0.5 * (E[2] - E[1])
                print(json.dumps(dict(kind='pinch', N=N, seed=sd, form=fm, s=s, E=E, step=abs(J) / abs(E[1]))), file=fo, flush=True)
