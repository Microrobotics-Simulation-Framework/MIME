"""Form F:gam = V with each face's tie multiplied by the dry share of its two cells (no tie between whole cells).
Arguments as rw2.py; the forms of rw2.py stay available."""
import sys, json
import numpy as np
import rw2

_rows, _ties = rw2.rows, rw2.ties


def rows(A, form):
    return _rows(A, 'V' if form == 'F' else form)


def ties(A, D, form, gam):
    if form != 'F':
        return _ties(A, D, form, gam)
    wet = {}
    for k, b in enumerate(A['bits']):
        wet[b['cell']] = wet.get(b['cell'], 0.0) + D['info'][k]['area'] * A['N'] ** 2
    out = []
    for c1, c2, G in _ties(A, D, 'V', gam):
        phi = 1.0 - 0.5 * (min(wet[c1], 1.0) + min(wet[c2], 1.0))
        if phi > 1e-14:
            out.append((c1, c2, G * np.sqrt(phi)))
    return out


rw2.rows, rw2.ties = rows, ties
if __name__ == '__main__':
    mode, kind, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
    a, b = [int(v) for v in sys.argv[4].split('-')]
    forms, fo = sys.argv[5].split(','), open(sys.argv[7], 'a')
    es = [float(v) for v in sys.argv[6].split(',')]
    for sd in range(a, b):
        if mode == 'step':
            s = es[0]
            res = [rw2.solve(kind, N, e, sd, forms) for e in (-3 * s, -s, s, 3 * s)]
            for k, fm in enumerate(forms):
                E = [r[k]['E'] for r in res]
                J = (E[2] - E[1]) - 0.5 * ((E[3] - E[2]) + (E[1] - E[0]))
                print(json.dumps(dict(kind=kind, N=N, seed=sd, form=fm, s=s, E=E, step=abs(J) / abs(E[1]))), file=fo, flush=True)
        else:
            for e in es:
                for o in (rw2.star if mode == 'star' else rw2.solve)(kind, N, e, sd, forms):
                    if kind == 'pose':
                        q = o['form'].split(':')
                        o.update(form=q[0], gam=float(q[1]) if len(q) > 1 else 0.0)
                    print(json.dumps(o), file=fo, flush=True)
