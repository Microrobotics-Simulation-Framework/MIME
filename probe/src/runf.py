"""Arms: a sealed thin wall and a wall's end passing a lattice line, with and without the face function.
Each arm writes json lines to out/<arm>.jsonl."""
import sys, json, os, time
import numpy as np
from ewf import Rig

VAR = {'P': ('shared', 'cell', 'plain'), 'HC': ('split', 'bit', 'hwchamber'), 'H': ('split', 'bit', 'hw')}
M1 = (0.52, 0.86, 0.37, 0.66)
M2 = (1.17, 1.49, 0.33, 0.61)


def run(N, rects, var, ff, eigs=False):
    f, r, l = VAR[var]
    t0 = time.time()
    R = Rig(2 * N, N, 1.0 / N, rects, 3, funcs=f, rows=r, lift=l, ffun=ff)
    try:
        o = R.solve([1.0, 0.3, 0, 0], eigs=eigs)
    except RuntimeError as e:
        return {'error': str(e)[:200]}
    F = np.array(o['F'])
    o['leak'] = float(np.hypot(F[2], F[3]) / np.hypot(F[0], F[1]))
    o['nface'] = R.nface
    o['sec'] = time.time() - t0
    return o


def wall(N, toh, off, top=2.0):
    a = 1.0 + off / N
    return (a, a + toh / N, -1.0, top, 0)


if __name__ == '__main__':
    arm, exp, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
    tohs = [float(v) for v in sys.argv[4].split(',')]
    offs = [float(v) for v in sys.argv[5].split(',')]
    cases = [c.split(':') for c in sys.argv[6].split(',')]
    bs = [float(v) for v in sys.argv[7].split(',')] if len(sys.argv) > 7 else [2.0]
    os.makedirs('out', exist_ok=True)
    with open('out/%s.jsonl' % arm, 'w') as fh:
        for toh in tohs:
            for off in offs:
                for b in bs:
                    for var, ff in cases:
                        o = run(N, [wall(N, toh, off, top=b), M1 + (1,), M2 + (2,)], var, ff, eigs=(exp == 'eig'))
                        fh.write(json.dumps(dict(exp=exp, N=N, toh=toh, off=off, b=b, var=var, ff=ff, **o)) + '\n')
                        fh.flush()
