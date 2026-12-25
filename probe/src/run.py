"""Arms: thin solids on a fixed lattice. Each arm writes json lines to out/<arm>.jsonl."""
import sys, json, time, os
import numpy as np
from ew import Rig

VAR = {'P': ('shared', 'cell', 'plain'),      # the present writing
       'r': ('shared', 'bit', 'plain'),       # rows alone changed
       'f': ('split', 'cell', 'plain'),       # functions alone changed
       'fr': ('split', 'bit', 'plain'),
       'l': ('shared', 'cell', 'chamber'),    # lift alone changed
       'rl': ('shared', 'bit', 'chamber'),
       'fl': ('split', 'cell', 'chamber'),
       'C': ('split', 'bit', 'chamber'),      # all three
       'PH': ('shared', 'cell', 'hw'),        # present functions and rows, lift h Phi_b w
       'H': ('split', 'bit', 'hw'),           # split functions, rows a part, lift h Phi_b w
       'HC': ('split', 'bit', 'hwchamber'),
       'B': ('band', 'cell', 'hw'),           # shared functions and rows a cell, plus the E set
       'BC': ('band', 'cell', 'hwchamber')}   # the same, lift zero in regions the piece does not touch

M1 = (0.52, 0.86, 0.37, 0.66)   # moving block, left of the wall
M2 = (1.17, 1.49, 0.33, 0.61)   # held block, right of the wall


def run(N, rects, npiece, var, g, eigs=False, visc=None, Nx=None):
    f, r, l = VAR[var]
    R = Rig(Nx or 2 * N, N, 1.0 / N, rects, npiece, funcs=f, rows=r, lift=l, visc=visc)
    try:
        o = R.solve(g, eigs=eigs)
    except RuntimeError as e:
        o = {'error': str(e)[:200], 'F': [float('nan')] * len(g), 'null': -1, 'dead': -1, 'incons': -1, 'n': -1, 'rows': -1, 'schur_min': -1}
    o['nreg'] = R.nreg
    o['minvol'] = float(min(R.bitvol.values()) * N * N)
    return o


def wall(N, toh, off, top=2.0):
    a = 1.0 + off / N
    return (a, a + toh / N, -1.0, top, 0)


def leak(o):
    F = np.array(o['F'])
    return float(np.hypot(F[2], F[3]) / np.hypot(F[0], F[1]))


def emit(fh, **k):
    fh.write(json.dumps(k) + '\n')
    fh.flush()


def sealed(fh, N, tohs, offs, variants):
    for toh in tohs:
        for off in offs:
            for v in variants:
                o = run(N, [wall(N, toh, off), M1 + (1,), M2 + (2,)], 3, v, [1.0, 0.3, 0, 0])
                emit(fh, exp='sealed', N=N, toh=toh, off=off, var=v, leak=leak(o), **o)


def tip(fh, N, toh, off, bs, variants):
    for b in bs:
        for v in variants:
            o = run(N, [wall(N, toh, off, top=b), M1 + (1,), M2 + (2,)], 3, v, [1.0, 0.3, 0, 0])
            emit(fh, exp='tip', N=N, toh=toh, off=off, b=b, var=v, leak=leak(o), **o)


def fin(fh, N, toh, yoff, variants, L=0.33):
    c = 0.5 + yoff / N
    for v in variants:
        rects = [(0.70, 0.95, 0.40, 0.63, 1), (0.95, 0.95 + L, c, c + toh / N, 1)]
        o = run(N, rects, 2, v, [0.0, 1.0])
        emit(fh, exp='fin', N=N, toh=toh, yoff=yoff, var=v, **o)


def slide(fh, N, toh, off, variants):
    """a sealed wall that moves in its own plane (piece 1); a held block each side."""
    for v in variants:
        a = 1.0 + off / N
        rects = [(a, a + toh / N, -1.0, 2.0, 1), M1 + (2,), M2 + (3,)]
        o = run(N, rects, 4, v, [0.0, 1.0, 0, 0, 0, 0])
        emit(fh, exp='slide', N=N, toh=toh, off=off, var=v, **o)


def membrane(fh, N, toh, off, variants):
    """two fluids: viscosity 1 left of the wall, mur right; a mover each side."""
    for v in variants:
        for mur in (1.0, 100.0):
            a = 1.0 + off / N
            visc = lambda x, y, a=a, mur=mur: 1.0 if x < a + 0.5 * toh / N else mur
            o = run(N, [wall(N, toh, off), M1 + (1,), M2 + (2,)], 3, v, [1.0, 0.3, -0.4, 0.7], visc=visc)
            emit(fh, exp='membrane', N=N, toh=toh, off=off, var=v, mur=mur, **o)


def cross(fh, N, toh, off, yoff, variants):
    """two sealed walls that cross: four chambers; mover lower left, held block upper right."""
    for v in variants:
        c = 0.5 + yoff / N
        rects = [wall(N, toh, off), (-1.0, 3.0, c, c + toh / N, 0),
                 (0.52, 0.86, 0.12, 0.38, 1), (1.17, 1.49, 0.66, 0.88, 2)]
        o = run(N, rects, 3, v, [1.0, 0.3, 0, 0])
        emit(fh, exp='cross', N=N, toh=toh, off=off, yoff=yoff, var=v, leak=leak(o), **o)


def spd(fh, N, tohs, offs, variants):
    for toh in tohs:
        for off in offs:
            for v in variants:
                o = run(N, [wall(N, toh, off), M1 + (1,), M2 + (2,)], 3, v, [1.0, 0.3, 0, 0], eigs=True)
                emit(fh, exp='spd', N=N, toh=toh, off=off, var=v, leak=leak(o), **o)


def path(N, cells, n):
    """n tip heights over `cells` lattice cells starting at 0.5 - h/3, plus points close to each line crossed."""
    h = 1.0 / N
    b = list(0.5 - h / 3 + cells * h * (np.arange(n) + 0.5) / n)
    for line in [j * h for j in range(N + 1) if 0.5 - h / 3 < j * h < 0.5 - h / 3 + cells * h]:
        for e in (1e-9, 1e-6, 1e-3, 1e-2):
            b += [line - e * h, line + e * h]
    return sorted(b)


if __name__ == '__main__':
    arm = sys.argv[1]
    os.makedirs('out', exist_ok=True)
    fh = open('out/%s.jsonl' % arm, 'w')
    a = sys.argv[2:]
    kind = a[0]
    if kind == 'sealed':
        sealed(fh, int(a[1]), [float(v) for v in a[2].split(',')], [float(v) for v in a[3].split(',')], a[4].split(','))
    elif kind == 'tip':
        N = int(a[1]); part, nparts = int(a[5]), int(a[6])
        bs = path(N, int(a[4]), 200)[part::nparts]
        tip(fh, N, float(a[2]), float(a[3]), bs, a[7].split(','))
    elif kind == 'tipfix':
        tip(fh, int(a[1]), float(a[2]) * int(a[1]), float(a[3]) * int(a[1]), [float(v) for v in a[4].split(',')], a[5].split(','))
    elif kind == 'fin':
        for toh in [float(v) for v in a[2].split(',')]:
            for yo in [float(v) for v in a[3].split(',')]:
                fin(fh, int(a[1]), toh, yo, a[4].split(','))
    elif kind == 'finfix':
        N = int(a[1])
        for yo in [float(v) for v in a[3].split(',')]:
            fin(fh, N, float(a[2]) * N, yo * N, a[4].split(','))
    elif kind == 'misc':
        N = int(a[1])
        for toh in [float(v) for v in a[2].split(',')]:
            slide(fh, N, toh, 0.37, a[3].split(','))
            membrane(fh, N, toh, 0.37, a[3].split(','))
            cross(fh, N, toh, 0.37, 0.21, a[3].split(','))
    elif kind == 'spd':
        spd(fh, int(a[1]), [float(v) for v in a[2].split(',')], [float(v) for v in a[3].split(',')], a[4].split(','))
    fh.close()
