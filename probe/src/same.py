"""same.py CFG POSE L: are the energy rows of an unchanged cell on a coarser level the same numbers as on the finer one? (columns matched by their content's order)"""
import sys
import numpy as np
from disc import Disc
from levels import Solver
from rigs import make
sv = Solver(Disc_ := (lambda d: (d.assemble(), d)[1])(Disc(make(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])))), lambda *a: None)
for f, l, P in zip(sv.lv[:-1], sv.lv[1:], sv.P):
    at = {c: i for i, c in enumerate(f.cells)}
    n = same = near = 0
    by = bs = 0
    for c, D, q in zip(l.cells, l.D, l.cols):
        if c not in at:
            continue
        E = f.D[at[c]]
        n += 1
        by += D.nbytes
        # columns as a set: sort both by their bytes
        a, b = {E[:, j].tobytes() for j in range(E.shape[1])}, [D[:, j].tobytes() for j in range(D.shape[1])]
        if D.shape == E.shape and all(x in a for x in b):
            same += 1
            bs += D.nbytes
        elif D.shape[1] <= E.shape[1]:
            near += 1
    print('level %d to %d: unchanged cells %d, same numbers bit for bit %d (%.3f of their bytes), other %d' % (f.K, l.K, n, same, bs / max(by, 1), n - same))
