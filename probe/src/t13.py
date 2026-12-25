import numpy as np
from lay3 import Slab
from lay import Strip
np.set_printoptions(linewidth=200, precision=3)
# singular values of the rows (unit-energy unknowns, unit rows): how many fall like root e
for n in (4, 6):
    sv = {}
    for e in (1e-4, 1e-8):
        s = Slab(n, [e, 1.0, 0.63]); L = np.linalg.cholesky(s.K); G = np.linalg.solve(L, s.B.T).T   # rows against the energy
        sv[e] = np.linalg.svd(G, compute_uv=False)[:-1]
    r = sv[1e-4] / sv[1e-8]; f = (r > 50) & (r < 200)
    print('3-D n %d: rows %d; singular values (rows against the energy) falling like root e: %d; they are %s x root e; least other %.3f' % (n, len(r) + 1, f.sum(), np.array2string(sv[1e-8][f][[0, -1]] / 1e-4), sv[1e-8][~f].min()))
