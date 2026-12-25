import numpy as np
from lay3 import Slab
from t12 import custom
def tube(s, ax, j, r, mode):
    C = []
    for a in range(s.m):
        for gz in s.zin([r - 1, r]):
            for c in range(3):
                face = (gz == 2 * r); onecell = (a % 2 == 1) and not face
                keep = {'i': face, 'ii': (face and c == 2) or onecell, 'iii': face and c == 2, 'full': True}[mode]
                if keep: C.append(s.idx(a, 2 * j + 1, gz, c) if ax == 0 else s.idx(2 * j + 1, a, gz, c))
    cells = [(i, j) if ax == 0 else (j, i) for i in range(s.n)]
    return custom(s, C, cells, [r - 1, r])
n = 6; res = {}; size = {}
for e in (1e-3, 1e-5):
    s = Slab(n, [e, 1.0, 0.63]); st = s.stars()
    for mode in ('full', 'i', 'ii', 'iii'):
        try:
            tb = [tube(s, ax, j, r, mode) for ax in (0, 1) for j in range(n) for r in range(1, s.R)]
            res[(mode, e)] = s.spectrum(st + tb); size[mode] = (len(tb[0][0]) // n, tb[0][1].shape[1])
        except Exception as ex: print('mode', mode, 'e', e, 'failed:', type(ex).__name__, flush=True)
for mode in ('full', 'i', 'ii', 'iii'):
    if (mode, 1e-3) in res and (mode, 1e-5) in res:
        a, b = res[(mode, 1e-3)], res[(mode, 1e-5)]; z = (abs(a) < 1e-9) & (abs(b) < 1e-9); r = a[~z] / b[~z]; f = (r > 50) & (r < 200)
        print('tube %-5s unknowns a cell pair %d, in-rows functions a tube %d: zeros %d, falling with e %d, least other %.3f' % (mode, size[mode][0], size[mode][1], z.sum(), f.sum(), b[~z][~f].min()), flush=True)
