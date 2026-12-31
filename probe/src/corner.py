"""corner.py: the slope term with no corner fade, a sharp corner over a disc: with the smooth way function, with the plain distance, and without the term. Weak law 1e-6."""
import weakrest as w, numpy as np, json
from rule import *
for name in ('psq@0.7853981634', 'psq@0.485', 'pfin'):
    for lev in (0, 1):
        for tag, true, sl_ in (('way', False, True), ('way, no term', False, False), ('plain', True, True), ('plain, no term', True, False)):
            p = Pair(*scene(name, .01, 0. if name != 'pfin' else .05, lev, true=true), lev, slope=sl_); o = w.solve(p, 0., '1e-6', w.ownmat(p)); print(name[:9], 'level', lev, tag.ljust(15), o['R'].tolist() if 0 else np.round(o['R'], 4).tolist(), flush=True)
