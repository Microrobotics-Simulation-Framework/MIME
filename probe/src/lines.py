"""lines.py: beside a level's usual patches, one patch for each strip of thin wall cells, one and two cells wide, along both directions, with the full row of cells above."""
import numpy as np
from levels import Solver, complement


def with_lines(dc, log, thin=.02):
    """a Solver whose levels carry strip patches; dc.rig.lo[2] is the height of the wall; -> solver, functions and numbers added"""
    plain, z0, tally = Solver.patches, dc.rig.lo[2], dict(patches=0, numbers=0, cells=0, functions=0, numbers_usual=0)

    def patches(s, l, log):
        plain(s, l, log)
        old = s.patch.pop()
        tally['numbers_usual'] += sum(q[1].size for q in old)
        k = np.array([c[0] for c in l.cells])
        h = np.array([dc.rig.hk(i) for i in k])
        x0 = dc.rig.org + np.array([I for _, I in l.cells]) * h[:, None]
        low = (x0[:, 2] < z0 - 1e-12) & (x0[:, 2] + h > z0) & (x0[:, 2] + h - z0 < thin)
        add = set()
        if low.any():
            both = low | (x0[:, 2] >= z0) & (x0[:, 2] < z0 + h[low].max() * .99)
            for i in np.nonzero(low)[0]:
                for a in (0, 1):
                    for w in (0, 1):
                        m = both & (x0[:, a] < x0[i, a] + h[i] - 1e-9) & (x0[:, a] + h > x0[i, a] - w * h[i] + 1e-9)
                        q = np.nonzero(m)[0]
                        if (k[q] == l.K).any():
                            add.add(tuple(q))
        new = []
        for q in sorted(add):
            C = l.inside(q)
            rows = [r for c in q for r in l.crow[c]]
            t, _ = l.closing(rows)
            Y, _, parts, _ = l.local(C, q, rows, complement(t))
            if Y.shape[1]:
                new.append((C, Y, parts))
                tally['patches'] += 1
                tally['numbers'] += Y.size
                tally['cells'] = max(tally['cells'], len(q))
                tally['functions'] = max(tally['functions'], len(C))
        s.patch.append(old + new)
    Solver.patches = patches
    try:
        return Solver(dc, log), tally
    finally:
        Solver.patches = plain
