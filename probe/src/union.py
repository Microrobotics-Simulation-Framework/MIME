"""Rig and Disc of the general layer with levels that are any graded union of cells instead of one nested cube."""
import numpy as np
from geom import Rig, RULE
from disc import Disc, Leaf, LOC, NB26

MASK = {}
for _v in NB26:
    _m = np.ones(27, bool)
    for _d in range(3):
        if _v[_d]:
            _m &= LOC[:, _d] == (2 if _v[_d] > 0 else 0)
    MASK[_v] = _m


class URig(Rig):
    def __init__(self, bodies, cavity, S, h=1.0, half=8.0, **kw):
        super().__init__(bodies, cavity, np.zeros(3), h, 0, 3.0, half=half, **kw)
        self.L = len(S)
        self.S = [set(map(tuple, s.tolist())) for s in S]                          # split cells by level

    def in_region(self, k, I):
        if k <= 0:
            return super().in_region(k, I)
        return (I[0] >> 1, I[1] >> 1, I[2] >> 1) in self.S[k - 1]

    def refined(self, k, I):
        return 0 <= k < self.L and tuple(I) in self.S[k]


class UDisc(Disc):
    def find_leaves(self):
        r = self.rig
        self.leaves, self.drywet = [], 0
        g1 = RULE[r.order or r.orders[1]][0][0]
        for k in range(r.L + 1):
            h = r.hk(k)
            if k == 0:
                it = ((a, b, c) for a in range(r.n0) for b in range(r.n0) for c in range(r.n0))
            else:
                it = sorted((2 * p[0] + a, 2 * p[1] + b, 2 * p[2] + c) for p in r.S[k - 1] for a in (0, 1) for b in (0, 1) for c in (0, 1))
            for I in it:
                if r.refined(k, I):
                    continue
                x0 = r.org + h * np.array(I)
                q = r.vol_quad(x0, h)
                if q is None or not q[1].sum() > 0:
                    self.drywet += r.near(x0, x0 + h) not in (None, [])
                    continue
                lf = Leaf()
                lf.k, lf.I, lf.x0, lf.h, lf.q, lf.vol = k, I, x0, h, q[:2], float(q[1].sum())
                lf.touch, lf.wall = set(int(i) for i in np.unique(q[4])), (q[3].sum(0), ((q[2] - x0 - 0.5 * h) * q[3]).sum(0))
                pn, px = q[0].min(0), q[0].max(0)
                e = (px - pn) * g1 / (1 - 2 * g1)
                lf.a = np.maximum(x0, pn - e)
                lf.l = np.minimum(x0 + h, px + e) - lf.a
                lf.md = (((q[0] - x0) / h) * q[1][:, None]).sum(0) / lf.vol
                self.leaves.append(lf)
        self.leafid = {(lf.k, lf.I): i for i, lf in enumerate(self.leaves)}

    def surface_nodes(self, k, I):
        """27 flags: nodes that touch a coarser cell (by face, edge or corner)."""
        out = np.zeros(27, bool)
        if k < 1:
            return out
        r, top = self.rig, self.rig.n0 * 2**k
        for v in NB26:
            J = (I[0] + v[0], I[1] + v[1], I[2] + v[2])
            if all(0 <= j < top for j in J) and not r.in_region(k, J):
                out |= MASK[v]
        return out
