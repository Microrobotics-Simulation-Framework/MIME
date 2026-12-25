"""python chk3.py POSE GAP OUT [h L m] [variants]: the first rig's sphere in a sphere through the second code's assembly (disc, levels,
loop: unchanged copies), with the cut cells' numbers from: its fixed rule of order 4; its flattened lines at a fixed order n
(faces 2n, nothing raised, turned or halved); and the same lines whose weights are multiplied by a linear factor so that every
piece carries the volume and first moments that the one-body boundary (c3) defines."""
import csv, json, sys, time
import numpy as np
from geom import Rig, Body, Ellipsoid
from disc import Disc
from levels import Solver
from loop import Sys, block_cg, count, direct
from c3 import Cell


class RigF(Rig):
    def __init__(self, *a, n=6, fit=False, **k):
        super().__init__(*a, orders=(n, n), **k)
        self.nfix, self.fit, self.fst = n, fit, []

    def ball(self, c, R, x0, h):
        """volume and first moments (about x0) of the cell's part inside a ball, from the one-body boundary."""
        q = Cell(c - x0, R, -1, h=h, d=8).numbers()
        if q is None or q['narc'] == 0:
            return (h**3, np.full(3, h**4 / 2)) if ((x0 + h / 2 - c)**2).sum() < R * R else (0.0, np.zeros(3))
        return q['V'], np.array(q['mom']) + np.array(q['lo']) * q['V']

    def cut_cell(self, x0, h, depth=0):
        idx = self.near(x0, x0 + h)
        if idx is None or not idx:
            return super().cut_cell(x0, h, depth)
        self.stat['cut'] += 1
        cut = self.cut_box(x0, h, self.axis(x0, h, idx)[0], self.nfix, idx)
        P, W = cut[0], cut[1]
        if self.fit and len(W) and W.sum() > 0:
            Vc, mc = self.ball(self.cavity.c, self.cavity.r[0], x0, h)
            Vb, mb = self.ball(self.parts[0].c, self.parts[0].r[0], x0, h)
            ph = np.concatenate([np.ones((len(P), 1)), (P - x0) / h], 1)
            G = (ph * W[:, None]).T @ ph
            try:
                f = ph @ np.linalg.solve(G, np.concatenate([[Vc - Vb], (mc - mb) / h]))
                self.fst.append((float(np.abs(f - 1).max()), float(f.min()), float(W.sum() / h**3)))
                cut = (P, W * f) + tuple(cut[2:])
            except np.linalg.LinAlgError:
                self.fst.append((np.nan, np.nan, float(W.sum() / h**3)))
        return cut

    def face_quad(self, x0, s, d, depth=0):
        key = (d, s) + tuple(np.round((x0 - self.org) / self.h * 2**(self.L + 14)).astype(np.int64).tolist())
        if key in self.faces:
            return self.faces[key]
        hi = x0 + s
        hi[d] = x0[d]
        idx = self.near(x0, hi)
        if idx is None:
            out = [(np.zeros((0, 3)), np.zeros(0))] * (1 + self.nb)
        elif not idx:
            out = self.face_rule(x0, s, d, 8, [len(self.parts)], flat=True)
        else:
            out = self.face_rule(x0, s, d, 2 * self.nfix, idx)
        self.faces[key] = out
        return out


def first(p, gap, h, L, m, cls=Rig, **k):
    row = list(csv.DictReader(open('poses.csv')))[p]
    off, d = (np.array([float(row[q + c]) for c in 'xyz']) for q in ('off_', 'd_'))
    ecc = {0.03: 3.97, 0.01: 3.99, 0.1: 3.9}[gap]
    b = Body([Ellipsoid(off + ecc * d, 3.0)], length=3.0)
    return cls([b], Ellipsoid(off, 7.0), off + (ecc + 3 + (4 - ecc) / 2) * d, h, L, m, **k)


def solve(r):
    t = time.time()
    dc = Disc(r)
    dc.assemble()
    S = Sys(Solver(dc, lambda *a: None))
    U, p, H = block_cg(S, dc.F, dc.G)
    Ud, pd, info = direct(S, dc.F, dc.G, lambda *a: None)
    DU, x = S.l.Dx(Ud), dc.F.T @ Ud
    E = dc.D0 - x - x.T + DU.T @ DU
    out = dict(unknowns=dc.n, pieces=len(dc.leaves), steps=count(H, 'whole'), drag=E.tolist(), residual=info['residual'], closure=dc.closure,
               volume=sum(l.vol for l in dc.leaves), seconds=time.time() - t)
    fs = np.array(getattr(r, 'fst', []))
    if len(fs):
        ok = ~np.isnan(fs[:, 0])
        out['fit'] = dict(cells=int(len(fs)), failed=int((~ok).sum()), worst=float(fs[ok, 0].max()), median=float(np.median(fs[ok, 0])),
                          least=float(fs[ok, 1].min()), over_1e_6=int((fs[ok, 0] > 1e-6).sum()), worst_big=float(fs[ok & (fs[:, 2] > 1e-3), 0].max()))
    return out


VAR = {'order4': (Rig, dict(order=4)), 'B6': (RigF, dict(n=6)), 'B6fit': (RigF, dict(n=6, fit=True)),
       'B10': (RigF, dict(n=10)), 'B10fit': (RigF, dict(n=10, fit=True)), 'B8': (RigF, dict(n=8)), 'B8fit': (RigF, dict(n=8, fit=True))}

if __name__ == '__main__':
    a = sys.argv
    q = (float(a[4]), int(a[5]), float(a[6])) if len(a) > 4 else (1.0, 3, 3.0)
    names = a[7].split(',') if len(a) > 7 else ['order4', 'B6', 'B6fit', 'B10', 'B10fit']
    out = {}
    for o in names:
        cls, k = VAR[o]
        out[o] = R = solve(first(int(a[1]), float(a[2]), *q, cls=cls, **k))
        print(o, {k: v for k, v in R.items() if k != 'drag'}, flush=True)
        json.dump(out, open(a[3], 'w'), default=float)
    A = np.array(out[names[-1]]['drag'])
    for k in names[:-1]:
        print(k, 'against', names[-1], np.linalg.norm(A - np.array(out[k]['drag'])) / np.linalg.norm(A))
