"""sumq.py: do the mean rows sum to zero (nothing leaks between cells)? Said unknown by unknown; `where`: the cell pairs that carry the unknowns with the largest sums."""
import sys, json, os, numpy as np
from base import CASE, build
from geom import gauss01
from mesh import Disc
from more import make_graph
os.makedirs('out', exist_ok=True); SEED = 92686224479
for nm in sys.argv[1:]:
    k = int(nm[1:]); q = np.random.default_rng([SEED, 5000 + k]); c = dict(CASE, kind='hel', rf=(.97, .9)[k % 2], tz=(.03, .1)[(k // 2) % 2], h0=.25, beta=1., seed=int(q.integers(1000, 2**31)), **(dict(L=1, sr=.125, sf=.25, sc=.25) if (k // 4) % 2 == 0 else dict(L=2, sr=.0625, sf=.125, sc=.125)))
    geo, m = build(c); geo.vr = (gauss01(c['nq'] + 2), gauss01(c['nq'])); dc = Disc(m, True); dc.assemble(); import loop, levels
    sv = levels.Solver(dc, lambda *z: None); B = loop.Sys(sv).B.tocsr(); GR = make_graph(dc, B); r = B[GR.r0]; s = np.abs(r.T @ GR.one) ; t = abs(r).T @ GR.one; e = s / np.where(t > 0, t, 1); own = GR.own; i = np.argsort(-e)[:6]; C = r.tocsc()
    G = dc.G[GR.r0].T @ GR.one / (np.abs(dc.G[GR.r0]).T @ GR.one)
    a = [(int(j), float(e[j]), [(str(dc.cells[p]), float(dc.vol[p] / m.hk(dc.cells[p][0])**3)) for p in C[:, j].indices]) for j in i]
    out = dict(case=nm, worst=float(e.max()), over=int((e > 1e-11).sum()), own_over=int((e[own] > 1e-11).sum()), G=float(np.abs(G).max()), two_bits=int(dc.twobit), where=a); json.dump(out, open('out/sum_%s.json' % nm, 'w')); print(json.dumps(out)[:900], flush=True)
