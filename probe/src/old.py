"""The unchanged solver (disc.py, levels.py) with the graph map (graph.py), behind the names the block loop asks for."""
import gc
import numpy as np
import scipy.linalg as sla
from disc import Disc
from graph import Graph
from levels import Solver
import lp


class Old:
    def __init__(s, rig, hook=lambda name: None):
        dc = Disc(rig)
        dc.assemble()
        hook('leaves')
        sv = s.sv = Solver(dc, lambda *a: None)
        hook('levels')
        l = sv.lv[0]
        s.B = l.G
        s.g = Graph(dc, s.B)
        s.B, s.BT = s.g.B, s.g.BT
        s.n, s.F, s.G, s.D0, s.one, s.pj, s.diag = dc.n, dc.F, dc.G, dc.D0, dc.one, dc.pj, dc.diag
        s.Dx, s.Dty, s.cycle, s.T, s.start, s.read = l.Dx, l.Dty, sv.cycle, s.g.T, s.g.start, s.g.read
        sv.Tt, sv.R, sv.T0 = None, None, None                       # the tree map is not used with the graph's
        s.pj = lambda p, one=s.one: p - np.multiply.outer(one, one @ p)
        sv.dc = None
        s.data = lp.Data(s.F, s.G, s.D0, s.B, s.BT, s.pj)
        del dc
        gc.collect()
        hook('graph')


def loop(o, limit=45, stop=1e-10, RA=100.0):
    """lp.loop, line for line, with the graph's start and read, and each correction put back: z <- z - T(B z)."""
    d, nr = o.data, np.linalg.norm
    U, H, Q = o.start(d.G), [], None
    for k in range(limit + 1):
        V = o.Dx(U)
        c = d.F.T @ U
        E = d.D0 - c - c.T + V.T @ V
        rr = d.F - o.Dty(V)
        p = d.pj(o.read(rr))
        rr = rr - d.Bt @ p
        m = d.pj(d.B @ U) - d.G
        q = d.f - o.Dty(V) - RA * (d.Bt @ (d.B @ U)) - d.Bt @ d.pj(p)
        w = float((np.sqrt((q**2).sum(0) + (m**2).sum(0)) / d.nf).max())
        H.append(dict(whole=w, rows=float((nr(m, axis=0) / d.ng).max()), E=(E + E.T) / 2, asym=float(nr(E - E.T) / 2 / nr(E))))
        if w < stop or k == limit or not np.isfinite(w):
            break
        Z = o.cycle(rr)
        Z = Z - o.T(d.pj(d.B @ Z))
        W = o.Dx(Z)
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ W
                Z = Z - Q @ a
                W = W - DQ @ a
        t = nr(W, axis=0)
        DQ, r = np.linalg.qr(W / t)
        Q = sla.solve_triangular(r, (Z / t).T, trans='T').T
        U = U + Q @ (Q.T @ rr)
    f = lambda t: next((i for i, x in enumerate(H) if x['whole'] < t), None)
    return dict(count8=f(1e-8), count10=f(1e-10), floor=min(x['whole'] for x in H), whole=[x['whole'] for x in H], rows=[x['rows'] for x in H]), H, U
