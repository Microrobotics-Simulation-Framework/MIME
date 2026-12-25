"""lp.py: one block loop for every solver form, and the reads of the drag at its iterates. o gives D, Dt, cycle, tree, treeT; d gives F, G, D0, B, Bt, pj."""
import numpy as np, scipy.linalg as sla
nr = np.linalg.norm; RA = 100.
class Data:
    def __init__(s, F, G, D0, B, Bt, pj): s.F, s.G, s.D0, s.B, s.Bt, s.pj = F, G, D0, B, Bt, pj; s.f = F + RA * (Bt @ G); s.nf = np.sqrt((s.f**2).sum(0) + (G**2).sum(0)); s.ng = nr(G, axis=0)
def loop(o, d, limit=45, stop=1e-10, past=0, keep=None):
    U = o.tree(d.G); U = U + o.tree(d.G - d.pj(d.B @ U)); H = []; Q = None; end = None
    for k in range(limit + 1):
        V = o.D(U); c = d.F.T @ U; E = d.D0 - c - c.T + V.T @ V; rr = d.F - o.Dt(V); p = d.pj(o.treeT(rr)); rr = rr - d.Bt @ p; m = d.pj(d.B @ U) - d.G; q = d.f - o.Dt(V) - RA * (d.Bt @ (d.B @ U)) - d.Bt @ d.pj(p)
        w = float((np.sqrt((q**2).sum(0) + (m**2).sum(0)) / d.nf).max()); H.append(dict(whole=w, rows=float((nr(m, axis=0) / d.ng).max()), E=(E + E.T) / 2, asym=float(nr(E - E.T) / 2 / nr(E))))
        if keep: keep(k, U, p, m, E, w)
        if w < stop and end is None: end = k
        if k == limit or not np.isfinite(w) or (end is not None and k >= end + past): break
        Z = o.cycle(rr); W = o.D(Z)
        if Q is not None:
            for _ in range(2): a = DQ.T @ W; Z = Z - Q @ a; W = W - DQ @ a
        t = nr(W, axis=0); DQ, r = np.linalg.qr(W / t); Q = sla.solve_triangular(r, (Z / t).T, trans='T').T; U = U + Q @ (Q.T @ rr)
    f = lambda t: next((i for i, x in enumerate(H) if x['whole'] < t), None); return dict(count8=f(1e-8), count10=f(1e-10), floor=min(x['whole'] for x in H), whole=[x['whole'] for x in H], rows=[x['rows'] for x in H]), H
def reads(o, d, T, limit=45):
    """at every step: the old read E, with the loop's own multiplier term (new), the term turned, and the plain read at the iterate with its rows repaired by one and by two tree passes; each against the reference"""
    out = []
    def keep(k, U, p, m, E, w):
        t = p.T @ m; t = t + t.T; rl = lambda X: float((nr(np.asarray(T.rows(X), float), axis=0) / d.ng).max()); r = dict(k=k, whole=w, rows=rl(U), old=T.ends(E), new=T.ends(E + t), turned=T.ends(E - t), term=float(nr(t) / T.size), asym=float(nr((E + t) - (E + t).T) / 2 / T.size), asym_old=float(nr(E - E.T) / 2 / T.size))
        V, mm = U, m
        for i in (1, 2):
            V = V - o.tree(mm); mm = d.pj(d.B @ V) - d.G; X = o.D(V); c = d.F.T @ V; e = d.D0 - c - c.T + X.T @ X; r['rep%d' % i] = T.ends(e); r['rows%d' % i] = rl(V)
            if min(r['rep%d' % i][0], 0) < -2e-14: r['rep%d_exact' % i] = T.ends(T.E(V)); x = 2 * np.asarray(T.P, float).T @ mm; r['slack%d' % i] = float(nr(x) / T.size)
        for q, X in (('old', None), ('new', t)):
            if r[q][0] < -2e-14: e = T.E(U); r[q + '_exact'] = T.ends(e if X is None else e + t)
        out.append(r)
    R, H = loop(o, d, limit, past=3, keep=keep); return R, H, out
