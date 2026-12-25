"""mult.py CASE OUT [h L m]: the energy read with the multiplier term, the loop's own multiplier, beside the unchanged read, at every step, against a reference
refined with double-double residuals (ref.py, corr.py, dd.py). Numbers only. The iterates are the unchanged loop's."""
import json, resource, sys, time
import numpy as np
import scipy.sparse as sp
import corr
import ref
from dd import DD, tm
from disc import Disc
from geom import Rig
from levels import Solver
from loop import Sys, count
from rigs import held, known
from run import write

nr = np.linalg.norm
sy = lambda A: 0.5 * (A + A.T)
ends = lambda A: [float(x) for x in np.linalg.eigvalsh(sy(A))[[0, -1]]]


def rig_of(c, a):
    if c[0] in 'qg' and c[1:].isdigit():                           # held-out poses: q gap 0.03, g gap 0.01
        off, d = held()
        return Rig(off[int(c[1:])], d[int(c[1:])], 3.97 if c[0] == 'q' else 3.99, *a)
    r = known(c)
    return Rig(r.off, r.d, r.ecc, *a) if a else r


def loop_all(S, F, G, limit=45, stop=1e-10, past=5):
    """depth.cg45 (the unchanged block loop, no early ending), keeping U and p of every step; `past` more steps after the stop."""
    sv = S.sv
    S.norms(F, G)
    U = sv.start(G)
    Q = DQ = None
    H, end = [], None
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        E = -F.T @ U
        E = E + E.T + DU.T @ DU
        H.append(dict(whole=w, scaled=sc, rows=rows, E=E, U=U.copy(), p=p.copy()))
        if w < stop and end is None:
            end = k
        if (end is not None and k >= end + past) or k == limit or not np.isfinite(w):
            break
        Z = sv.cycle(rr)
        DZ = S.l.Dx(Z)
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z = Z - Q @ a
                DZ = DZ - DQ @ a
        s = nr(DZ, axis=0)
        q, r = np.linalg.qr(DZ / s)
        Q = np.linalg.solve(r.T, (Z / s).T).T
        DQ = q
        U = U + Q @ (Q.T @ rr)
    return H, end


def main(case, out, *a):
    t0 = time.time()
    rec = dict(case=case)
    log = lambda *q: print(*q, '%.0f s' % (time.time() - t0), flush=True)
    dc = Disc(rig_of(case, a))
    dc.assemble()
    sv = Solver(dc, lambda *q: None)
    S = Sys(sv)
    l, F, G, D0 = S.l, dc.F, dc.G, dc.D0
    i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)])
    j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)])
    D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n))
    D.eliminate_zeros()
    log('system', dc.n)
    C = corr.Corr(D, S.B, l)
    Y = ref.System(D, S.B, F, G, D0, dc.one)
    Us, Ps, h = Y.refine(C, 25)
    C.free()
    del C
    Er = Y.E(Us)
    n = float(nr(Er.f()))
    Pr = Ps.f()
    rec['reference'] = dict(size=n, D=Er.f().tolist(), ru=h[-1]['ru'], rp=h[-1]['rp'], last_change=h[-1]['dE'], rounds=len(h) - 1)
    log('reference', {k: rec['reference'][k] for k in ('ru', 'rp', 'last_change', 'rounds')})
    H, end = loop_all(S, F, G)
    un = lambda A: max(0.0, -ends(A)[0] / n)
    ov = lambda A: max(0.0, ends(A)[1] / n)
    T = []
    gn = nr(G, axis=0)
    for k, x in enumerate(H):
        U, p = x['U'], x['p']
        m = S.pj(S.B @ U) - G                                       # the rows left, as the loop has them
        t = p.T @ m
        t = t + t.T
        old = D0 + x['E']
        new = old + t                                              # THE CHANGE: one line
        xm = sv.tree(m)                                            # record only: the tree's field for the rows left
        dx = l.Dx(xm)
        lift = dx.T @ dx
        base = lambda E: (DD(E) - Er).f()
        mx = Y.rows(U)
        tx = tm(p, mx)
        Ex = Y.E(U)
        newx = ((Ex + (tx + tx.T)) - Er).f()
        t2 = tm(Pr, mx)
        T.append(dict(step=k, whole=x['whole'], scaled=x['scaled'], rows=x['rows'], old_under=un(base(old)), new_under=un(base(new)), turned_under=un(base(old - t)),
                      old_over=ov(base(old)), new_over=ov(base(new)), new_exact_under=un(newx), old_exact_under=un((Ex - Er).f()),
                      reference_multiplier_under=un(((Ex + (t2 + t2.T)) - Er).f()), with_lift_under=un(base(new + lift)), lift=float(nr(lift)) / n,
                      term=float(nr(t)) / n, asym=float(nr(new - new.T)) / 2 / n, asym_old=float(nr(old - old.T)) / 2 / n,
                      multiplier_error=float((nr(p - Pr, axis=0) / nr(Pr, axis=0)).max())))
    w = [x['whole'] for x in H]
    rec.update(stop=end, steps8=next((k for k, v in enumerate(w) if v < 1e-8), None), steps=T, unknowns=dc.n)
    rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write(rec, out)
    g = lambda q, s=T: max(x[q] for x in s)
    log(case, 'stop', end, 'rows', '%.1e' % g('rows'), 'under old %.1e new %.1e new exact %.1e turned %.1e refmult %.1e lifted %.1e asym %.1e' % tuple(g(q) for q in ('old_under', 'new_under', 'new_exact_under', 'turned_under', 'reference_multiplier_under', 'with_lift_under', 'asym')), rec['peak_bytes'] / 2**30)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], *([float(a[3]), int(a[4]), float(a[5])] if len(a) > 5 else []))
