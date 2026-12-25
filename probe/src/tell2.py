"""tell2.py POSE L OUT SHIFT [SHIFT ...]: a line of lattice origins (pose at gap 0.03, origin shifted by SHIFT cells along a fixed direction). Second code, solver files unchanged.
For each: the rows left after ONE step and the floor they predict (rows over the load's size, column by column), the floor found, the leaf that holds the rows,
then the rows repaired by the code's own tree (once, twice), the loop started again from the repaired field, and the drag reads at each."""
import json, sys, time
import numpy as np
from disc import Disc
from levels import Solver
from loop import Sys
import rigs2

nr = np.linalg.norm


def loop(S, F, G, U, limit, stop=1e-11):
    """loop.block_cg's block branch from a given start, no early ending; returns the fields of step 1 and of the end"""
    sv, l = S.sv, S.l
    Q = DQ = None
    H, U1 = [], None
    for k in range(limit + 1):
        DU = l.Dx(U)
        KU = l.Dty(DU)
        rr = F - KU
        p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        H.append(dict(whole=w, scaled=sc, rows=rows))
        if k == 1:
            U1 = U
        if w < stop or k == limit or not np.isfinite(w):
            break
        Z = sv.cycle(rr)
        DZ = l.Dx(Z)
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
    return U, p, H, U1


def one(p, L, t):
    t0 = time.time()
    dc = Disc(rigs2.shifted(p, L, t))
    dc.assemble()
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
    l, F, G, B, pj, D0 = S.l, dc.F, dc.G, S.B, S.pj, dc.D0
    S.norms(F, G)
    shares = np.array([x.vol / x.h**3 for x in dc.leaves])
    lev = np.array([c[0] for c in l.cells])
    sym = lambda A: 0.5 * (A + A.T)
    drag = lambda U: D0 + sym(-2 * F.T @ U + (lambda V: V.T @ V)(l.Dx(U)))
    rowsof = lambda U: pj(B @ U) - G
    U0 = sv.start(G)
    U, pm, H, U1 = loop(S, F, G, U0, 40)
    m1, m = rowsof(U1), rowsof(U)
    from loop import RAUG
    fl = lambda V, mm: float((np.sqrt(((RAUG * (S.BT @ (G - B @ V)))**2).sum(0) + (mm**2).sum(0)) / S.fn).max())   # the code's whole residual with only its row parts
    byleaf = nr(m.reshape(-1, 4, 6), axis=(1, 2))
    j = int(np.argmax(byleaf))
    I = np.array(l.cells[j][1])
    nb = [dc.leafid.get((int(lev[j]), tuple(int(v) for v in I + e))) for e in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    rec = dict(pose=p, L=L, shift=t, unknowns=int(l.n), steps8=next((k for k, x in enumerate(H) if x['whole'] < 1e-8), None), steps_scaled8=next((k for k, x in enumerate(H) if x['scaled'] < 1e-8), None),
               floor=min(x['whole'] for x in H), whole=[x['whole'] for x in H], rows=[x['rows'] for x in H], start_whole=H[0]['whole'],
               start_energy=float((nr(l.Dx(U0 - U), axis=0) / nr(l.Dx(U), axis=0)).max()),
               floor_from_step_1=fl(U1, m1), floor_from_end_rows=fl(U, m), rows_only_from_step_1=float((nr(m1, axis=0) / S.fn).max()),
               smallest_share=float(shares.min()), shares_under_1e6=int((shares < 1e-6).sum()), shares_under_1e9=int((shares < 1e-9).sum()),
               rows_leaf=dict(level=int(lev[j]), I=I.tolist(), share=float(shares[j]), part=float(byleaf[j] / nr(byleaf)), least_neighbour_share=min([float(shares[q]) for q in nb if q is not None] or [1.0])))
    # the rows repaired by the code's own tree, once and twice; the read at each; the loop started again from the repaired field
    En = nr(drag(U), 2)
    V1 = U - sv.tree(m)
    V2 = V1 - sv.tree(rowsof(V1))
    slack = lambda V: float(2 * nr(pm.T @ rowsof(V), 2) / En)                # first-order size of what a read at V can be under by, with the loop's multiplier
    W, pw, HW, _ = loop(S, F, G, V1, 15)
    Dr = drag(W)                                                            # reference: rows met and residual down
    low = lambda V: float(-np.linalg.eigvalsh(drag(V) - Dr).min() / En)      # > 0: the read at V is under the reference
    high = lambda V: float(np.linalg.eigvalsh(drag(V) - Dr).max() / En)
    gn = nr(G, axis=0)
    rr_ = lambda V: float((nr(rowsof(V), axis=0) / gn).max())
    rec['repair'] = dict(rows_end=rr_(U), rows_once=rr_(V1), rows_twice=rr_(V2), slack_end=slack(U), slack_once=slack(V1), slack_twice=slack(V2),
                         under_end=low(U), under_once=low(V1), under_twice=low(V2), over_end=high(U), over_once=high(V1), over_twice=high(V2),
                         again_whole=[x['whole'] for x in HW], again_rows=[x['rows'] for x in HW], again_steps8=next((k for k, x in enumerate(HW) if x['whole'] < 1e-8), None),
                         again_floor=min(x['whole'] for x in HW), reference_rows=rr_(W), reference_slack=slack(W))
    rec['seconds'] = time.time() - t0
    print(p, L, t, 'steps', rec['steps8'], 'floor %.1e from step 1 %.1e' % (rec['floor'], rec['floor_from_step_1']), 'again', rec['repair']['again_steps8'], '%.1e' % rec['repair']['again_floor'],
          'under end/once %.1e %.1e' % (rec['repair']['under_end'], rec['repair']['under_once']), round(rec['seconds']), flush=True)
    return rec


if __name__ == '__main__':
    a = sys.argv
    out = []
    for t in a[4:]:
        try:
            out.append(one(int(a[1]), int(a[2]), float(t)))
        except Exception as e:
            out.append(dict(pose=int(a[1]), L=int(a[2]), shift=float(t), fail=repr(e)[:200]))
            print('fail', t, repr(e)[:200], flush=True)
        json.dump(out, open(a[3], 'w'))
