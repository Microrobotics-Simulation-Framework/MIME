"""python repair.py NAME OUT [h L m]: the double loop with the rows restored in different places."""
import json, sys, time
import numpy as np
from case import rig
from disc import Disc
from levels import Solver
from loop import Sys, count, direct
import single as sp4


def loop(S, W, cyc, after=None, limit=45, stop=1e-10):
    """block CG as in single.loop; after(U) changes the iterate at the end of each step."""
    F, sv = W.dc.F, S.sv
    U = sv.start(W.dc.G)
    Q = DQ = None
    H = []
    for k in range(limit + 1):
        rr = F - S.K(U)
        p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        H.append(W(U, p))
        if H[-1]['whole'] < stop or k == limit:
            break
        Z = cyc(rr)
        BZ = S.pj(S.B @ Z)
        H[-1]['rows_of_correction'] = float((np.linalg.norm(BZ, axis=0) / np.linalg.norm(S.l.Dx(Z), axis=0)).max())
        try:
            Q, DQ, dU = sp4.new_block(Z, S.l.Dx(Z), Q, DQ, rr)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(dU).all():
            break
        U = U + dU
        if after:
            U = after(U)
    return dict(H=H)


def main(name, out, h=1.0, L=3, m=3.0):
    dc = Disc(rig(name, h, L, m))
    dc.assemble()
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
    Ud, pd, info = direct(S, dc.F, dc.G)
    W = sp4.Watch(S, dc, Ud)
    rec = dict(name=name, n=dc.n, direct=dict(info, **W(Ud, pd)), arms={})
    fix = lambda z: z - sv.tree(S.pj(S.B @ z))
    arms = dict(base=(sv.cycle, None), correction=(lambda r: fix(sv.cycle(r)), None), correction_twice=(lambda r: fix(fix(sv.cycle(r))), None),
                iterate=(sv.cycle, lambda U: U + sv.tree(dc.G - S.pj(S.B @ U))),
                both=(lambda r: fix(sv.cycle(r)), lambda U: U + sv.tree(dc.G - S.pj(S.B @ U))))
    for k, (c, a) in arms.items():
        r = loop(S, W, c, a)
        H = r['H']
        r['steps8'] = count(H, 'whole')
        rec['arms'][k] = r
        e = H[-1]
        print('%-17s steps %s run %d | end whole %.1e rows %.1e energy %.1e drag %.1e | least whole %.1e' % (
            k, r['steps8'], len(H) - 1, e['whole'], e['rows'], e['energy'], e['drag'], min(x['whole'] for x in H)), flush=True)
    with open(out, 'w') as f:
        json.dump(rec, f, default=lambda o: o.item())


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], *(float(a[3]), int(a[4]), float(a[5])) if len(a) > 3 else ())
