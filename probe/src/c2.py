"""c2.py OUT CASE [CASE ...]: the second code on the scenes of rigs.py."""
import sys, json, time, resource, numpy as np
import rigs
from geom import Rig
from disc import Disc
from levels import Solver
from loop import Sys, block_cg, count, direct


def one(case, steps=60):
    t0 = time.time()
    g = rigs.scene(**rigs.parse(case))
    r = Rig(g)
    dc = Disc(r)
    vol = sum(l.vol for l in dc.leaves)
    pm = min(l.vol / l.h**3 for l in dc.leaves)
    dc.assemble()
    res = dict(case=case, code=2, n=dc.n, leaves=len(dc.leaves), by_level=[sum(l.k == k for l in dc.leaves) for k in range(r.L + 1)], laid=g['laid'], volume=vol, piece_min=pm, t_asm=time.time() - t0)
    quiet = lambda *a: None
    sv = Solver(dc, quiet)
    S = Sys(sv)
    U, p, H = block_cg(S, dc.F, dc.G, limit=steps, stop=1e-11)
    w = [x['whole'] for x in H]
    b = int(np.argmin(w))
    E = dc.D0 + H[b]['E']
    res.update(steps=count(H, 'whole'), steps_scaled=count(H, 'scaled'), floor=w[b], rows_left=H[-1]['rows'], hist=w, D=(0.5 * (E + E.T)).tolist(), bytes=int(sv.bytes()['total']))
    if w[b] > 1e-8 and res['n'] < 30000:                    # a direct solve needs over 16 GiB beyond that
        try:
            U, p, info = direct(S, dc.F, dc.G, quiet)
            DU, x = S.l.Dx(U), dc.F.T @ U
            E = dc.D0 - x - x.T + DU.T @ DU
            res.update(D_loop=res['D'], D=(0.5 * (E + E.T)).tolist(), direct=info)
        except BaseException as e:
            res['direct_fail'] = [type(e).__name__, str(e)[:160]]
    res.update(seconds=time.time() - t0, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    return res


if __name__ == '__main__':
    out, R = sys.argv[1], []
    for c in sys.argv[2:]:
        try:
            r = one(c)
        except BaseException as e:
            import traceback
            r = dict(case=c, code=2, fail=[type(e).__name__, str(e)[:200], traceback.format_exc()[-600:]])
        R.append(r)
        json.dump(R, open(out, 'w'), default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        print(c, {k: r.get(k) for k in ('n', 'leaves', 'laid', 'steps', 'floor', 'seconds', 'peak', 'fail')}, r['D'][2][2] if 'D' in r else None, flush=True)
