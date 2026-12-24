"""energy.py CFG POSE L OUT: is the step count flat in the energy too? The unchanged loop's error against its own end, per leaf level, each over that level's own energy;
and the same with one level's visits left out (the control)."""
import json, resource, sys, time
import numpy as np
from disc import Disc
from levels import Solver
from loop import Sys
from mult import loop_all
from rigs import make, gap_of
from run import write

nr = np.linalg.norm


def main(cfg, p, L, out):
    t0 = time.time()
    dc = Disc(make(cfg, p, L))
    dc.assemble()
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
    l = S.l
    lev = np.repeat([c[0] for c in l.cells], np.diff(l.off))
    H, end = loop_all(S, dc.F, dc.G, limit=45, stop=1e-10, past=12)
    Ue = min(H, key=lambda x: x['whole'])['U']                    # the reference: the iterate of the least whole residual
    De = l.Dx(Ue)
    own = np.array([nr(De[lev == k], axis=0) for k in range(L + 1)])

    def err(H):
        out = []
        for x in H:
            d = l.Dx(x['U'] - Ue)
            out.append([float((nr(d, axis=0) / nr(De, axis=0)).max())] + [float((nr(d[lev == k], axis=0) / own[k]).max()) for k in range(L + 1)])
        return out

    def first(e, tol):
        e = np.array(e)
        return [next((int(k) for k in range(len(e)) if e[k, j] < tol), None) for j in range(e.shape[1])]
    e = err(H)
    rec = dict(cfg=cfg, pose=p, L=L, gap=gap_of(cfg, L), stop=end, whole=[x['whole'] for x in H], energy=e, steps=dict((t, first(e, float(t))) for t in ('1e-4', '1e-6')),
               energy_share_by_level=(own**2 / (own**2).sum(0)).max(1).tolist(), reference_whole=min(x['whole'] for x in H), left_out={})
    for i in sorted({0, L - 1}):
        keep, sv.patch[i] = sv.patch[i], []
        X, _ = loop_all(S, dc.F, dc.G, limit=45, stop=1e-10)
        sv.patch[i] = keep
        ex = err(X)
        rec['left_out'][str(sv.lv[i].K)] = dict(steps=dict((t, first(ex, float(t))) for t in ('1e-4', '1e-6')), last=ex[-1], whole8=next((k for k, x in enumerate(X) if x['whole'] < 1e-8), None))
    rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write(rec, out)
    print(cfg, p, L, 'stop', end, rec['steps'], {k: v['steps'] for k, v in rec['left_out'].items()}, round(rec['seconds']), rec['peak_bytes'] / 2**30, flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), a[4])
