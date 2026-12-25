"""loads2.py CFG POSE L OUT: loads other than the six motions. Second code, solver files unchanged. A field X is chosen, the loads made from it
(F = K X + B'q, G = pj B X), so the answer is known exactly: 'rough' = independent random numbers on every unknown, each over the root of its diagonal;
'fine' = a random combination of the finest level's own patch functions; 'six' = the code's own loads (reference: the loop's best iterate)."""
import json, sys, time
import numpy as np
from disc import Disc
from levels import Solver
from loop import Sys
import rigs2
from fine2 import run_loop

nr = np.linalg.norm
cfg, p, L, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
t0 = time.time()
dc = Disc(rigs2.make(cfg, p, L))
dc.assemble()
sv = Solver(dc, lambda *a: None)
S = Sys(sv)
l, B, pj = S.l, S.B, S.pj
levs = sorted({c[0] for c in l.cells})
lev = np.repeat([c[0] for c in l.cells], np.diff(l.off))
bylev = lambda V: np.array([nr(V[lev == k], axis=0) for k in levs])
rng = np.random.default_rng(11)
res = dict(cfg=cfg, pose=p, L=L, unknowns=int(l.n), kinds={})
for kind in ('six', 'rough', 'fine'):
    if kind == 'six':
        F, G, X = dc.F, dc.G, None
    else:
        if kind == 'rough':
            X = rng.standard_normal((l.n, 6)) / np.sqrt(dc.diag)[:, None]
        else:
            X = np.zeros((l.n, 6))
            for C, Y, _ in sv.patch[0]:
                X[C] += Y @ rng.standard_normal((Y.shape[1], 6))
        q = pj(rng.standard_normal((B.shape[0], 6)))
        F = l.Dty(l.Dx(X)) + S.BT @ q * (nr(l.Dty(l.Dx(X))) / nr(S.BT @ q))
        G = pj(B @ X)
    keep = []

    def hook(k, U, DU, rr, p_, w, sc, rows, Z, DZ):
        keep.append(U.copy())
        return dict(whole=w, scaled=sc, rows=rows, own=bylev(DU), mz=bylev(DZ))
    H, end = run_loop(S, F, G, 45, 1e-12, 0, hook)
    if X is None:
        X = keep[int(np.argmin([x['whole'] for x in H]))]
    DX = l.Dx(X)
    own, tot = bylev(DX), nr(DX, axis=0)
    err = [(bylev(l.Dx(U - X)) / np.maximum(own, 1e-300)).max(1).tolist() for U in keep]
    errw = [float((nr(l.Dx(U - X), axis=0) / tot).max()) for U in keep]
    first = lambda v, tol: next((k for k, x in enumerate(v) if x < tol), None)
    wh = [x['whole'] for x in H]
    k8 = first(wh, 1e-8)
    res['kinds'][kind] = dict(whole8=k8, true6=first([max(e) for e in err], 1e-6), true8=first([max(e) for e in err], 1e-8), whole_true6=first(errw, 1e-6), whole_true8=first(errw, 1e-8),
                              floor=min(wh), rows_worst=max(x['rows'] for x in H), share=((own**2) / (tot**2)).max(1).tolist(),
                              at_stop=dict(field=errw[k8], by_level=err[k8]) if k8 is not None else None, start_energy=errw[0], err_by_level_at=dict((str(k), err[k]) for k in (10, 15, 20, 30, len(err) - 1) if k < len(err)), whole_at=dict((str(k), wh[k]) for k in (10, 15, 20, 30, len(wh) - 1) if k < len(wh)), rows=[x['rows'] for x in H][-1],
                              m_over_true=[float(max((x['mz'] / x['own']).max(1)) / max(e)) for x, e in zip(H, err) if 1e-9 < max(e) < 1e-2])
    del keep
    json.dump(res, open(out, 'w'))
    print(cfg, p, L, kind, res['kinds'][kind]['whole8'], res['kinds'][kind]['true6'], res['kinds'][kind]['true8'], '%.1e' % res['kinds'][kind]['floor'], round(time.time() - t0), flush=True)
