"""python runo.py OX OY OZ DX DY DZ ECC h L m OUT [r list] | python runo.py POSE ECC h L m OUT [r list]: every solver on one case"""
import json
import sys
import time
import numpy as np
from geom import Rig, pose
from disc import Disc
from levels import Solver
from loop import Sys, direct
import others as o


def main(off, d, ecc, h, L, m, out, rs):
    t0 = time.time()
    dc = Disc(Rig(off, d, ecc, h, L, m))
    dc.assemble()
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
    F, G, D0 = dc.F, dc.G, dc.D0
    S.norms(F, G)
    Ud, pd, info = direct(S, F, G)
    E = D0 - F.T @ Ud - Ud.T @ F + S.l.Dx(Ud).T @ S.l.Dx(Ud)
    q = pd.T @ (dc.pj(S.B @ Ud) - G)
    Ds = 0.5 * (E + E.T) + q + q.T
    Rd = D0 - F.T @ Ud - G.T @ pd
    rec = dict(off=list(map(float, off)), d=list(map(float, d)), ecc=ecc, h=h, L=L, m=m, n=dc.n, rows=len(G), direct=info, reference_reads_differ=float(np.linalg.norm(Rd - Ds) / np.linalg.norm(Ds)),
               reference_rows=float((np.linalg.norm(dc.pj(S.B @ Ud) - G, axis=0) / np.linalg.norm(G, axis=0)).max()), keys=o.KEYS, runs={}, cost={}, cut={})
    vec = 8 * 6 * (dc.n + len(G))
    b = sv.bytes()
    nk = sum(Y.size for p in sv.patch for _, Y, _ in p)

    def put(tag, hist, t, **k):
        rec['runs'][tag] = dict(o.summary(hist), hist=hist, seconds=time.time() - t, **k)
        print('[%5.0f]' % (time.time() - t0), '%-16s' % tag, {a: (x if not isinstance(x, float) else '%.1e' % x) for a, x in o.summary(hist).items()}, k, flush=True)
        json.dump(rec, open(out, 'w'), indent=0, default=lambda o: o.item())
    for bl in (True, False):
        t = time.time()
        put('in rows, block' if bl else 'in rows, single', o.inrows(sv, F, G, D0, Ud, Ds, bl, 60), t)
    rec['cost']['in rows'] = dict(patch=8 * nk, bytes=b, sweeps=sum((4 if i < len(sv.lv) - 1 else 2) * sum(Y.size for _, Y, _ in p) + (4 * sum(len(l.D[c]) * len(lc) for _, _, q in p for c, lc, _ in q) if i < len(sv.lv) - 1 else 0)
                                                                          for i, (l, p) in enumerate(zip(sv.lv, sv.patch))), leaf_roots=sum(d.size for d in sv.lv[0].D), all_roots=sum(d.size for l in sv.lv for d in l.D), P=sum(p.nnz for p in sv.P), rows=S.B.nnz)
    for r in rs:
        A = o.AL(sv, r)
        rec['cut'][str(r)] = A.cut
        rec['cost']['r %g' % r] = dict(sym=A.cost(), half=A.cost(False), vector_block=vec)
        for tag, f, k in (('minres', o.minres, {}), ('gmres', o.gmres, {}), ('gmres, one sweep', o.gmres, dict(post=False)), ('multiplier cg', o.alcg, {})):
            if r == 0 and tag == 'multiplier cg':
                continue
            see, t = o.Seen(S, D0, Ud, Ds), time.time()
            try:
                _, _, i = f(S, A, F, G, see, 240 if tag in ('minres', 'multiplier cg') else 120, **k)
            except Exception as e:
                i = dict(failed=type(e).__name__ + ' ' + str(e)[:80])
            put('%s, r %g' % (tag, r), see.h, t, **i)
    rec['seconds'] = time.time() - t0
    json.dump(rec, open(out, 'w'), indent=0, default=lambda o: o.item())


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) <= 7:
        off, d = pose(int(a[0]))
        a = a[1:]
    else:
        off, d = [float(x) for x in a[:3]], [float(x) for x in a[3:6]]
        a = a[6:]
    main(off, d, float(a[0]), float(a[1]), int(a[2]), float(a[3]), a[4], [float(x) for x in (a[5] if len(a) > 5 else '0,1e2,1e4').split(',')])
