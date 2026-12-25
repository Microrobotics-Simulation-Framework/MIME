"""plant.py CFG POSE L OUT [h m]: the control 'one stored block off by 1e-6', cycles in long doubles, read column by column in the energy norm:
three residuals (white, scaled white, projected K z), 24 blocks. The untouched difference of the two codes stands beside it."""
import json, sys, time
import numpy as np
import levels, slots
import pair
from disc import Disc
from slots import Slots, Plain
from run import write


def main(cfg, p, L, out, h=1.0, m=3.0):
    t0 = time.time()
    dc = Disc(pair.make(cfg, p, L, h, m))
    dc.assemble()
    sv = levels.Solver(dc, lambda *a: None)
    P = Plain(sv)
    d = Disc(pair.make(cfg, p, L, h, m))
    d.cf.update(dc.cf)
    d.assemble()
    S = Slots(d)
    b = pair.loads(P, dc.diag, 900)[:, [0, 2, 4]].astype(np.longdouble)
    e = lambda z: np.linalg.norm(P.Dx(np.asarray(z, float)), axis=0)
    old = levels.np, slots.np

    def run(f):
        levels.np = slots.np = pair.LongZeros()
        try:
            return f(b)
        finally:
            levels.np, slots.np = old
    x, y = run(sv.cycle), run(S.cycle)
    rec = dict(cfg=cfg, pose=p, L=L, codes_differ=(e(x - y) / e(x)).tolist(), planted=[])
    # the untouched code against itself, its input changed by one rounding of a long double
    z = run(lambda q: S.cycle(q * (1 + 1.1e-19 * np.random.default_rng(1).standard_normal(q.shape).astype(np.longdouble))))
    rec['own_floor'] = (e(y - z) / e(y)).tolist()
    r = np.random.default_rng(6)
    seen = [c for i, v in enumerate(S.lv) for c in v.T.tolist()]
    n = np.bincount(seen, minlength=len(S.roots))
    tr = [m_[3] for v in S.lv for m_ in v.M if m_[4] is not None]
    pt = [q[2].a for v in S.lv for q in v.patches]
    for kind, arrs in (('root', [S.roots[c].a for c in r.permutation(np.nonzero(n > 1)[0])[:8]]), ('patch', [pt[i] for i in r.permutation(len(pt))[:8]]), ('transfer', [tr[i] for i in r.permutation(len(tr))[:8]])):
        for a in arrs:
            keep = a.copy()
            a *= 1 + 1e-6
            w = run(S.cycle)
            a[...] = keep
            rec['planted'].append([kind] + (e(w - y) / e(y)).tolist())
    f = np.array([q[1:] for q in rec['planted']])
    k = np.array(rec['own_floor'])
    rec['seen_over_ten_floors'] = [int(((f > 10 * k).any(1)).sum()), len(f)]
    rec['seen_over_1e-12'] = [int(((f > 1e-12).any(1)).sum()), len(f)]
    print(cfg, p, L, 'codes', rec['codes_differ'], 'floor', rec['own_floor'], 'planted least of the best column', f.max(1).min(), rec['seen_over_ten_floors'], rec['seen_over_1e-12'], round(time.time() - t0))
    write(rec, out)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), a[4], *map(float, a[5:7]))
