"""loss.py CFG POSE L OUT [h m]: patch by patch in the first cycle, the rows lost by the correction: by what is stored (applied in long doubles) and by applying it in doubles,
for the dense patches, the factor made in doubles and the factor made in long doubles."""
import sys, time
import numpy as np
import levels, pair
from disc import Disc
from slots import Slots, Plain, FORM
from run import write

KINDS = ('full', 'echelon', 'long')


class Probe:
    def __init__(s, S, C, cs, Y, log, tag):
        s.f = {k: FORM[k](Y) for k in KINDS}
        s.G = np.concatenate([np.concatenate([np.zeros((len(ri), len(C)))]) for ri, _, _ in S.rows_of(cs, C)])
        a = 0
        for ri, b, p in S.rows_of(cs, C):
            s.G[a:a + len(ri), p] = b
            a += len(ri)
        s.G = s.G.astype(np.longdouble)
        s.log, s.tag = log, tag

    def factor(s, k):
        return s.f[k].a if k == 'full' else s.f[k].full().T

    def apply(s, r):
        out = {}
        n = lambda x: float(np.sqrt(((s.G @ x)**2).sum()))
        for k in KINDS:
            A = s.factor(k)
            t = A.T @ r
            out[k] = [n(A.astype(np.longdouble) @ t), n(A @ t), n(s.f[k].apply(r))]
        x = s.f['full'].apply(r)
        t = s.factor('long').T @ r
        q = np.abs(s.factor('long')) @ np.abs(t)
        s.log.append(dict(tag=s.tag, n=len(r), loss=out, size=float(np.abs(x).max()), bound=float(1.1e-16 * np.sqrt(((np.abs(s.G).astype(float) @ q)**2).sum()))))
        return x


def main(cfg, p, L, out, h=1.0, m=3.0):
    t0 = time.time()
    dc = Disc(pair.make(cfg, p, L, h, m))
    dc.assemble()
    S = Slots(dc, 'full')
    log = []
    for v in S.lv:
        v.patches = [(C, cs, Probe(S, C, cs, W.a, log, (v.K, i))) for i, (C, cs, W) in enumerate(v.patches)]
    U = S.start(S.G)
    rr = S.F - S.Dty(S.Dx(U))
    rr = rr - S.BTx(S.pj(S.treeT(rr)))
    S.cycle(rr)
    tot = {k: [float(np.sqrt(sum(q['loss'][k][j]**2 for q in log))) for j in range(3)] for k in KINDS}
    print(cfg, p, L, 'patch visits', len(log), 'rows lost in all [stored, applied, form]:', {k: ['%.1e' % x for x in v] for k, v in tot.items()}, 'rounding bound %.1e' % np.sqrt(sum(q['bound']**2 for q in log)), round(time.time() - t0))
    log.sort(key=lambda q: -q['loss']['long'][2])
    for q in log[:12]:
        print('  ', q['tag'], q['n'], 'size %.1e' % q['size'], {k: ['%.1e' % x for x in v] for k, v in q['loss'].items()}, 'bound %.1e' % q['bound'])
    write(dict(total=tot, worst=log[:100]), out)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), a[4], *map(float, a[5:7]))
