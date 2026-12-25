"""fcase.py with a recorder of the body's stretch (root of the ratio of its two second moments), and s32=1: shape, rate and law of the solid in single precision. python scase.py OUT key=value ... , ..."""
import sys, json, gzip, numpy as np, fcase, law, sf
f4 = np.float32; B0, I0 = fcase.build, law.Solid.__init__
def single(*a, **k):
    s = a[0]; I0(*a, **k)
    for n in ('X', 'g', 'A', 'Aa', 'ga', 'An', 'G', 'K1', 'lam', 'M1', 'M', 'Pn', 'rho', 'w'): setattr(s, n, getattr(s, n).astype(f4))
    s.s = f4(s.s); h, r = law.Solid.H, law.Solid.r; s.H = lambda y: h(s, y.astype(f4)); s.r = lambda y: r(s, y.astype(f4))
def stretch(b): r = b.S.r(b.y); C = r.T @ (b.S.M1 @ r); l = np.linalg.eigvalsh(C); return float(np.sqrt(l[1] / l[0]))
def build(p):
    law.Solid.__init__ = single if S32 else I0; r, T, extra = B0(p)
    if S32:
        st = r.step
        def step():
            l = st()
            for b in r.B: b.y, b.b = b.y.astype(f4), b.b.astype(f4)
            return l
        r.step = step
    return r, T, extra if p['case'] in ('joint', 'swim', 'tail') else lambda q: dict(joint=stretch(q.B[0]))
fcase.build = build; res = []
for a in ' '.join(sys.argv[2:]).split(','):
    p = dict(fcase.D); S32 = 0
    for q in a.split():
        k, v = q.split('=')
        if k == 's32': S32 = int(v); continue
        assert k in p, k; p[k] = v if k in ('case', 'vol', 'file') else float(v)
    o = fcase.main(p); o['s32'] = S32; res.append(o); print('single' if S32 else '', fcase.show(o), flush=True)
    if sys.argv[1] != '-':
        with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(res, f)
