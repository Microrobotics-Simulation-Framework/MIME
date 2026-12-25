"""positivity of the condensed fluid operator against the gap, and which stiffnesses factor in float64"""
import sys, json, numpy as np, one
out = []
for case, h in (('bar', 1 / 8), ('bar', 1 / 16), ('disc', 1 / 8)):
    for gap in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        S, c = one.make(case, h, gap); fl = one.fluid(S, c, h); F = fl.solve_setup(10., 1.).dtn(); w = np.linalg.eigvalsh(F); st = one.Step(S, F, .1, one.load(S)); ok = []; U0 = st.rigid(); d = {}; st.elim = True
        for e in one.EPS:
            try: o = st.split(e, False, 'inv'); ok.append(1); d[e] = float(np.abs(o['v'] - S.R @ U0).max() / np.abs(S.R @ U0).max())
            except np.linalg.LinAlgError: ok.append(0)
        r = dict(case=case, h=h, gap=gap, lo=float(w[0]), hi=float(w[-1]), sym=fl.sym, hist=fl.hist, squeeze=float(F[1, 1]), U0=U0.tolist(), ok=ok, dv=d); out.append(r); print(case, h, gap, '%.1e %.1e' % (w[0], w[-1]), 'sq %.3e' % F[1, 1], 'plate %.3e' % (8 / gap ** 3), fl.hist[-1], ok, {k: float('%.1e' % v) for k, v in d.items() if k in (1e-4, 1e-8, 1e-12)}, flush=True)
json.dump(out, open(sys.argv[1], 'w'))
