"""Graded solid (compliance over 8 decades), gauge controls. python two.py OUT H"""
import sys, json, numpy as np, body, one
h = 1 / float(sys.argv[2]); out = []
for case in ('disc', 'bar'):
    S, c = one.make(case, h); X = S.X[S.T].mean(1); q = np.hypot(*X.T) if case == 'disc' else X[:, 0] + 1; q = (q - q.min()) / (q.max() - q.min()); nb = 17; S.mat = np.round(q * (nb - 1)).astype(int); fl = one.fluid(S, c, h); F = fl.solve_setup(10., 1.).dtn(); F3 = fl.solve_setup(10., 1., np.float32).dtn().astype(float)
    f = one.load(S); st, s3 = one.Step(S, F, .1, f), one.Step(S, F3, .1, f)
    for dec in (0, 2, 4, 8, 12):
        E = [10. ** (-dec * k / (nb - 1)) for k in range(nb)]; r = dict(case=case, h=h, decades=dec)
        for nm, own, kd in (('W', True, 'inv'), ('S', False, 'mass'), ('We', True, 'inv')):
            st.elim = s3.elim = nm == 'We'
            try: o = st.split(E, own, kd); r['cond_' + nm] = one.cond(st.H[3:, 3:]); r['schur_' + nm] = st.schur(E, own, kd)['steps']
            except np.linalg.LinAlgError: r['cond_' + nm] = 'not positive'; continue
            if nm == 'W': ref = o
            r['v_' + nm] = one.rel(o['v'], ref['v'])
            try: r['f32_sig_' + nm] = one.rel(s3.split(E, own, kd, np.float32)['sig'], ref['sig'])
            except np.linalg.LinAlgError: r['f32_sig_' + nm] = 'not positive'
        st.elim = s3.elim = False; p = s3.plain(E, np.float32, count=False); r['plain32_sig'] = one.rel(p['sig'], ref['sig']); out.append(r); print(r, flush=True)
    rng = np.random.default_rng(5); S.mat[:] = 0; o = st.split(1e-4); RM = S.R.T @ S.M; chk = lambda b, T: float(np.abs(RM.astype(T) @ b.astype(T)).max() / (np.linalg.norm(RM) * np.linalg.norm(b))); r = dict(case=case, h=h)
    for T in (np.float64, np.float32):
        o = st.split(1e-4, T=T); fl0 = chk(o['b'], T); r['floor_' + T.__name__] = fl0
        for a in (1e-8, 1e-6, 1e-4): r[f'found_{T.__name__}_{a:.0e}'] = sum(chk(o['b'] + (a * np.linalg.norm(o['b']) * (lambda z: z / np.linalg.norm(z))(S.R @ rng.normal(size=3))).astype(T), T) > 3 * fl0 for _ in range(20))
    for e in (1e-4, 1e-8, 0.): d, K, _, _ = st.scales([e], False); w = np.linalg.eigvalsh(one.dsc(st.Ass * d[:, None] * d + .1 * K)); r[f'no_gauge_least_{e:.0e}'] = float(w[0] / w[-1])
    out.append(r); print(r, flush=True)
json.dump(out, open(sys.argv[1], 'w'))
