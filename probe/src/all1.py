import sys, numpy as np, sc, own, run, multi as m
from oj import place
for w in sys.argv[1:]:
    n, t = w.split(':'); t = float(t); d = sc.load(n); q = place(d, t, 0)
    for A in ('flag', 0.):
        a = d['rho'] / .05 if A == 'flag' else 0.; e = dict(d, q0=q.tolist(), move=dict(kind='line', V=(0 * q).tolist())); J = {}
        try: J['own'] = own.run(d, q, a)[0]
        except Exception as x: print('own failed', repr(x)[:80])
        S = sc.ref(e, {}); S['rho'] = a * .05 if a else 1e-9; M = run.March(S, .05, order=1, geo=dict(lay=.02, laywall=.05)); M.step(commit=False); J['mesh'] = M.J[:, 1:]
        H = .5 if len(d['bodies']) == 2 and min(b['R'] for b in d['bodies']) > .15 else .25
        for h in (H, H / 2): s, *_ = sc.form(e, dict(H=h)); J['form%g' % h] = m.held(s, q, a)
        if len(q) == 2:
            pass
        R = J.get('own', J['mesh']); g = np.sqrt(abs(np.diag(R))); print(n, t, A, 'worst entry of the matrix, % of its own two diagonals: ' + ', '.join('%s %.3f' % (k, 100 * (abs(v - R) / g / g[:, None]).max()) for k, v in J.items() if v is not R), '| diagonal, worst %: ' + ', '.join('%s %.3f' % (k, 100 * (abs(np.diag(v - R)) / g**2).max()) for k, v in J.items() if v is not R), flush=True)
