"""is the moved field's energy its old energy? map checks: area of the moved plane, substeps, where the difference sits"""
import numpy as np, rule; from run9 import form
s = form('box', .5, L=(12, 12), rho=100., rb=0., tip=0., gp=8, gt=8); P = lambda t: np.array([4.45 + t, 5.05, 0.]); V = lambda t: np.array([1., 0, 0])
B0 = rule.back
for nn in (4, 16):
    rule.back = lambda *a, n=nn: B0(*a, n=n); O = rule.march(s, .05, .15, P, V); print(nn, ' '.join('%.3e' % r['sums'] for r in O))
rule.back = B0; R = s.rows(P(.15)); A = []
for (i, F, w), (x, y) in zip(R, s.xy):
    X, Y, dv, an = B0(s, P, V, .1, .15, x, y); k = rule.inring(s, P(.15), x, y); A.append((w @ np.exp(-dv) - w.sum(), abs(X - x).max(), abs(dv).max()))
    e = 1e-6; a = np.array(B0(s, P, V, .1, .15, x + e, y)[:2]); b = np.array(B0(s, P, V, .1, .15, x - e, y)[:2]); c = np.array(B0(s, P, V, .1, .15, x, y + e)[:2]); d = np.array(B0(s, P, V, .1, .15, x, y - e)[:2]); J = ((a - b)[0] * (c - d)[1] - (a - b)[1] * (c - d)[0]) / 4e-12; bad = abs(J - np.exp(-dv)); j = bad.argmax(); print('det against exp(-div): worst %.1e at body place' % bad[j], x[j] - 4.6, y[j] - 5.05, '| above 1e-4:', (bad > 1e-4).sum(), 'of', len(bad))
print('area moved', A)
