"""where does the moved field's energy differ from the old one? by the OLD place, in the body's frame (columns: way in x; rows: way in y)"""
import numpy as np, rule; from run9 import form
s = form('box', .5, L=(12, 12), rho=100., rb=0., tip=0., gp=8, gt=8); P = lambda t: np.array([4.45 + t, 5.05, 0.]); V = lambda t: np.array([1., 0, 0]); keep = []
F0 = rule.field
def fld(s, c, z, x, y): keep.append((c.copy(), z.copy())); return F0(s, c, z, x, y)
rule.field = fld; O = rule.march(s, .05, .15, P, V); c, z = keep[-1]; print(c, O[-1]['sums'], O[-1]['E']); e = np.array([-9, -2.4, -1.4, -1.05, -.95, 0, .95, 1.05, 1.4, 2.4, 9]); H = 0
for t, sg in ((.15, 1), (.1, -1)):
    R = s.rows(P(t))
    for (i, F, w), (x, y) in zip(R, s.xy):
        X, Y, dv, _ = rule.back(s, P, V, .1, t, x, y) if t > .1 else (x, y, 0 * x, 0); u = F0(s, c, z, X, Y); H = H + sg * np.histogram2d(X - c[0], Y - c[1], [e, e * np.where(abs(e) < 1.2, .8, 1)], weights=50 * w * np.exp(-dv) * (u**2).sum(0))[0]
print(H.sum()); print(np.array2string(H.T[::-1], precision=5, suppress_small=True, max_line_width=200))
