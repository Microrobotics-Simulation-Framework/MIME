"""Slow flow in the film between two equal discs: force of the approach at relative speed 1 against thin-film theory with half the radius; one disc turning. python film2.py OUT.json R H turn"""
import sys, json, numpy as np, reg, one2, solid as So
R, H, turn = map(float, sys.argv[2:5]); X, T, b = So.disc(R, H); X = X[b]; out = []; k = 0; d = np.array([np.cos(turn), np.sin(turn)])
def face(s): a = np.arctan2(s * d[1], s * d[0]) - np.arctan2(X[k, 1], X[k, 0]); return X @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T      # a corner looks at the other disc
for h in (1., .5, .25):
    for g in (.4, .2, .1, .05, .02, .01):
        Z1, Z2 = face(1), face(-1); mid = np.array([7.03, 5.57]); Z1 = Z1 + mid - d * (R + g / 2); Z2 = Z2 + mid + d * (R + g / 2)
        try:
            m = reg.Pair([Z1, Z2], h, int(14 / h), int(11 / h)); f = one2.Fluid(m, 1e-7, 1.).setup(1.); n1 = len(Z1); v = np.concatenate([np.tile(d / 2, (n1, 1)), np.tile(-d / 2, (len(Z2), 1))]).ravel(); e = np.array([-d[1], d[0]]); s = np.concatenate([np.tile(e / 2, (n1, 1)), np.tile(-e / 2, (len(Z2), 1))]).ravel(); F = float(v @ (f.F @ v)); G = float(s @ (f.F @ s)); f.lu.free(); t = 3 * np.sqrt(2) * np.pi * (R / 2 / g) ** 1.5
            o = dict(h=h, H=H, g=g, F=F, theory=t, slide=G, area=float(m.A.sum())); print('H %g h %g gap %g measured %.5f: approach %.5g theory %.4g ratio %.3f | slide %.5g | solve error %.0e' % (H, h, g, m.gap, F, t, F / t, G, f.err), flush=True)
        except Exception as x: o = dict(h=h, g=g, stop=repr(x)); print(o, flush=True)
        out.append(o); json.dump(out, open(sys.argv[1], 'w'))
