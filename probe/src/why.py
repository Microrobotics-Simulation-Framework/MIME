"""why.py: friction of one and the same flow (the coefficients found at the end place) read at places along the way, split by where it is lost: gap under .02 / layers / the rest; and how large the functions nearly unseen at the end are"""
import sys, numpy as np, meet as k
o = dict(v.split('=') for v in sys.argv[1:]); g = lambda a, d: type(d)(o.get(a, d)); S, c, V = k.scene('un', g('H', .5), g('rho', 100.)); dt = g('dt', .05); O, st, r = k.march(S, dt, g('at', 7) * dt, c, V, 'end', keep=True); c1 = r['c']; c0 = O[-2]['c']; x = r['x']; M = r['M'].diagonal(); al = S.alone * S.rho
print('gaps', k.gaps(S, c0).min(), k.gaps(S, c1).min())
for cut in (0., 1e-5, 1e-4, 1e-3, 1e-2):
    y = np.where((M > cut * al) | np.isin(np.arange(S.N), S.told), x, 0); print('left out under', cut, 'of own mass:', int((y != x).sum()), 'functions')
    for u in (0., 1 / 3, 2 / 3, .9, 1.):
        c = c0 + u * (c1 - c0); X, w = S.points(c); R = S.rows(c, X, w); t = np.zeros(3); D = [b.dist(q, X[:, 0], X[:, 1])[0] for b, q in zip(S.B, c)]; z = np.where(D[0] + D[1] < .02, 0, np.where(np.minimum(*D) < .3, 1, 2))
        for idx, F, w_, ptr, i, _ in R: q = np.where(idx >= 0, y[idx], 0); a, b = (q * (F[2] - F[4])).sum(1), 2 * (q * F[3]).sum(1); t += np.bincount(z[i], w_ * (a * a + b * b), 3)
        print('   u %.2f friction: gap %.3f layers %.3f rest %.3f' % (u, *(t * dt)))
