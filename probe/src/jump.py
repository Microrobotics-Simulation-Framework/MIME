"""jumps in space of what the form gives (film weight, shares, film flow of every wall), three walls near: python jump.py [key=val]
Walks lines through scenes with 3+ walls within two cells; halves the step at the largest change until 1e-9: a jump stays, a slope falls."""
import sys, numpy as np, vform, scenes, iface
for z in sys.argv[1:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
B = {'corner room, box': [iface.box((1.2+.4, .8+.5), 2.4, 1.6)], 'corner room, box turned': [iface.box((1.75, 1.6), 2.4, 1.6, .2)], 'two boxes over the floor': [iface.box((2.6, 1.2), 2.4, 1.6), iface.box((5.5, 1.3), 2.4, 1.6, .1)], 'disc in the corner': [iface.disc((1.3, 1.2), .8)] if hasattr(iface, 'disc') else None}
rng = np.random.default_rng(1)
for n, b in B.items():
    if b is None: continue
    sc = iface.scene('j', 't', scenes.ROOM, b); po = vform.Pose(sc, np.zeros((len(b), 3)), 1., scenes.OFF); po.solve(np.eye(3*len(b))); s = po.sp[0]
    def f(X): m, V, G = s.glob(X); return np.concatenate([m[0][:, None], V.reshape(len(X), -1)], 1)
    lo, hi = np.array(s.X).min(0), np.array(s.X).max(0); worst = 0
    for t in range(60):
        a, c = s.X[rng.integers(len(s.X), size=2)]; q = np.linspace(0, 1, 2001); X = a+(c-a)*q[:, None]; D = s.b.dist(X)[:, :, 0]; ok = np.nan_to_num(D, nan=-1).min(0) > 1e-3
        F = f(X); d = abs(np.diff(F, axis=0)).max(1)*(ok[1:] & ok[:-1]); i = int(np.nanargmax(d)); p, r = X[i], X[i+1]
        for _ in range(26):
            mid = (p+r)/2; Y = f(np.array([p, mid, r])); u, v = abs(np.diff(Y, axis=0)).max(1); p, r = (p, mid) if u > v else (mid, r)
        worst = max(worst, max(u, v))
    print('%-26s walls %d  largest change left at a step of %.0e: %.1e' % (n, len(s.b.dist(s.X[:1])), np.linalg.norm(r-p), worst), flush=True)
