import numpy as np, zk
b = zk.Body("rect", 0, 0, 1.0, 1.0, 0.3, 3.0)
ex = 9 * np.pi - 4
for radii in ([], [0.8], [0.8, 0.3]):
    lv = zk.leaves(b, 0.5, 0.13, 0.29, radii, 16)
    X, Y, W = zk.points(b, lv, 6)
    print(radii, len(lv[0]), "area err %.2e" % (W.sum() - ex), "leaf area %.6e" % (lv[2]**2).sum())
for kw in (dict(), dict(levels=12), dict(sing=2)):
    R, o = zk.solve(b, 2, ox=0.13, oy=0.29, **kw)
    print(kw, o["area"] - ex, o["points"])
