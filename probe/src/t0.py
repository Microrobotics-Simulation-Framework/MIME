import sys, time, numpy as np, zk
# check 1: concentric disc, turning: exact torque 4 pi a^2 R^2 / (R^2 - a^2)
for n in (1, 2, 4):
    t = time.time()
    b = zk.Body("disc", 0, 0, 1.0, 1.0, 0, 3.0)
    R, o = zk.solve(b, n, ox=0.13, oy=0.29)
    ex = 4 * np.pi * 9 / 8
    print("disc n", n, "turn/exact-1 %.3e" % (R[2, 2] / ex - 1), "area err %.1e" % (o["area"] - np.pi * 8), o["unknowns"], "%.1fs" % (time.time() - t), flush=True)
print(zk.wedge_modes(0.75 * np.pi))
b = zk.Body("rect", 0, 0, 1.0, 1.0, 0.3, 3.0)
for kw in (dict(), dict(sing=2), dict(levels=12), dict(levels=12, sing=2)):
    for n in (1, 2):
        t = time.time()
        R, o = zk.solve(b, n, ox=0.13, oy=0.29, **kw)
        print(kw, n, "Rxx %.8f Ryy %.8f Rtt %.8f" % (R[0, 0], R[1, 1], R[2, 2]), o["unknowns"], o["per_level"], "area %.2e" % (o["area"] - 9 * np.pi + 4), "res %.1e" % o["resid"], "%.1fs" % (time.time() - t), flush=True)
