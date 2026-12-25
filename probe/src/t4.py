import numpy as np, run, zk, time
# wavy rig check: zero amplitude must give the disc; area of the wavy fluid
for case in ("rd:1.0", "wavy:6:1e-9", "wavy:6:0.03", "wavy:25:0.03"):
    for n in (4, 8):
        t = time.time()
        b = run.body(case)
        R, o = zk.solve(b, n, ox=0.13 / n, oy=0.29 / n)
        ex = np.pi * (1.25**2 - 1.0 - (0.5 * b.b**2 if b.kind == "wavy" else 0))
        print(case, n, "R %.5f %.5f %.5f" % (R[0, 0], R[1, 1], R[2, 2]), "area err %.1e" % (o["area"] - ex), o["unknowns"], o["points"], "%.1fs" % (time.time() - t), flush=True)
