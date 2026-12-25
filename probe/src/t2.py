import numpy as np, film2d as f, sys
g0, a = 0.02, 1.0
for eps, lam, H in ((0.0, 1.0, 0.25), (0.3, 0.25, 0.25), (0.3, 0.25, 0.0625), (0.3, 0.25, 0.015625)):
    G = f.wavy(g0, eps, lam, 0.3); lv = f.leaves_uniform(-a, a, H, 0.013)
    R = f.reynolds(G, -a, a)
    P, res = f.solve_P(G, lv, lam); S = f.solve_S(G, lv, lam); D = f.solve_D(G, f.grade_ends(lv, g0 / 4), lam); D0 = f.solve_D(G, lv, lam)
    print(eps, lam, H, 'Reyn', R, 'P/R-1', P / R - 1, res, 'S/R-1', S / R - 1, 'D/R-1', D[0] / R - 1, D[1] / R - 1, 'ungraded', D0[0] / R - 1, flush=True)
