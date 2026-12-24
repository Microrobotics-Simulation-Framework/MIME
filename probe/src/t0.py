import numpy as np, film1d as f
g0, eps, lam = 1e-3, 0.3, 1/8
g = lambda x: g0 * (1 + eps * np.sin(2 * np.pi * x / lam + 0.3))
for H in (1/8, 1/16, 1/32, 1/64):
    lv = f.leaves_uniform(-4, 4, H, 0.013)
    r = f.run(g, lv, lam)
    print(H, {k: (v / r['F'] - 1 if k in ('Fh', 'Urep', 'L') else v) for k, v in r.items()})
g = lambda x: g0 + 0 * x
print(f.run(g, f.leaves_uniform(-4, 4, 1/8, 0.013), 1.0))
