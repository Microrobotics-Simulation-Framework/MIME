"""checks: lift derivatives against finite differences, no-slip on every wall, a first solve"""
import time
import numpy as np
import fm
rng = np.random.default_rng(1)
discs = [(-2.05, 2.1, 2.0), (2.05, 2.1, 2.0), (0.0, 2.1 + 3.6, 2.0)]
x = rng.uniform(-3, 3, 400); y = rng.uniform(0.05, 5, 400)
ok = np.array([all(np.hypot(a - cx, b - cy) > R + 0.02 for cx, cy, R in discs) for a, b in zip(x, y)])
x = x[ok][:12]; y = y[ok][:12]
E, D, F = fm.lift_E(x, y, discs)
e = 1e-5
dx = (fm.lift_vel(x + e, y, discs) - fm.lift_vel(x - e, y, discs)) / (2 * e)
dy = (fm.lift_vel(x, y + e, discs) - fm.lift_vel(x, y - e, discs)) / (2 * e)
En = fm.Efromgrad(dx[..., 0], dy[..., 0], dx[..., 1], dy[..., 1])
print('E err %.1e of %.1e ; div err %.1e' % (np.abs(E - En).max(), np.abs(E).max(), np.abs(dx[..., 0] + dy[..., 1] - D).max()))
th = rng.uniform(0, 6.28, 6)
for b, (cx, cy, R) in enumerate(discs):
    xs = cx + (R + 1e-9) * np.cos(th); ys = cy + (R + 1e-9) * np.sin(th)
    V = fm.lift_vel(xs, ys, discs)
    want = np.zeros_like(V)
    for off in (0, 12):
        want[:, off + 3 * b + 0, 0] = 1; want[:, off + 3 * b + 1, 1] = 1
        want[:, off + 3 * b + 2, 0] = -(ys - cy); want[:, off + 3 * b + 2, 1] = xs - cx
    print('disc', b, 'no-slip err %.1e' % np.abs(V - want).max())
V = fm.lift_vel(rng.uniform(-5, 5, 6), np.full(6, 1e-9), discs); print('floor %.1e' % np.abs(V).max())
t0 = time.time()
for g0 in (0.5, 0.1, 0.01):
    for h in (1.0, 0.5):
        asm = fm.assemble([(0.0, 2.0 + g0, 2.0)], (-4.0, 4.0, 5.5), h, 0.37, 0.21)
        out = []
        for a in ('P', 'L', 'LW', 'PW', 'LA'):
            r = fm.solve(asm, a); R = np.array(r['R']); out.append('%s %.5g %.5g %.5g' % (a, R[0, 0], R[1, 1], R[2, 2]))
        print(g0, h, asm['npts'], 'area %.8f (%.8f)' % (asm['area'], 8 * 5.5 - np.pi * 4), ' | '.join(out), '%.1fs' % (time.time() - t0), flush=True)
