"""Disc moving in -x at unit speed through the birth of family a; pressure carried as a state.
march.py base           : covered quasi-static poses for the baseline
march.py run DT CA TEND : one march from t = -2 DT;  rev: the same path backwards from TEND
"""
import sys, json, numpy as np, model as M
h, phi, P = 0.25, 52.0, (2.75, 2.0)
x0, y0 = M.birth_pose(0.0, phi, P)
pose = lambda t: (x0 - t, y0)
if sys.argv[1] == 'base':
    out = open('out/march_base.jsonl', 'w')
    for t in [-2e-3, -1.75e-3, -1.5e-3, -1.25e-3, -1e-3, -5e-4, -2e-4, -1e-4, -1e-5, -1e-6]:
        m = M.assemble(h, *pose(t)); r = M.solve(m, 0.0)
        out.write(json.dumps(dict(t=t, F=r['F'], D=r['D'])) + '\n')
else:
    dt, Ca, tend = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    rev = sys.argv[1] == 'rev'
    out = open('out/march%s_%g_%g.jsonl' % ('rev' if rev else '', dt, Ca), 'w')
    t = tend if rev else -2 * dt
    sg = -1 if rev else 1
    m = M.assemble(h, *pose(t), keep=True); r = M.solve(m, 0.0)
    poly = M.pressure_poly(m, r['lam'])
    while (t > -2 * dt + 1e-15) if rev else (t < tend):
        t += sg * dt
        m = M.assemble(h, *pose(t), keep=True)
        lo = M.reread(m, poly)
        c = Ca / dt
        r = M.solve(m, c, lo)
        r0 = M.solve(m, 0.0)
        poly = M.pressure_poly(m, r['lam'])
        vs = min(x[2] for x in m['info'])
        out.write(json.dumps(dict(t=t, F=r['F'], F0=r0['F'], res=r['res'], vmin=vs, np=m['np'],
                                  dlam=float(np.abs(r['lam'] - lo).max()), lam0=float(np.abs(r0['lam'] - r['lam']).max()))) + '\n')
        out.flush()
