"""Rows by lattice vertex (continuous pressure), birth family a, theta = 0."""
import sys, json, numpy as np, model as M
h = float(sys.argv[1]); tag = sys.argv[2]
phi = float(sys.argv[3]) if len(sys.argv) > 3 else 52.0
P = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 3 else (2.75, 2.0)
neg = [-2e-3, -1.75e-3, -1.5e-3, -1.25e-3, -1e-3, -5e-4, -2e-4, -1e-4, -1e-5, -1e-6]
pos = [10 ** (-k / 2) for k in range(14, 3, -1)]
out = open(f'out/e13_{tag}.jsonl', 'w')
for d in neg + pos:
    m = M.assemble(h, *M.birth_pose(d, phi, P), vertex=True)
    r = M.solve(m, 0.0)
    V = np.array([x[2] for x in m['info']]) * h * h
    md = np.abs((m['Bp'] @ r['u'] - m['gp'])[0::3]) / np.sqrt(V)
    k = int(np.argmax(md))
    row = dict(delta=d, np=m['np'], D=r['D'], res=r['res'], mdmax=float(md[k]), mdmax_vol=float(V[k] / h / h),
               md_small=float(md[int(np.argmin(V))]), vsmall=float(V.min() / h / h), md_med=float(np.median(md)), mmin=float(m['vmass'].min()))
    if d in (-1e-3, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        ev, _ = M.schur_eigs(m, 0.0); row['ev'] = [float(e) for e in ev[:4]] + [float(ev[-2])]
    out.write(json.dumps(row) + '\n'); out.flush()
