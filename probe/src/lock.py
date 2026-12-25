"""disc at 3, 6, 12, 24 cells a radius: stiff solid against the rigid answer of the same lattice, and both against refinement; drag with the rigid motion written by the twist columns and by the face nodes' hats"""
import sys, json, numpy as np, one
out = []
for m in (3, 6, 12) + ((24,) if len(sys.argv) > 2 else ()):
    S, c = one.make('disc', 1 / m); fl = one.fluid(S, c, 1 / m, ng=8 if m < 24 else 4); F = fl.solve_setup(0., 1.).dtn(); Rf = S.R[S.fd]; tw = F[:3, :3]; ha = Rf.T @ F[3:, 3:] @ Rf
    F = fl.solve_setup(10., 1.).dtn(); st = one.Step(S, F, .1, one.load(S)); U0 = st.rigid(); r = dict(cells=m, drag=[float(tw[0, 0]), float(tw[1, 1]), float(tw[2, 2])], hats_vs_twist=float(abs(ha - tw).max() / tw[0, 0]), U0=U0.tolist())
    for e in (1e-2, 1e-6, 1e-12): o = st.split(e); r[f'dU_{e:.0e}'] = ((o['U'] - U0) / e).tolist(); r[f'rel_{e:.0e}'] = float(np.abs(o['U'] - U0).max() / np.abs(U0).max()); r[f'dF_{e:.0e}'] = float(np.abs(o['F'] - F[:3, :3] @ U0).max() / np.abs(F[:3, :3] @ U0).max())
    out.append(r); print({k: ([float('%.6g' % x) for x in v] if isinstance(v, list) else float('%.3g' % v)) for k, v in r.items()}, flush=True)
json.dump(out, open(sys.argv[1], 'w'))
