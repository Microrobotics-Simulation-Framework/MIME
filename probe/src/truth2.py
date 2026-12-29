"""python truth2.py SCENE p:unknowns,...: fitted bricks of any bend; files out/T_SCENE_i.npz"""
import sys, os, numpy as np, softfe as F, scene3 as sc, meshes
name = sys.argv[1]; S = sc.get(name); os.makedirs('out', exist_ok=True)
for i, q in enumerate(sys.argv[2].split(',')):
    p, t = int(q.split(':')[0]), float(q.split(':')[1]); lo, hi = .3, 4.
    for _ in range(9):
        m = (lo + hi) / 2
        try: k = 3 * len(meshes.fitted(S, m, p).X)
        except Exception: k = 0
        lo, hi = (m, hi) if k < t else (lo, m)
    M = meshes.fitted(S, lo, p); print(name, i, 'degree', p, 'level %.2f' % lo, flush=True); R = F.run(M); np.savez('out/T_%s_%d.npz' % (name + (os.environ.get('SUF') or ''), i), p=p, level=lo, **R); print('C', *('%.6g' % v for v in np.diag(R['C'])), flush=True)
