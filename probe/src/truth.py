"""python truth.py SCENE [axes y] [shell]: fitted bricks at several sizes, chosen by the number of unknowns alone; files out/T_SCENE_i.npz"""
import sys, os, time, numpy as np, softfe as F, scene3 as sc
name, axes, kind = sys.argv[1], (sys.argv + ['y'])[2], (sys.argv + ['', ''])[3]; S = sc.get(name); al = S['al']; os.makedirs('out', exist_ok=True); cls = F.Shell if kind == 'shell' else F.Tensor
def level(p, target):
    lo, hi = .2, 4.
    for _ in range(9):
        m = (lo + hi) / 2; M = cls(sc.get(name), m, p, axes.strip('-')); lo, hi = (m, hi) if 3 * len(M.X) < target else (lo, m)
    return lo
P = [(2, 180e3), (2, 420e3), (3, 280e3)] if al < 1000 else [(3, 150e3), (3, 380e3)]
if kind == 'shell' and al >= 1000: P = [(3, 150e3), (3, 330e3)]
for i, (p, t) in enumerate(P):
    if al >= 1000 and cls is F.Tensor: F.MESH.update(first=2.2, slope=2.)
    l = level(p, t)
    if al >= 1000 and cls is F.Tensor and i: F.MESH.update(first=1.2, slope=.9); l = level(p, t)
    M = cls(S, l, p, axes.strip('-')); print(name, i, 'degree', p, 'level %.2f' % l, flush=True); R = F.run(M); np.savez('out/T_%s_%d.npz' % (name, i), p=p, level=l, room=R['info'][0, 0], **R); print('C', *('%.6g' % v for v in np.diag(R['C'])), flush=True)
