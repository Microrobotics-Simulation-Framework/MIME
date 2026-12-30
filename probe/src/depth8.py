"""depth8.py: how weak a mixture each reference can judge: weakest mixture kept (share of the strongest, each load scaled to its own power), own error of all mixtures down to it (grid 1.45 against 1), and the same without the cut at 1e-7"""
import os, glob, numpy as np, score8
from scene8 import Scene
sym = lambda P: (P+P.T)/2
for f in sorted(glob.glob('scenes/*.json')):
    S = Scene(f); g = 'refs/%s.npz' % S.name
    if not os.path.exists(g): print('%-14s no reference' % S.name); continue
    z = np.load(g); m = [j for j, l in enumerate(S.loads) if l.get('main', True) and l['name'] != 'old' and l.get('mix', True)]; Q, P = (sym(z[k])[np.ix_(m, m)] for k in ('P', 'P0')); d = 1/np.sqrt(np.diag(Q)); w, V = np.linalg.eigh(Q*d*d[:, None]); o = []
    for cut in (1e-3, 1e-5, 1e-7, 1e-10):
        k = w > cut*w.max(); U = V[:, k]/np.sqrt(w[k]); e = 100*np.linalg.eigvalsh(U.T@(P*d*d[:, None])@U)-100; o.append('%.2f' % abs(e).max())
    R = [b.stiff for b in S.bodies]; r = 'exact' if all(b.rigid for b in S.bodies) else 'soft: stiffness is the scene' if not any(b.rigid for b in S.bodies) else 'exact / soft'; s = np.sort(w)/w.max(); print('%-14s rigid %-28s mixtures %2d weakest %.1e | own error down to 1e-3, 1e-5, 1e-7, 1e-10: %s' % (S.name, r, len(w), s[0], ' '.join(o)))
