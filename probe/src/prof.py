"""python prof.py CARRY N DENSITY: speed along the front face of a box pushed straight ahead, on a line ahead of the face, after a quarter of a cell in N steps (fitted reference)."""
import sys, os, json, numpy as np, tscene, ref
from iface import *
c, N, rho = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); w = wall(rect(0, 0, 9., 6.)); sc = scene('', '', w, [box((3., 3.), 1.6, 1.2)], [dict(v=[1., 0., 0.])], rho); T = .25; s = np.r_[np.geomspace(1e-3, 1., 61)]
m = ref.March(sc, T/N, 0., .5, p=4, eps=.005, lay=2. if N > 40 else 4., carry=bool(c)); o = []
for i in range(N): F = m.step()
x = np.stack([3.+.8+T+s, 0*s+3.4], 1); v = m.f.at([m.u], x, [m.q])[0]; k = int(np.abs(v[:, 1]).argmax()); a = np.abs(v[:, 1]); half = float(np.interp(a[k]/2, a[:k+1], s[:k+1])); os.makedirs('out', exist_ok=True)
json.dump(dict(carry=c, steps=N, rho=rho, s=s.tolist(), v=v.tolist(), half=half, peak=float(a[k]), at=float(s[k]), force=F.tolist()), open('out/prof_%d_%d_%g.json' % (c, N, rho), 'w')); print('carry', c, 'steps', N, 'density', rho, 'half of the peak speed at', half, 'peak', a[k], 'at', s[k], 'force', F.tolist())
