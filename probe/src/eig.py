"""eig.py SCENE cell dt K [B=] [L=] [film=0]: nearly massless combinations of functions. Step K: smallest eigenvalues of the mass matrix with every function scaled to mass one (start of the step), how many under 1e-3, 1e-4..., and the largest growth of any combination's mass from the start to the two inner moments and to the end; the worst one looked at: how much is riding, how much room, where."""
import sys, numpy as np, scipy.linalg as la, time
from det import *
a = sys.argv[1:]; o = dict(v.split('=') for v in a[4:]); name, cell, dt, k = a[0], float(a[1]), float(a[2]), int(a[3]); kind, kw, L, rho, T, pose, rate = scene(name); t0 = time.time()
if 'L' in o: L2 = tuple(float(v) for v in o['L'].split('x')); sh = np.array([(L2[0] - L[0]) / 2, (L2[1] - L[1]) / 2, 0]); L = L2; p0 = pose; pose = lambda t: p0(t) + sh
s = build(kind, cell, L, rho, float(o.get('B', 2)), kw)
if o.get('film') == '0': s.films = lambda c: []
c0, c1 = pose((k - 1) * dt), pose(k * dt); f = np.intersect1d(s.lists(c0)[0], s.lists(c1)[0])[3:]; M = [s.mats(pose((k - 1 + u) * dt))[0].tocsr()[f][:, f].toarray() for u in (0, .5 - 12**-.5, .5 + 12**-.5, 1.)]
ok = np.diag(M[0]) > 0; dead = (~ok).sum(); f = f[ok]; M = [m[np.ix_(ok, ok)] for m in M]; g = np.diag(M[0])**-.5; M = [g[:, None] * m * g for m in M]; e, U = la.eigh((M[0] + M[0].T) / 2); keep = e > 1e-13; Y = U[:, keep] / np.sqrt(e[keep]); G = []
for m in M[1:]: l, z = la.eigh(Y.T @ m @ Y, subset_by_index=[keep.sum() - 1, keep.sum() - 1]); G.append(l[0])
v = U[:, 0]; own = v**2; ri = f >= 4 + s.nb; q = f[ri] - 4 - s.nb; w = own[ri]; px = ((s.X.lo[s.ri[q]] + s.X.hi[s.ri[q]]) / 2 - c0[0]) @ w / max(w.sum(), 1e-300); py = ((s.Y.lo[s.rj[q]] + s.Y.hi[s.rj[q]]) / 2 - c0[1]) @ w / max(w.sum(), 1e-300)
print('##', ' '.join(a), '| functions', len(f), 'without mass at the start', dead, '| smallest', np.array2string(e[:4], precision=1), '| under 1e-3,-4,-5,-6,-8:', [(e < 10.**-j).sum() for j in (3, 4, 5, 6, 8)], '| mass grows x', ' '.join('%.2g' % x for x in G), '| the smallest: room share %.2f around (%.2f,%.2f)' % (w.sum(), px, py), 'sec %.0f' % (time.time() - t0), flush=True)
