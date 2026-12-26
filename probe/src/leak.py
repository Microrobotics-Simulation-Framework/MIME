"""where the flow of the softest mixture makes or loses volume: python leak.py SCENE GAP H 'opts'"""
import sys, json, numpy as np, vform, geo, scenes
from run import opt, REF
from scipy.linalg import eigh
k, g, h, q = sys.argv[1], sys.argv[2].lstrip('0'), float(sys.argv[3]), sys.argv[4]; opt(q); sc = geo.make(k, float(g)); nb = len(sc['solids']); po = vform.Pose(sc, np.zeros((nb, 3)), h, scenes.OFF); I = np.eye(3*nb); po.solve(I); s = po.sp[0]
R = s.c.T@(s.K@s.c); B = np.array(REF[k+':'+g]['R']); w, V = eigh((R+R.T)/2, (B+B.T)/2); v = V[:, 0]; v = v/abs(v).max(); print('low', 100*(w[0]-1), 'mix', np.round(v, 3)); c = s.c@v
m, G0, G = s.glob(s.X); ce = np.repeat(s.cells, np.diff(s.cut), 0); t, *N = s.lat(s.X, ce); f, fx, fy = s.fam(m, t, *N); pv, pg = s.phis(t) if s.n2 else (np.zeros((s.np, 0, 2)), np.zeros((s.np, 0, 2, 2)))
nd = np.hstack([((2*(ce-s.i0)[:, :1, None]+np.arange(3)[None, :, None])*s.NY+(2*(ce-s.i0)[:, 1:, None]+np.arange(3)[None, None])).reshape(s.np, 9)+e*s.n1//2 for e in range(s.ne)])
g = c[s.nl:]; div = (fx*c[2*nd]).sum(1)+(fy*c[2*nd+1]).sum(1)+np.einsum('pgkk,g->p', G, g)
u = np.stack([(f*c[2*nd+j]).sum(1)+G0[:, :, j]@g for j in (0, 1)], 1); D = s.b.dist(s.X)[:, :, 0]
E = s.w*div**2; o = np.argsort(-np.bincount(np.repeat(np.arange(len(s.cells)), np.diff(s.cut)), E))[:8]; id = np.repeat(np.arange(len(s.cells)), np.diff(s.cut))
print('int div^2 %.3g of energy %.3g' % (E.sum(), c@(s.K@c)), 'levels', np.round(g[:s.nz], 4))
for j in o:
    a = id == j; lo = s.off+s.cells[j]*s.h; print('cell', np.round(lo, 2), '+%g' % s.h, 'share %.2f' % (E[a].sum()/E.sum()), 'net %.3f' % (s.w[a]@div[a]), 'made %.3f lost %.3f' % (s.w[a]@np.maximum(div[a], 0), s.w[a]@np.minimum(div[a], 0)), 'centre of made', np.round((s.w[a]*np.maximum(div[a], 0))@s.X[a]/(s.w[a]@np.maximum(div[a], 0)), 2), 'lost', np.round((s.w[a]*np.minimum(div[a], 0))@s.X[a]/(s.w[a]@np.minimum(div[a], 0)), 2))
print('solids', [np.round(q['rim'][0], 3).tolist() for q in sc['solids']])
