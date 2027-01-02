import sys, numpy as np
sys.argv = ['drift.py', 'out/w.json', 'level=2', 'even=1', 'steps=0']+sys.argv[1:]; exec(open('drift.py').read())
b = F.B[1]; g = b.G; print('S', ol.shape(s.bodies[0]) if 'ol' in globals() else ''); r_ = b.rows; print('rows', r_.shape); print(np.c_[np.degrees(np.arctan2(r_[:, 0, 1], r_[:, 0, 0])), np.hypot(*(r_[:, 1]-r_[:, 0]).T), r_[:, 2], r_[:, 3]][[0, 1, 2, 30, 31]]); print('skin', b.skin[:3], b.skin[-3:])
# symmetry: every corner turned by 90 degrees must be a corner, every triangle a triangle
R90 = np.array([[0, -1], [1, 0]]); idx = {tuple(np.round(x, 7)+0.): i for i, x in enumerate(g.X)}; pm = [idx.get(tuple(np.round(R90@x, 7)+0.), -1) for x in g.X]; print('corners without a partner', [(g.X[i]).round(3).tolist() for i, j in enumerate(pm) if j < 0][:10]); ts = {tuple(sorted(t)) for t in g.T.tolist()}; miss = [t for t in g.T.tolist() if tuple(sorted(pm[q] for q in t)) not in ts]; print('triangles without a partner', len(miss), [np.degrees(np.arctan2(*g.X[t].mean(0)[::-1])).round(1) for t in miss][:10])
fs = b.F; print('fade shape', np.shape(fs)); nn = len(g.X); z = np.asarray(fs)
z = z.reshape(-1); v = z[:nn*3].reshape(nn, 3) if z.size >= nn*3 else None
if v is not None: print('fade value by partner: worst difference', max(abs(v[i, 0]-v[pm[i], 0]) for i in range(nn) if pm[i] >= 0))
print('fixed', b.fixed, 'kn', b.kn, 'K', b.K, 'kor', b.kor[b.kor[:, 2] > 0][:4], 'rim', len(b.rim))
import outline as ol
d_, g_ = ol.dist(ol.shape(s.bodies[0]), g.X); rr = np.hypot(*g.X.T); bad = [i for i in range(nn) if abs(v[i, 0]-v[pm[i], 0]) > 1e-6]; print('bad corners', len(bad)); [print(g.X[i].round(4), 'r', rr[i].round(4), 'dist', d_[i].round(5), 'true', (rr[i]-1).round(5), 'fade', v[i].round(5), 'partner', v[pm[i]].round(5)) for i in bad[:14]]; print('distance worst off', abs(d_-(rr-1))[rr > .99].max(), 'outward dir off', np.hypot(*(g_-g.X/np.maximum(rr, 1e-9)[:, None])[rr > .99].T).max())
