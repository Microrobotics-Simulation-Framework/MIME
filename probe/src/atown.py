"""python atown.py h offx offy out.jsonl scene q.. : THEIR functions, MY sums: their point rule replaced by Gauss points (4 x 4) on my fitted triangles of density q. Soft bodies only"""
import sys, json, time, numpy as np, atfem as af, atscene, mform_r6arc as F
h = float(sys.argv[1]); off = (float(sys.argv[2]), float(sys.argv[3])); n = sys.argv[5]; sc, fine = atscene.get(n); T = np.diag(af.Fem(sc, .7, fine, corner=.005).solve().Pm)
pts = [np.array(b['poly']) for b in sc['bodies']]
for q in map(float, sys.argv[6:]):
    t = time.time(); f = af.Fem(sc, q, fine+[(p, .012, .25) for p in pts]); X, W, R = f.xq.reshape(-1, 2), f.w.ravel(), np.repeat(f.tag, f.w.shape[1]); g = F.Form(sc, h, off); g.ntri = len(f.T); g.points = lambda: (X, W, R); o = g.solve(None)
    d = dict(scene=n, h=h, off=off, q=q, points=len(X), err=[round(100*float(x), 3) for x in np.diag(o.P)/T-1], sec=round(time.time()-t)); print(json.dumps(d), flush=True); open(sys.argv[4], 'a').write(json.dumps(d)+'\n')
