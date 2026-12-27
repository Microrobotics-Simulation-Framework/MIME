"""python run1.py hd deg wide out.jsonl NAME ..   NAME: open scene, fresh:SEED:NAME, dense:A:NAME (rigid, told unit motions). Writes the other side's numbers and the truth."""
import sys, time, json, traceback, copy, numpy as np, mscene as ms, mref
from other import Other, windows
from mjudge import scenes
def dense(sc, A):
    for i in range(3):
        s = copy.deepcopy(sc); s['a'] = A; s['loads'] = []; s['given'] = [[float(i == 0), float(i == 1), float(i == 2)]]+[[0., 0., 0.]]*(len(sc['bodies'])-1); s['name'] = 'dense:%g:%s:%d' % (A, sc['name'], i); yield s
def expand(names):
    for n in names:
        if n.startswith('dense:'): _, A, r = n.split(':', 2); sc = next(iter(scenes([r])))[1]; yield from ((s['name'].replace(sc['name'], r), s) for s in dense(sc, float(A)))
        else: yield from scenes([n])
if __name__ == '__main__':
    hd, dg, wd = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); out = open(sys.argv[4], 'a')
    for n, sc in expand(sys.argv[5:]):
        d = dict(scene=n, hd=hd, deg=dg, wide=wd); t = time.time()
        try:
            r = mref.Ref(sc, .7); d.update(P=np.asarray(r.Pm).tolist(), W=float(r.W)); t = time.time(); o = Other(sc, hd, act=windows(sc, hd, (.17, .29), dg, wd), deg=dg); d.update(other=o.P.tolist(), J2=float(2*o.J), n=o.n, pts=o.pts, over=[round(100*(o.P[i]/r.Pm[i, i]-1), 3) for i in range(o.m)], Wover=round(100*(2*o.J/r.W-1), 3) if abs(r.W) > 1e-12 else None)
        except Exception: d['crash'] = traceback.format_exc()[-600:]
        d['sec'] = round(time.time()-t, 1); print({k: v for k, v in d.items() if k not in ('P', 'other')}, flush=True); out.write(json.dumps(d)+'\n'); out.flush()
