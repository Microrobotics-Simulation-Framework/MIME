"""python run2.py out.jsonl nq NAME ..   the frozen second form at cells 1 and 1/2, the other side at two prices, the truth. NAME as run1, or disc:SEED:k (a disc that swells). nq 0: the form's own points; else so many."""
import sys, time, json, math, traceback, numpy as np, mscene as ms, mref, mform_zfrozen as Z, zpot_space
from other import Other, windows
from run1 import expand
from t_conv import rms
def disc(seed, k):
    r = np.random.default_rng([seed, k, 11]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(a*(b/a)**r.random()); R = u(.2, .45); g = lg(.03, .15); m = ms.mat(lg(.3, 5)); th, sh = u(-.6, .6), (u(.5, 1.5), u(.5, 1.5))
    if k % 3 == 0: P, room = ms.drop(ms.disc(u(2, 4), 0, R), g), ms.PLAIN
    elif k % 3 == 1: P, room = ms.disc(R+g, R+lg(.03, .15), R), ms.PLAIN
    else: c = np.array([3., 2.2])-R*.707-g*np.array([.8, .6]); P, room = ms.disc(c[0], c[1], R), ms.INWARD
    return ms.scene('disc:%d:%d' % (seed, k), room, [ms.swell(P, m)], [1], th=th, sh=sh)
def alls(names):
    for n in names:
        if n.startswith('disc:'): _, a, b = n.split(':'); yield n, disc(int(a), int(b))
        else: yield from expand([n])
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); nq = int(sys.argv[2])
    if nq: zpot_space.OPT.update(nq=nq, nqo=nq, nlow=min(nq, 6))
    for n, sc in alls(sys.argv[3:]):
        d = dict(scene=n, nq=nq); L = list(range(len(sc['loads']))); X, _ = ms.points(sc)
        try:
            t = time.time(); r = mref.Ref(sc, .6); f0 = r.flow(X); d.update(P=np.diag(np.atleast_2d(r.Pm)).tolist() if L else [], W=float(r.W), area=ms.area(np.array(sc['room'])), rms=[rms(f0[j:j+1]) for j in range(len(f0))], tref=round(time.time()-t, 1))
            for nm, h in (('h1', 1.), ('h05', .5)):
                t = time.time()
                try: o = Z.solve(sc, h=h); f = o.flow(X); d[nm] = dict(P=np.diag(np.atleast_2d(o.P)).tolist() if L else [], W=float(o.W), warn=bool(o.warn), mark=float(o.mark or 0), err=[rms(f[j:j+1]-f0[j:j+1]) for j in range(len(f0))], n=o.info.get('unknowns'))
                except NotImplementedError as e: d[nm] = dict(cannot=str(e))
                d[nm]['sec'] = round(time.time()-t, 1)
            for nm, (hd, pan) in dict(A=(.5, .125), B=(1., .25)).items():
                t = time.time(); o = Other(sc, hd, act=windows(sc, hd, (.17, .29), 3), deg=3, pan=pan); d[nm] = dict(P=o.P.tolist(), W=float(2*o.J), n=o.n, pts=o.pts, kap=o.kap, sec=round(time.time()-t, 1)); del o
        except Exception: d['crash'] = traceback.format_exc()[-600:]
        print(n, {k: (v.get('sec'), v.get('cannot')) if isinstance(v, dict) else 0 for k, v in d.items()}, d.get('crash', ''), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
