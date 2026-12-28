"""paths. python mar.py OUT FORM PATH N H key=value ..   FORM T truth (H = mesh), B, Z"""
import sys, json, time, math, numpy as np, iface, mscene as ms, sc as S, tru, zpot, zpot_space as zs, os, importlib
leanb = importlib.import_module(os.environ.get('LEAN', 'leanb'))
from iface import wall, rect, scene, ledges, cup
zs.OPT.update(nq=14, nqo=10, nlow=9); SEED = 580454
def path(n):
    """rigid motions told; one unit of time (long: three)"""
    r = S.rng(SEED, 900+n); W = S.W0(); T = 1.; v = lambda *a: dict(v=list(a), a=[0., 0., 0.], om=0., ph=0.); th = float(r.uniform(-3.1, 3.1))
    if n == 0: s = scene('five', 't', W, [S.at(S.turn(S.hull(r, 5, 1., .6), r.uniform(0, 6)), 2.9, 1.3)], [v(1., .5, .6)], 100.)
    if n == 1: s = scene('closing', 't', W, [S.at(S.turn(S.hull(r, 4, 1., .6), r.uniform(0, 6)), 3.2, 1.08)], [v(.3, -1., 0.)], 100.)
    if n == 2: s = scene('plate', 't', W, [S.at(S.turn(rect(-.9, -.02, .9, .02), .5), 3., 1.2)], [v(.6, .8, -.8)], 100.)
    if n == 3: s = scene('cup', 't', W, [cup((3.3, 2.2), .55, 1.1, .15, .3)], [dict(v=[0.]*3, a=[.5, .3, .4], om=4., ph=.4)], 100.)
    if n == 4: s = scene('passing', 't', W, [S.at(S.turn(S.hull(r, 3, .8, .6), 1.), 2.3, .5), dict(S.at(rect(-.6, -.4, .6, .4), 4.6, 2.0), body=1)], [v(1., 0., 0.), v(-1., 0., 0.)], 100.)
    if n in (6, 7): th = 0.; s = scene('level', 't', W, [S.at(rect(-1.1, -.65, 1.1, .65), 3.2, 1.9 if n == 6 else 1.2)], [v(.3, -1., 0.)], 100.)
    if n == 8: import fresh; return S.fix(fresh.carry('gp')), np.tile(fresh.OFF, (4, 1)), 1.
    if n == 5: T = 3.; s = scene('long', 't', W, [S.at(S.hull(r, 6, .9, .6), 3.4, 1.6)], [dict(v=[.1, 0., .3], a=[1.1, .8, .5], om=2.1, ph=.2)], 100.)
    return S.fix(iface.turned(s, th)), r.uniform(0, 1, (4, 2)), T
if __name__ == '__main__':
    form, n, N, h = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]); kw = dict(z.split('=') for z in sys.argv[6:]); il = int(kw.pop('lat', 0)); sc, off, T = path(n); dt = T/N; a = 100./dt; t0 = time.time(); room, B, ref = S.polys(sc); X = S.rng(1, n).uniform(room.min(0), room.max(0), (500, 2)); X = X[ms.inpoly(X, room)]; ev = N//8; F, U, bal, low = [], [], [], []
    assert not iface.check(sc, np.linspace(0, T, 9))[0], iface.check(sc, np.linspace(0, T, 9))
    pose = lambda i: S.polys(sc, iface.placed(sc, iface.pose(sc, i*dt))); rate = lambda i: iface.rate(sc, i*dt)
    if form == 'Z': r = zpot.path(sc, h=h, off=tuple((off[il] if n == 8 else off[il]*h)), dt=dt, steps=N, pts=X, every=ev, tell=False, exact=True); F = r['F'].tolist(); U = r['u'].tolist(); info = dict(matrix=r['matrix'], n=r['unknowns'])
    else:
        k = {z: float(v) if z in ('reach', 'ridge') else int(v) for z, v in kw.items()}; w = None
        for i in range(N+1):
            room, B, ref = pose(i); q = rate(i)
            if form == 'T': s = tru.T(room, B, ref, a if i else 0., h, w); f = s.F@np.r_[q.ravel(), 1.]; w = s.flow(q)
            else:
                s = leanb.Space([room]+B, ref, (off[il] if n == 8 else off[il]*h), h, a if i else 0., w=w, **dict(k, **({} if i else dict(Ls=leanb.lengths(h, a))))); C, f = s.solve(q.ravel(), 1. if i else 0.); f = f[:, 0]; w = leanb.old(s, C[:, 0], q)
            if i:
                F.append(np.reshape(f, (-1, 3)).tolist())
                if form == 'B' and n > 5: low.append(100*float(__import__('atl').true_energy(s, C)[0]))
                if i % ev == 0: U.append(w(X).tolist()); print(i, F[-1], round(time.time()-t0), flush=True)
        info = dict(tri=s.tri) if form == 'T' else dict(nnz=s.nnz, n=s.n, pts=s.npt)
    json.dump(dict(form=form, path=n, name=sc['name'], N=N, h=h, kw=kw, lat=il, F=F, U=U, low=low, X=X.tolist(), sec=time.time()-t0, **info), open(sys.argv[1], 'w')); print(form, n, N, h, 'sec', round(time.time()-t0), info)
