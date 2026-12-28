"""python atk.py out.jsonl NAME ..   own enclosure of the truth; the frozen second form at cells 1, 1/2; the attacked bound at three prices, all on attack scenes"""
import sys, time, json, traceback, types, copy, numpy as np, mscene as ms, mref, encl, wscn
import mform_zfrozen as Z, iface, zpot, zpot_space as zs
from other import Other, windows
mesh0 = mref.mesh; nice = lambda A: [float('%.10g' % x) for x in np.ravel(A)]
def bound(sc, hd, pan, w=None, q=1.):
    if hd < .3 or sc['a'] > 1e3: mref.mesh = lambda sc, q, h0=.3: mesh0(dict(sc, a=0.), q, h0)
    try: o = Other(sc, hd, act=windows(sc, hd, (.17, .29), 3), deg=3, pan=pan, w=w, q=q); return dict(P=nice(o.P), J=float(o.J), n=o.n, pts=o.pts, kap=float(o.kap))
    finally: mref.mesh = mesh0
def form_step(sc, h, w, off=(.37, .21)):
    """the frozen form's step with told speeds: its energy, its force; and the unit pushes"""
    B = [np.array(b['poly']) for b in sc['bodies']]; W = Z.world(sc); K = dict(name='g', group='g', rho=0., wall=W, solids=[Z.solid(k, p) for k, p in enumerate(B)], paths=Z.ID*len(B), probe=[], travel=1.); S = iface.placed(K, np.zeros((len(B), 3))); U = np.eye(4); bit, _ = zpot.alive_bits(K)[0]; s = zs.Space(K, bit, S, h, off, rho_dt=sc['a']*sc['fluid']['rho'], old=w); L = s.level(); X = zs.direct(L, U); R = sum(((lambda e: e.T@e)(r@X[ix]+T@U)) for r, T, ix in zip(L.R, L.T, L.ix)); q = np.r_[sc['given'][0], 1.]
    return dict(J=float(q@R@q/2), F=nice((R@q)[:3]), unit=nice(np.diag(R)[:3]), n=int(L.n))
def one(name):
    sc, old = wscn.make(name); d = dict(scene=name, mu=sc['bodies'][0]['mat']['mu'], lam=sc['bodies'][0]['mat']['lam'], k=sc['bodies'][0]['mat']['k'], a=sc['a'], gap=float(ms.segd(np.array(sc['bodies'][0]['poly']), np.array(sc['room'])).min())); t = time.time(); w = old; fine = .7 if not sc["a"] else 1. if sc["a"] < 1e3 else 2.
    if isinstance(old, dict): e0 = encl.Enc(old, 1.5, units=False); e0.above(); w = lambda X: e0.flow(X)[0]
    e = encl.Enc(sc, fine, old=w, nq=12 if isinstance(old, dict) else 8 if old else 6).run(); d['t'] = dict(up=nice(np.diag(e.Eup)), lo=nice(np.diag(e.Elo)), F=nice(e.F), jump=e.jump, div=float(e.divres), tri=e.nt, sec=round(time.time()-t, 1)); m = e.m
    if old and not isinstance(old, dict): g = encl.Enc(sc, 1.6*fine, old=w, nq=10).run(); d['t2'] = dict(up=nice(np.diag(g.Eup)), lo=nice(np.diag(g.Elo)), F=nice(g.F))
    if sc['a']:
        for nm, h in (('h1', 1.), ('h05', .5)):
            t = time.time()
            try: d[nm] = form_step(sc, h, w)
            except Exception as x: d[nm] = dict(cannot=repr(x)[-200:])
            d[nm]['sec'] = round(time.time()-t, 1)
        for nm, hd, pan in (('A', .5, .125), ('C', .25, .0625)):
            t = time.time(); b = bound(sc, hd, pan, w); un = []
            for i in range(3): s = copy.copy(sc); s['given'] = [[float(i == 0), float(i == 1), float(i == 2)]]; un.append(2*bound(s, hd, pan)['J'])
            d[nm] = dict(b, unit=nice(un), sec=round(time.time()-t, 1))
        return d
    for nm, h in (('h1', 1.), ('h05', .5)):
        t = time.time()
        try: o = Z.solve(sc, h=h); d[nm] = dict(P=nice(np.diag(np.atleast_2d(o.P))) if m else [], W=float(o.W), warn=bool(o.warn), mark=float(o.mark or 0))
        except NotImplementedError as x: d[nm] = dict(cannot=str(x))
        except Exception as x: d[nm] = dict(cannot='crash '+repr(x)[-200:])
        d[nm]['sec'] = round(time.time()-t, 1)
    for nm, hd, pan in (('A', .5, .125), ('B', 1., .25), ('C', .25, .0625)): t = time.time(); d[nm] = bound(sc, hd, pan); d[nm]['sec'] = round(time.time()-t, 1)
    return d
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for n in sys.argv[2:]:
        try: d = one(n)
        except Exception: d = dict(scene=n, crash=traceback.format_exc()[-700:])
        print(json.dumps(d)[:1500], flush=True); out.write(json.dumps(d)+'\n'); out.flush()
