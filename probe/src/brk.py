"""attempts to break the form: python brk.py OUT KIND A   (A = density / step; old flow at rest)"""
import sys, json, time, math, traceback, numpy as np, mscene as ms, encl
import os, importlib
lean = importlib.import_module(os.environ.get('LEAN', 'lean'))
from mscene import rot, mat, scene, PLAIN, bar
def drop(P, g): P = np.array(P, float); return P-[0, P[:, 1].min()-g]
def chamfer(c, g): return drop([[2.2, 0], [3.8-c, 0], [3.8, c], [3.8, .8], [2.2, .8]] if c else [[2.2, 0], [3.8, 0], [3.8, .8], [2.2, .8]], g)
def cee(w, g): return drop([[2, 0], [3.5, 0], [3.5, .55-w/2], [2.5, .55-w/2], [2.5, .55+w/2], [3.5, .55+w/2], [3.5, 1.1], [2, 1.1]], g)
def gon(n, g): t = 2*np.pi*(np.arange(n)+.5)/n; return drop(np.stack([3+.6*np.cos(t), .6*np.sin(t)], 1), g)
K = dict(chamfer=[('c%g' % c, [chamfer(c, .05)]) for c in (.2, .1, .05, .02, .01, .003, .001, 0)],
    thin=[('t%g_g%g' % (t, g), [drop(rot(bar(3, 0, 1.6, t), .1), g)]) for t in (.1, .05, .02, .01, .003) for g in (.05, .8)]+[('up%g' % t, [drop(bar(3, 0, t, 1.6), .05)]) for t in (.05, .01, .003)],
    two=[('par', [bar(2.8, 1.5, 1.6, .5), bar(3.3, 2.11, 1.4, .7)]), ('tip', [bar(2.8, 1.5, 1.6, .5), drop(rot(bar(3, 0, .8, .5), .5), 1.76)]), ('thin2', [bar(2.8, 1.5, 1.6, .05), bar(3.2, 1.56, 1.4, .05)]), ('side', [drop(bar(2.4, 0, .8, .6), .01), drop(bar(3.21, 0, .8, 1.), .01)])],
    cee=[('w%g_g%g' % (w, g), [cee(w, g)]) for w in (.3, .1, .03) for g in (.05, .8)], gon=[('n%d' % n, [gon(n, .05)]) for n in (3, 4, 5, 6, 8, 12, 24, 48)])
def own(sc, h=1., off=(.37, .21), **k): B = [np.array(b['poly']) for b in sc['bodies']]; return lean.Space([np.array(sc['room'])]+B, [ms.cen(b) for b in B], off, h, sc['a'], **k)
def err(R, Q): L = np.linalg.cholesky((Q+Q.T)/2); M = np.linalg.solve(L, np.linalg.solve(L, R).T); e = np.linalg.eigvalsh((M+M.T)/2)-1; return [round(100*float(e[0]), 3), round(100*float(e[-1]), 3)]
def pose(B, A, th=.3): return scene('s', PLAIN, [(p, mat(None)) for p in B], a=A, given=[[1., 0., 0.]]+[[0., 0., 0.]]*(len(B)-1), noload=True, th=th)
if __name__ == '__main__':
    kind, A = sys.argv[2], float(sys.argv[3])
    def put(**d): open(sys.argv[1], 'a').write(json.dumps(d)+'\n'); print(d, flush=True)
    if kind == 'shift':                                                    # the lattice moved by 1e-4 cell at a time, a lattice line crossing a side and a corner of the body
        for nm, B, th in (('level', [bar(3, 1.5, 1.6, .8)], 0.), ('turned', [bar(3, 1.5, 1.6, .8)], .3), ('film', [drop(bar(3, 0, 1.6, .8), .01)], 0.), ('blade', [drop(bar(3, 0, .02, 1.6), .01)], .0)):
            sc = pose(B, A, th); c = np.array(sc['bodies'][0]['poly'])[0]; out = []
            for i in range(24): s = own(sc, off=c+1e-4*(i-11.5)*np.array([1., .7])); out.append((s.R(), s.n))
            R = np.array([r for r, _ in out]); d = np.sqrt(np.einsum('ii->i', R[0])); r = R/np.outer(d, d); put(kind=kind, name=nm, a=A, step=float(100*abs(np.diff(r, axis=0)).max()), kick=float(100*abs(np.diff(r, 2, axis=0)).max()), n=[n for _, n in out], span=float(100*np.ptp(r, 0).max()))
    elif kind == 'knobs':
        for nm, B in (K['cee'][2], K['thin'][4], K['two'][1], K['chamfer'][5]):
            sc = pose(B, A); Q = own(sc, nq=20).R()
            for z in (dict(ridge=1e-11), dict(ridge=1e-15), dict(nq=8), dict(nq=10), dict(), dict(nq=16), dict(small=.01), dict(fac=.6), dict(reach=1.5), dict(reach=3.)): s = own(sc, **z); put(kind=kind, name=nm, a=A, knob=z, e=err(s.R(), Q), n=s.n, pts=s.npt)
    elif kind == 'born':                                                   # a side born by cutting a corner: the answer against the cut's length, fine steps
        cs = np.r_[0, 1e-6, 1e-5, 1e-4, np.arange(1, 21)*5e-4]; R = np.array([own(pose([chamfer(c, .05)], A)).R() for c in cs]); d = np.sqrt(np.diag(R[0])); r = R/np.outer(d, d); put(kind=kind, a=A, cuts=cs.tolist(), change=[float(100*abs(x-r[0]).max()) for x in r])
    else:
        for nm, B in K[kind]:
            d = dict(kind=kind, name=nm, a=A); t = time.time()
            try:
                sc = pose(B, A); e = encl.Enc(sc, 2. if A > 1e3 else .8).run(); d['gap'] = float((e.Eup[e.m, e.m]-e.Elo[e.m, e.m])/abs(e.Eup[e.m, e.m])); Q = np.array(e.Fu); Q = (Q+Q.T)/2
                for h, nk in ((1., 3), (1., 1), (1., 5), (.5, 3)): s = own(sc, h, nk=nk); d['h%g_%d' % (h, nk)] = err(s.R(), Q); d['n%g_%d' % (h, nk)] = [s.n, s.nnz]
            except Exception: d['crash'] = traceback.format_exc()[-500:]
            put(**d, sec=round(time.time()-t))
