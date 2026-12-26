"""One arm: python trun.py CODE SCENE DENSITY LEVEL(S) CARRY(S) [H].  CODE p, z: the two codes; r: fitted reference; s: second fitted solver.
CARRY 1: the old field is read at x - dt u_old(x), a solid's own speed where that point lay in a solid, nought in walls; 0: at x. Put in from outside; no file of p, z, r is changed."""
import sys, os, json, gzip, time, resource, traceback, numpy as np
import tscene
from iface import *
from run import plain, places
DT = (1/8, 1/32, 1/128)


def codep():
    import pr, present
    at = pr.Space.at; now = dict(dt=0.)
    present.vel = lambda S, u, pts, own=False: np.array(at(S, np.asarray(pts, float), list((u if u.ndim == 2 else u[:, None]).T)))          # speeds asked for: as before
    def moved(S, X, us):
        w = at(S, X, us); return [at(S, X-now['dt']*w[0], us)[0]] if now['dt'] else w
    def path(sc, **k): now['dt'] = k['dt']*k.pop('carry'); pr.Space.at = moved; return present.path(sc, full=1, **k)
    return path


def codez():
    import zpot
    Sp = zpot.Space; now = dict(dt=0.)
    def moved(*a, old=None, **k):
        return Sp(*a, old=(lambda P: old(P-now['dt']*old(P))) if old is not None and now['dt'] else old, **k)
    def path(sc, **k): now['dt'] = k['dt']*k.pop('carry'); zpot.Space = moved; return zpot.path(sc, count=1, **k)
    return path


def coder():
    import ref
    st = ref.March.step; ini = ref.March.__init__; E = []
    def en(s): m = s.f.moments(s.u); E.append((m['K'], m['E']))
    def init(s, *a, **k): ini(s, *a, **k); en(s)
    def step(s): F = st(s); en(s); return F
    ref.March.__init__ = init; ref.March.step = step
    def path(sc, **k):
        E.clear(); c = bool(k.pop('carry')); o = ref.path(sc, carry=c, **k); o.update(K=[e[0] for e in E[1:]], D=[e[1] for e in E[1:]], K0=E[0][0], D0=E[0][1], P=[float((np.array(f)*q).sum()) for f, q in zip(o['F'], o['q'])]); return o
    return path


def codes():
    import minet
    return lambda sc, pts=None, every=1, carry=0, off=None, **k: minet.path(sc, carry=bool(carry), **k)


if __name__ == '__main__':
    c, n, rho = sys.argv[1], sys.argv[2], float(sys.argv[3]); h = float(sys.argv[6]) if len(sys.argv) > 6 else 1. if c in 'pz' else .4; os.makedirs('out', exist_ok=True); f = globals()['code'+c]()
    sc = tscene.scenes(n); sc['rho'] = rho; X = places(sc); bare = {k: sc[k] for k in ('wall', 'solids', 'paths', 'rho')}; bare.update(name='', group='', travel=0., probe=[])
    for lev in map(int, sys.argv[4].split(',')):
        for tr in map(int, sys.argv[5].split(',')):
            t0 = time.time(); N = int(round(tscene.T/DT[lev])); r = dict(code=c, scene=n, rho=rho, lev=lev, dt=DT[lev], carry=tr, h=h, steps=N, every=N//8)
            try: r['out'] = f(bare, h=h, off=tuple(sc['off']), dt=DT[lev], steps=N, pts=X, every=N//8, carry=tr)
            except Refused as e: r['refused'] = str(e)
            except Exception: r['error'] = traceback.format_exc()[-900:]
            r['sec'] = round(time.time()-t0, 1); r['peak'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024; g = 'out/%s_%s_%g_l%d_c%d_h%g.json.gz' % (c, n, rho, lev, tr, h); gzip.open(g, 'wt').write(json.dumps(plain(r))); print(g, 'sec', r['sec'], 'MiB', r['peak'], r.get('refused') or r.get('error') or 'ok', flush=True)
