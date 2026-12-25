"""runs of a rule on free or held bodies; one JSON line a case. key=value lists: C (SPIN, LEV), n, nu, V (shared travel), bod (rows x, y, angle, A, B, lift), rho, spt (steps a turn), turns"""
import sys, json, time, numpy as np
import spin, lev, tri, scen
from tri import COL
def case(C='SPIN', n=24, nu=1e-5, V=0., Vy=0., bod=((.5, .5, 0., .15, .15, .2),), W=None, rho=10., spt=60, turns=2., per=(True, True), still=0, drive=None, box=1., **kw):
    dt = 2*np.pi/spt; b = [list(map(float, q)) for q in bod]; r = (spin.Spin if C != 'LEV' else lev.Lev)(n, nu, b, rho, dt, tuple(map(bool, per)), Lx=box, Ly=box, **({'m': kw.pop('m')} if 'm' in kw else {}))
    for a, v in kw.items(): setattr(r, a, v)
    W = [1.]*len(b) if W is None else W; bg = (0., 0.) if still else (V, Vy); r.start([[V, Vy, w] for w in W], bg); N = int(round(turns*spt)); k = 2*r.nu_n; M = r.build(r.b)[0]; r.done()
    ux = r.unit(0, r.b); uy = r.unit(1, r.b); P = lambda M: np.array([ux@(M@r.u), uy@(M@r.u)]); rel = lambda: r.u-bg[0]*r.unit(0, r.b)-bg[1]*r.unit(1, r.b)
    E = lambda M: (lambda w: float(.5*w@(M@w)))(rel()); p0 = pl = P(M); e0 = E(M); L = []; err = ''; t0 = time.time(); dr = 0.; ds = 0.
    for q in range(N):
        if drive is not None: r.f[:] = r.Mb*np.array(drive)
        try: r.step('SPIN' if C != 'LEV' else C)
        except Exception as x: err = repr(x)[:120]; break
        o = dict(zip(COL, r.log[-1])); M = r.keep[2]; e = E(M); p = P(M); dr = max(dr, np.abs(p-p0).max()); ds = max(ds, np.abs(p-pl).max()); pl = p
        L.append([o['raw'], e, o['E1']/o['Ep0']-1, o['minfrac'], getattr(r, 'lvl', [0]*5)[-1] if C != 'LEV' else getattr(r, 'smax', 0.), o['res'], np.abs(r.u).max(), *r.V[:, 2], *(r.V[:, :2]-[V, Vy]).ravel()])
        if not np.isfinite(e) or e > 1e4*e0: err = 'blow'; break
    a = np.array(L); g = a[:, 0]; nb = len(b); f = lambda v: [float('%.7g' % z) for z in np.ravel(v)]; m = max(1, spt//4)
    return dict(err=err, steps=len(L), spin=f(a[-1, 7:7+nb]), hist=f(a[m-1::m, 7:7+nb]), vel=f(a[-1, 7+nb:]), pos=f(r.b[:, :3]-[[V*len(L)*dt, Vy*len(L)*dt, 0]]*nb), E=float(a[-1, 1]/e0), raw=float(g.max()), at=int(g.argmax()), nup=int((g > 1e-10).sum()), n5=int((g > 1e-5).sum()), sumup=float(g[g > 0].sum()), rawrel=float((g*a[:, 1].max()/e0).max()) if 0 else None,
        etot=float(a[:, 2].max()), erel=float(np.diff(np.r_[e0, a[:, 1]]).max()/e0), drift=float(dr), dstep=float(ds), minfrac=float(a[:, 3].min()), smax=float(a[:, 4].max()), res=float(a[:, 5].max()), umax=float(a[:, 6].max()), sec=round(time.time()-t0, 1))
def vortex(C='SPIN', **kw):
    scen.Rig = spin.Spin if C != 'LEV' else lev.Lev; d = dict(n=24, nu=1e-3, share=.1, m=2, close='none', rule='SPIN' if C != 'LEV' else 'LEV', vk=0, V=1., ang=.35, T=1., ns=20); d.update(kw)
    o = scen.tg(d); return {k: o.get(k) for k in ('err2', 'amp', 'E', 'rawmax', 'err', 'res')}
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for q in sys.argv[2:]:
        c = eval('dict(%s)' % q)
        try: o = (vortex if c.pop('tg', 0) else case)(**c)
        except Exception as x: o = dict(err=repr(x)[:200])
        l = json.dumps(dict(c=c, **o)); print(l, flush=True); out.write(l+'\n'); out.flush()
