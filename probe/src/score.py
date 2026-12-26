"""scoring runs. python score.py OUT CASE.json KEY ARM ... ; one JSON line per arm.
A case: bod rows (x, y, angle, A, B, lift), W, dV (start speed relative to the fluid), nu, rho, c (cells travelled a step), ang, alpha (steady angular push per inertia), wall."""
import sys, json, time, numpy as np
import spin, lev, tri
from tri import COL
def run(q, arm):
    a = dict(rule='SPIN', n=24, spt=60, turns=2., c=None, shift=(0., 0.), set={}); a.update(arm); n = a['n']; h = 1/n; dt = 2*np.pi/a['spt']
    b = np.array(q['bod'], float); b[:, 0] += a['shift'][0]*h; b[:, 1] += a['shift'][1]*h; nb = len(b)
    if 'lift' in a: b[:, 5] *= a['lift']
    c = a['c'] if a['c'] is not None else [q['c']*np.cos(q['ang']), q['c']*np.sin(q['ang'])]; U = np.array(c, float)*h/dt; wall = bool(q.get('wall'))
    if wall: U[1] = 0.
    r = (spin.Spin if a['rule'] == 'SPIN' else lev.Lev)(n, q['nu'], b, q['rho'], dt, (True, not wall), wallU=(U[0], 0.), m=a.get('m', 2), NS=a.get('NS', 128), share=a.get('share', .1), hold=[[None, 0., None]]*nb if q.get('hold') else None)
    for k, v in a['set'].items(): setattr(r, k, v)
    V0 = np.array([[U[0]+d[0], U[1]+d[1], w] for d, w in zip(q['dV'], q['W'])]); 
    if wall and U[0]:  # the fluid's own start must know the moving wall's edge values (Rig.start leaves them out)
        un = r.unit; r.unit = lambda k, b: (lambda o: np.where(r.wfix & (k == 0) & (r.wval != 0), 1., o))(un(k, b)); r.start(V0, tuple(U)); del r.unit
    else: r.start(V0, tuple(U))
    N = int(round(a['turns']*a['spt'])); M = r.build(r.b)[0]; r.done()
    k = 2*r.nu_n; al = np.broadcast_to(np.array(q.get('alpha', 0.), float), (nb,)); r.f[:, 2] = r.Mb[:, 2]*al
    def rel(M):
        ux = r.unit(0, r.b); uy = r.unit(1, r.b)
        if wall: ux = ux.copy(); ux[r.wfix] = r.wval[r.wfix]/U[0] if U[0] else 0.
        d = r.u-U[0]*ux-U[1]*uy; return float(.5*d@(M@d)), np.array([ux@(M@d), uy@(M@d)])
    e0, p0 = rel(M); es = [e0]; ps = [p0]; Z = [r.V.ravel()-np.tile([*U, 0.], nb)]; raw = []; frac = []; res = []; sm = []; wk = 0.; bal = []; err = ''; t0 = time.time(); mass = float(r.unit(0, r.b)@(M@r.unit(0, r.b))); um = 0.; Sc = max(e0, 1e-300); half = []
    for i in range(N):
        try: r.step(a['rule'])
        except Exception as x: err = repr(x)[:100]; break
        o = dict(zip(COL, r.log[-1])); M = r.keep[2]; e, p = rel(M); w = float((r.f*r.Vflight).sum()*dt) if a['rule'] == 'SPIN' else 0.; bal.append(e-es[-1]-w); es.append(e); ps.append(p); Z.append(r.V.ravel()-np.tile([*U, 0.], nb)); raw.append(o['raw']); frac.append(o['minfrac']); res.append(o['res'])
        half.append(o['raw']*o['Ep1']); sm.append(r.lvl[4] if a['rule'] == 'SPIN' else getattr(r, 'smax', 0.)); um = max(um, float(np.abs(r.u).max()))
        if not np.isfinite(e) or e > 1e4*max(e0, 1e-12)+1e4*(q.get('alpha') is not None): err = 'blow'; break
    es = np.array(es); emx = es.max(); P = np.array(ps); Z = np.array(Z); g = np.array(half)/emx; f = lambda v, d=8: [float('%.*g' % (d, z)) for z in np.ravel(v)]; st = max(1, N//40); bal = np.array(bal)/emx; raw = np.array(raw)
    return dict(err=err, steps=len(raw), W=[f(Z[::st, 3*j+2]) for j in range(nb)], Wend=f(Z[-1, 2::3]), Vend=f(Z[-1].reshape(nb, 3)[:, :2]), V=[f(Z[::st, 3*j]) for j in range(nb)], Vv=[f(Z[::st, 3*j+1]) for j in range(nb)], every=st, pos=f(r.b[:, :3]-np.array([*(U*len(raw)*dt), 0.])), E=f(es[::st]), e0=float(e0), emax=float(emx),
        raw=float(raw.max()), rawrel=float(g.max()), nraw=int((g > 1e-10).sum()), n6=int((g > 1e-6).sum()), atraw=int(g.argmax()), up=float(bal.max()), nup=int((bal > 1e-10).sum()), mom=float(np.abs(P-P[0]).max()/(mass*max(np.abs(V0[:, :2]-U).max(), np.abs(q['W']).max()*.1, 1e-3))) if not wall else None,
        minfrac=float(np.min(frac)), slide=float(np.max(sm)), res=float(np.max(res)), um=um, sec=round(time.time()-t0, 1))
if __name__ == '__main__':
    q = json.load(open(sys.argv[2]))[sys.argv[3]]
    for s in sys.argv[4:]:
        arm = eval(s, {}, {}); 
        try: o = run(q, arm)
        except Exception as x: o = dict(err='setup '+repr(x)[:200])
        l = json.dumps(dict(key=sys.argv[3], arm=arm, **o)); open(sys.argv[1], 'a').write(l+'\n'); print(l[:500], flush=True)
