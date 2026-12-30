"""one.py: stage 1. Pair constant and one step of a disc against the exact flow of an open fluid.  python one.py H kind [opts: pair=TH|DG|EQ step=1 cut=1 poses=0:12]"""
import sys, json, time, math, os, numpy as np
from scipy.special import kv
from v2 import *
def exact(R, a, c):                                # flow of a disc moving at speed 1 along x: (field, force on the fluid)
    def fld(x, y, psi):
        X, Y = x-c[0], y-c[1]; r = np.maximum(np.hypot(X, Y), .3*R); g, dg = psi(r); cs, sn = X/r, Y/r; return [g/r*cs**2+dg*sn**2, (g/r-dg)*sn*cs]        # psi = g(r) sin: u_r = g/r cos, u_t = -g' sin
    if a == 0: al = -.5*1.; ga = al/2; be = 1-ga; return lambda x, y: fld(x, y, lambda r: (R*(al*(r/R)*np.log(r/R)+be*r/R+ga*R/r), al*np.log(r/R)+al+be-ga*R*R/r**2)), -4*PI*al
    k = math.sqrt(a); K0, K1 = [kv(i, k*R, ) for i in (0, 1)]; al = -2*R/(k*R*K0)*1.; A = R*R*(1+2*K1/(k*R*K0)); C = -2/(k*K0)
    return lambda x, y: fld(x, y, lambda r: (A/r+C*kv(1, k*r), -A/r**2+C*(-k*kv(0, k*r)-kv(1, k*r)/r))), PI*R*R*a*(1+4*K1/(k*R*K0))
def poses(H, D, B, seed=909):
    r = np.random.default_rng(seed); P = [(*(3+r.uniform(-.5, .5, 2)*H), r.uniform(0, 6.28)) for _ in range(4)]
    for i, d in enumerate((1e-6, 1e-4, 1e-3, 1e-2, .03, .1, .2, .3)):             # a room line d cells inside or outside a rim, or beside the centre
        z = (D-B, D, 0.)[i % 3]; x = 3+((-1)**i*d*H-z) % H; P.append((x, x if i % 2 else 3+r.uniform(-.5, .5)*H, r.uniform(0, 6.28)))
    return P
def step(m, a, R):
    N = m.N; c = m.pose; fl, Fx = exact(R, a, c); g = np.zeros(2*N); wl = m.room.wall(); o = m.nb+3
    for i, u in enumerate(coef(m.room, fl)): g[i*N+o:(i+1)*N][wl] = u[wl]
    g += m.rig@np.array([1., 0, 0]); f = np.r_[m.free, m.free]; A = a*m.mass()+m.visc(); B = m.div()[m.ponn]; S = Saddle(A[f][:, f], B[:, f], m.Q[m.ponn][:, m.ponn]); u, p = S(-(A@g)[f], -(B@g)); z = g.copy(); z[f] += u; F = m.rig.T@(A@z+B.T@p); S.close()
    e = n = 0.
    for t in m.t:
        if len(t.id): U = fl(t.P.x, t.P.y); V = [np.einsum('pqi,pi->pq', t.V, z[k*N:][:N][t.id]) for k in (0, 1)]; e += sum((t.w*(v-w)**2).sum() for v, w in zip(V, U)); n += sum((t.w*w**2).sum() for w in U)
    return dict(F=F[0], err=100*(F[0]/Fx-1), side=100*F[1]/Fx, small=100*(F[0]-Fx)/(Fx-PI*R*R*a), vel=100*math.sqrt(e/n), rounds=S.rounds, last=S.last)
if __name__ == '__main__':
    H = eval(sys.argv[1]); kind = sys.argv[2]; o = dict(z.split('=') for z in sys.argv[3:]); pr = o.get('pair', 'TH'); R = 1.; room = Room(0, 0, round(6/H), round(6/H), H); bd = Disc(R, H, kind=kind); a, b = [int(v) for v in o.get('poses', '0:12').split(':')]; os.makedirs('out', exist_ok=True)
    for i, q in list(enumerate(poses(H, bd.D, bd.B)))[a:b]:
        t0 = time.time(); m = Mats(bd, room, q, kp=dict(TH=1, DG='dg', EQ=2)[pr], cut=o.get('cut', '1') == '1'); r = dict(H=H, kind=kind, pair=pr, cut=o.get('cut', '1'), pose=i, nv=int(2*m.free.sum()), npr=int(m.ponn.sum()), pts=m.npts, pieces=m.npc, area=float(m.M.sum()*0+sum(P.w.sum() for P in m.P)-(36-PI))); t1 = time.time()
        if o.get('const', '1') == '1': r['const'] = pairconst(m).tolist()
        if o.get('step', '1') == '1': r['REST'], r['FLAG'] = step(m, 0., R), step(m, 1381., R)
        r['secs'] = [t1-t0, time.time()-t1]; print(json.dumps(r), flush=True); open('out/one.jsonl', 'a').write(json.dumps(r)+'\n')
