"""Judge: fitted triangles, places on the body's nodes (seat R7ACO's, R7CO2's step rule), any outline, water's old speed read at feet.
python tri7.py OUT case:steps:dt:size:carry ..."""
import sys, json, time, os
from core import *
from core import _inpoint
import cases
from scipy.spatial import cKDTree
from types import SimpleNamespace as NS
MID = int(os.environ.get('MID', 3))
def find(f, x):                                    # triangle and shares of each point; nearest one if none holds it
    if not hasattr(f, 'tree'): f.tree = cKDTree(f.V[f.T].mean(1)); a = f.V[f.T[:, 0]]; f.a = a; f.iM = np.linalg.inv(np.stack([f.V[f.T[:, 1]]-a, f.V[f.T[:, 2]]-a], 2))
    T, R = np.zeros(len(x), int), np.zeros((len(x), 2)); left = np.arange(len(x)); best = np.full(len(x), -np.inf)
    for k in (12, 60, 400):
        if not len(left): break
        c = f.tree.query(x[left], min(k, len(f.T)))[1]; r = np.einsum('ntij,ntj->nti', f.iM[c], x[left][:, None]-f.a[c]); m = np.minimum(r.min(2), 1-r.sum(2)); j = m.argmax(1); i = np.arange(len(left)); T[left] = c[i, j]; R[left] = r[i, j]; best[left] = m[i, j]; left = left[m[i, j] < -1e-9]
    if len(left): r = np.clip(R[left], 0, 1); r /= np.maximum(1, r.sum(1))[:, None]; R[left] = r
    return T, R
def at(f, x):
    t, r = find(f, x); B = FEM.p2(r)[0]; return np.stack([np.einsum('qi,qi->q', B, f.z[f.G[t]+d*f.N, 0]) for d in (0, 1)], 1)
def feet(new, old, x, dt, it=8):                   # y = x - dt/2 new(x) - dt/2 old(y)
    a = x-dt/2*at(new, x); y = a-dt/2*at(old, a); d = 1.
    for _ in range(it):
        z = a-dt/2*at(old, y); d = abs(z-y).max(); y = z
        if d < 1e-7: break
    return y, d
def run(c, steps, dt, q, carry, o):
    import triangle as tr
    hs = .06*q; P = cases.graded(c, hs, .25*hs); n = len(P); hb = lambda x: .8*np.minimum(hs*1.4, .3*hs+.35*cKDTree(P).query(x)[0]+.25*np.hypot(*(np.roll(P, -1, 0)-P).T)[cKDTree(P).query(x)[1]])
    ins = [r for r in c.read if np.hypot(*(P-r).T).min() > 1e-9]; t = tr.triangulate(dict(vertices=np.r_[P, np.array(ins).reshape(-1, 2)], segments=np.stack([np.arange(n), (np.arange(n)+1) % n], 1)), 'pq30YY')
    for _ in range(12):
        v, e = t['vertices'], t['triangles']; k = v[e]; ar = abs((k[:, 1, 0]-k[:, 0, 0])*(k[:, 2, 1]-k[:, 0, 1])-(k[:, 1, 1]-k[:, 0, 1])*(k[:, 2, 0]-k[:, 0, 0]))/2; want = .5*hb(k.mean(1))**2; bad = ar > want
        if not bad.any(): break
        t = tr.triangulate(dict(vertices=v, triangles=e, segments=t['segments'], triangle_max_area=np.where(bad, want, -1.)[:, None]), 'rpq30YYa')
    V0, T0 = t['vertices'], t['triangles']; s_ = (V0[T0[:, 1]]-V0[T0[:, 0]]); r_ = V0[T0[:, 2]]-V0[T0[:, 0]]; J = s_[:, 0]*r_[:, 1]-s_[:, 1]*r_[:, 0]; T0 = np.where(J[:, None] < 0, T0[:, [0, 2, 1]], T0); J = abs(J)
    r, w = trirule(4); L = FEM.p2(r)[2]; ne, nq = len(T0), len(w); Xq = np.einsum('ql,tla->tqa', L, V0[T0]); w0 = (J[:, None]*w).ravel(); th = c.mp.th; F = np.broadcast_to(np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]), (ne, nq, 2, 2)).copy(); ub = np.zeros((ne, nq, 2)); x = c.mp.fwd(V0); U = np.zeros_like(x); gm = np.zeros((ne, nq, 2, 2)); I2 = np.eye(2); pr = [int(np.hypot(*(V0-p).T).argmin()) for p in c.read]; assert max(np.hypot(*(V0[i]-p)) for i, p in zip(pr, c.read)) < 1e-9
    sc = NS(b=[NS(mu=c.mu, rho=c.drho/dt)], room=c.room, mu=1., rho=c.rho/dt); old = f = None; area = lambda x: float(((x[T0[:, 1], 0]-x[T0[:, 0], 0])*(x[T0[:, 2], 1]-x[T0[:, 0], 1])-(x[T0[:, 1], 1]-x[T0[:, 0], 1])*(x[T0[:, 2], 0]-x[T0[:, 0], 0])).sum()/2)
    for n_ in range(steps):
        x0, F0, u0 = x, F, ub
        for ps in range(MID):
            h = dt/2; xm = x0+h*U; Fm = np.linalg.solve(I2-h*gm, F0) if ps else F0+h*np.einsum('tqab,tqbc->tqac', gm, F0); Ul = U; Vf, Tf = water(xm[:n], c.room, q, tr); k = cKDTree(Vf).query(xm[:n]); assert k[0].max() < 1e-9; mp = np.full(len(Vf), -1); mp[k[1]] = np.arange(n); new = mp < 0; mp[new] = len(xm)+np.arange(new.sum()); V = np.r_[xm, Vf[new]]; T = np.r_[T0, mp[Tf]]; lab = np.r_[np.ones(ne, int), np.zeros(len(Tf), int)]
            xq = np.einsum('ql,tla->tqa', L, V[T]); uo = np.zeros((len(T), nq, 2)); uo[:ne] = u0; res = 0.; miss = 0
            if old is not None:
                y = xq[ne:].reshape(-1, 2)
                if carry: y, res = feet(f, old, y, dt); miss = int((find(old, y)[0] < ne).sum())
                uo[ne:] = at(old, y).reshape(-1, nq, 2)
            fb = c.f(Xq.reshape(-1, 2), (n_+1)*dt).reshape(ne, -1, 2); mm = np.r_[np.full(ne, (c.rho+c.drho)/dt), np.full(len(Tf), c.rho/dt)]; uu = uo.copy(); uu[:ne] += fb/mm[:ne, None, None]
            f = FEM(sc, (V, T, lab), [], uold=lambda x_, l_: uu.reshape(-1, 2), el=dict(t=np.arange(ne), B=np.einsum('tqab,tqcb->tqac', Fm, Fm), G=c.G, Gdt=c.G*h, Fm=Fm, F0=F0)); z = f.z[:, 0]; Ua = np.stack([z[:f.N], z[f.N:2*f.N]], 1); uq = np.einsum('qi,tia->tqa', f.B, Ua[f.G]); ub = uq[:ne]; gu = np.einsum('tqib,tia->tqab', f.g, Ua[f.G]); gm = gu[:ne]; U = Ua[:len(x0)]
        F = F0+dt*np.einsum('tqab,tqbc->tqac', gm, Fm); x = x0+dt*U; W = f.W; loss = dt*float((W*(2*(gu[..., 0, 0]**2+gu[..., 1, 1]**2)+(gu[..., 0, 1]+gu[..., 1, 0])**2)).sum()); work = dt*float(w0@(fb*ub).reshape(-1, 2).sum(1))
        o.append(dict(v=U[pr].tolist(), p=x[pr].tolist(), area=area(x)/c.A, n=f.n, feet=float(res), inbody=miss, miss=float(dt/2*abs(U-Ul).max()), **cases.books(c, w0, ub.reshape(-1, 2), u0.reshape(-1, 2), F.reshape(-1, 2, 2), F0.reshape(-1, 2, 2), W[ne:].ravel(), uq[ne:].reshape(-1, 2), uo[ne:].reshape(-1, 2), loss, work))); old = f
        if '-v' in sys.argv: print(n_, {k: np.round(z, 4).tolist() for k, z in o[-1].items()}, flush=True)
def water(B, room, q, tr):
    """triangles of the water: as fine as the outline's own pieces at the face, half the gap where two faces meet, growing by .3 of the way"""
    n = len(B); c = cap(np.array([[0, 0], [room[0], 0], [room[0], room[1]], [0, room[1]]], float), .4*q); m = len(c); d = dict(vertices=np.r_[c, B], segments=np.r_[np.stack([np.arange(m), (np.arange(m)+1) % m], 1), np.stack([np.arange(n), (np.arange(n)+1) % n], 1)+m], holes=[_inpoint(B).tolist()]); t = tr.triangulate(d, 'pq28YY'); T = cKDTree(B); l = np.hypot(*(np.roll(B, -1, 0)-B).T); l = np.maximum(l, np.roll(l, 1))
    for _ in range(16):
        v, e = t['vertices'], t['triangles']; k = v[e]; ar = abs((k[:, 1, 0]-k[:, 0, 0])*(k[:, 2, 1]-k[:, 0, 1])-(k[:, 1, 1]-k[:, 0, 1])*(k[:, 2, 0]-k[:, 0, 0]))/2; r, i = T.query(k.mean(1)); want = .45*np.minimum(.4*q, .8*l[i]+.3*r)**2; bad = ar > want
        if not bad.any(): break
        d = dict(vertices=v, triangles=e, segments=t['segments'], holes=d['holes'], triangle_max_area=np.where(bad, want, -1.)[:, None]); t = tr.triangulate(d, 'rpq28YYa')
    return t['vertices'], t['triangles']
if __name__ == '__main__':
    for t in sys.argv[2:]:
        if t == '-v': continue
        nm, n, dt, q, ca = t.split(':'); s = time.time(); o = []; e = None
        try: run(cases.get(nm), int(n), float(dt), float(q), int(ca), o)
        except Exception as ex: e = repr(ex); print('STOPPED at step', len(o), e, flush=True)
        open(sys.argv[1], 'a').write(json.dumps(dict(task='tri:'+t, sec=round(time.time()-s), stopped=e, steps=o))+'\n'); print(t, round(time.time()-s), 's', {k: np.round(v, 5).tolist() for k, v in o[-1].items()} if o else '', flush=True)
