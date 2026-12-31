"""A soft block (neo-Hookean, as dense as the fluid, viscosity of its own mub (default none)) in the room: its triangles are matter and are kept; only the fluid's are rebuilt. The stretch F is kept at the block's own
points; the step is a least-energy step, F1 = F* + step*(slope of speed)*F^, energy G/2 |F|^2: own energy falls to rounding. python soft.py OUT dt= T= G=1000 rho=100 order=2 f=1 g_...="""
import sys, json, time, resource, numpy as np, rm, run, scn
from rm import D5, W5, MH, NOD
class Soft(run.March):
    def __init__(s, rest, F0, c, G, room, rho, dt, order, f, geo, skew=1.6, mub=0.):
        s.G, s.rest, s.shape0 = G, rest, rest@np.array(F0).T+c; s.inner = None; s.Fz = np.array(F0, float); super().__init__(dict(room=room, shapes=[], q0=np.zeros((0, 3)), rho=rho, mu=1., told=lambda t: np.zeros((0, 3)), pose=lambda t: np.zeros((0, 3))), dt, order=order, f=f, geo=geo, skew=skew)
        s.mub = mub; n = 3*len(s.inner[1]); s.F1 = np.broadcast_to(s.Fz, (n, len(W5), 2, 2)).copy(); s.F0 = s.F1.copy(); s.Ar = rm.bary(s.M.small()[s.sub()])[1]; s.uv = np.zeros((len(s.inner[0]), 2)); s.uo = s.uv.copy()
    def sub(s): nt, ni = len(s.M.t), len(s.inner[1]); return np.concatenate([np.arange(nt-ni, nt)+k*nt for k in range(3)])
    def build(s):
        if s.inner is None:                        # block first: outline cut, inside meshed as its own room
            g = rm.Geo(s.S['room'], [s.shape0], f=s.f, **s.geo); s.ring = rm.cutl(s.shape0, g.size); h = rm.Geo(s.ring, [], f=1., **s.geo); h.size = lambda x: np.minimum(g.size(x), .4*s.f); X, t, mk = rm.mesh(h, [s.ring], 'Y'); s.inner = [X, t]; s.nr = len(s.ring)
        X, t = s.inner; ring = X[:s.nr]; g = rm.Geo(s.S['room'], [ring], f=s.f, **s.geo); c0 = s.shape_corners(); g.c = ring[c0]; wall = rm.cutl(s.S['room'], g.size); Y, r, mk = rm.mesh(g, [wall, ring], 'Y'); s.nreb += 1; nw = len(wall); ny = len(Y); mp = np.r_[nw+np.arange(s.nr), ny+np.arange(len(X)-s.nr)]
        M = rm.Tri(np.concatenate([Y, X[s.nr:]]), np.concatenate([r, mp[t]]), np.r_[np.where(np.arange(ny) < nw, 1, 0), np.zeros(len(X)-s.nr, int)], 0, None); M.mark[mp] = 2; M.bv = [mp]; return M
    def shape_corners(s): return [int(np.argmin(np.hypot(*(s.ring-p).T))) for p in s.shape0]
    def to(s, M, q1): u = 1.5*s.uv-.5*s.uo if s.order == 2 and not s.first else s.uv; return [M.X[M.bv[0]]+s.dt*u]
    def rebuild(s): s.inner[0] = s.M.X[s.M.bv[0]]; super().rebuild()
    def soft(s, K, Z, Gb, o2, dt):
        s.o2 = o2; k = s.sub(); s.k = k; g = np.einsum('qik,ekc->eqic', D5, Gb[k]); s.Fh, s.Fs, s.co = (2*s.F1-s.F0, (4*s.F1-s.F0)/3, 2*dt/3) if o2 else (s.F1, s.F1, dt); gF = np.einsum('eqic,eqcd->eqid', g, s.Fh); W = s.G*s.Ar[:, None]*W5; m = s.co*np.einsum('eq,eqid,eqjd->eij', W, gF, gF); K[k, :6, :6] += m; K[k, 6:, 6:] += m; s.gF = gF
        o = np.zeros((len(K), 12)); r = -np.einsum('eq,eqcd,eqid->eic', W, s.Fs, gF); o[k] = np.concatenate([r[..., 0], r[..., 1]], 1); return o
    def W(s, F): return .5*s.G*np.einsum('e,q,eqcd->', s.Ar, W5, F**2)
    def after_soft(s, row, un, Gb, commit):
        F2 = s.Fs+s.co*np.einsum('eqid,eic->eqcd', s.gF, un[s.k]); dW = s.W(F2)-s.W(s.F1)
        if s.o2: gd = .5*(s.W(F2)+s.W(2*F2-s.F1)-s.W(s.F1)-s.W(2*s.F1-s.F0)); num = .5*s.W(F2-2*s.F1+s.F0)
        else: gd = dW; num = s.W(F2-s.F1)
        row['W'] = s.W(F2)-s.G*s.Ar.sum(); row['Wo'] = (.5*(s.W(F2)+s.W(2*F2-s.F1)) if s.order == 2 else s.W(F2))-s.G*s.Ar.sum(); row['book'] += gd+num; row['num'] += num; row['false'] += dW; d = np.linalg.det(F2); row['det'] = [float(d.min()), float(d.max())]
        if commit: v = s.M.bv[0]; s.F0, s.F1 = s.F1, F2; s.uo, s.uv = s.uv, np.stack([s.u[v], s.u[v+s.M.N]], 1) if False else s.vert(un, v)
    def vert(s, un, v): o = np.zeros((s.M.N, 2)); o[s.M.s] = un[:, :3]; return o[v]
    def corners(s): return s.M.X[s.M.bv[0]][s.shape_corners()] if s.nreb == 1 else s.M.X[s.M.bv[0]][s.cn]
if __name__ == '__main__':
    k = dict(z.split('=') for z in sys.argv[2:]); g = lambda z, d: float(k.pop(z, d)); dt, T, G, rho, o, f, tw, g_mub = g('dt', .05), g('T', 2), g('G', 1000), g('rho', 100), int(g('order', 2)), g('f', 1), int(g('twin', 0)), g('mub', 0); geo = {z[2:]: float(k.pop(z)) for z in list(k) if z.startswith('g_')}; assert not k, k
    m = Soft(scn.box(2, 1.6), [[1, .2], [0, 1]], np.array([3.87, 3.06]), G, scn.rect(8, 6), rho, dt, o, f, geo, mub=g_mub); m.cn = m.shape_corners(); res = dict(rows=[], args=sys.argv[2:]); t0 = time.time(); n = int(round(T/dt))
    for i in range(n):
        r = m.step(force_rebuild=bool(tw and i and i % tw == 0)); r['corners'] = m.corners().tolist(); X = m.M.X[m.M.bv[0]][:m.nr]; r['area'] = float(.5*abs((X[:, 0]*np.roll(X[:, 1], -1)-X[:, 1]*np.roll(X[:, 0], -1)).sum())); r['nreb'] = m.nreb; res['rows'].append(r); res['rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
        if i < 4 or i % max(1, n//40) == 0 or i == n-1: print('%.4f E %.4f W %.4f num %.1e book %.1e corner0 %s area %.6f det %.4f %.4f ns %d its %d skew %.2f reb %d %.1fs' % (r['t'], r['E'], r['W'], r['num'], r['book'], np.round(r['corners'][0], 4).tolist(), r['area'], *r['det'], r['ns'], r['its'], r['skew'], m.nreb, time.time()-t0), r['ho'] and '%.1e' % r['ho']['dE'], flush=True)
        if i % 20 == 0 or i == n-1: json.dump(res, open(sys.argv[1], 'w'))
