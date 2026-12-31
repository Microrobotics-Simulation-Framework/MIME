"""ale9.py: fitted reference for told bodies that travel or turn (water only). Triangles with straight sides that ride with the body (room side stretched or sheared, nothing rebuilt), speeds of degree 3 without divergence, exactly; second order in time (order=2) or plain backward step (order=1: a perfect form with first-order steps).
python ale9.py TEST POINT [dt=.0125] [f=1] [most=.3] [order=2] [T=1] -> out/TEST-POINT-dt-f-order.npz: t, F (force x, y, torque that drive the body), E, W, D, H (energy handed over) as rec.py asks
fault=x: the old speeds times 1+x at every step (planted false energy)."""
import sys, os, json, time, resource, numpy as np, scipy.sparse as sp, pypardiso
import scene9, rec
from fem8 import mesh, mono, rule, lat, inpoly
K = 3
class Flow:
    small = 1e-7; last = 1.
    def __init__(s, test, point, dt, f=1., most=.3, order=2):
        s.m = m = scene9.march(test, point); s.rho = m['rho']; s.dt = dt; s.order = order; s.room = np.array(m['room']); b = m['bodies'][0]['rest']; s.turn = test.startswith('spin'); qm = m['pose'](m['T']); q0 = m['pose'](0.); s.qm = (q0+qm)/2 if s.turn else q0; P = b@scene9.scene8.Pose(dict(type='rigid', c=[0, 0], th=float(s.qm[2]))).fwd(np.eye(2))[1][0].T+s.qm[:2]
        p, e, lab = mesh([P], s.room, 3. if f <= 1 else 2., f, (s.rho/scene9.DT)**-.5 if s.rho else None, most=most, corner=.006); e = e[lab < 0]; u = np.unique(e); new = np.full(len(p), -1); new[u] = np.arange(len(u)); p = p[u]; e = new[e]; n = len(p); s.nc = n; s.e = e; ic = n+np.arange(len(e)); T = s.T = np.concatenate([np.c_[e[:, i], e[:, (i+1) % 3], ic] for i in range(3)]); s.p0 = p
        N = lat(K); Lm = np.round(np.c_[1-N.sum(1), N]*K).astype(int); G = np.zeros((len(T), len(N)), int); nn = n+len(e); Ed = np.sort(np.concatenate([T[:, [i, (i+1) % 3]] for i in range(3)]), 1); U, inv = np.unique(Ed, axis=0, return_inverse=True); inv = inv.reshape(3, -1); fl = lambda i: T[:, i] > T[:, (i+1) % 3]; ni = 0
        for a, l in enumerate(Lm):
            z = np.flatnonzero(l)
            if len(z) == 1: G[:, a] = T[:, z[0]]
            elif len(z) == 2: i = 0 if set(z) == {0, 1} else 1 if set(z) == {1, 2} else 2; w = l[(i+1) % 3]; G[:, a] = nn+inv[i]*(K-1)+np.where(fl(i), K-w, w)-1
            else: G[:, a] = nn+len(U)*(K-1)+np.arange(len(T))+ni*len(T); ni += 1
        s.G, s.N, s.n2 = G, G.max()+1, 2*(G.max()+1); C = np.linalg.inv(mono(K, N)[0]); x, s.w = rule(K+2); s.f, fx, fy = [z@C for z in mono(K, x)]; s.g = np.stack([fx, fy], 1); s.lin = np.c_[1-x.sum(1), x]; s.lN = np.c_[1-N.sum(1), N]; s.Q = np.linalg.qr(mono(K-1, x)[0]*np.sqrt(s.w)[:, None])[0]/np.sqrt(s.w)[:, None]
        X = s.nodes(s.vert(s.qm)); hi = s.room; s.wall = (X[:, 0] < 1e-9) | (X[:, 1] < 1e-9) | (X[:, 0] > hi[0]-1e-9) | (X[:, 1] > hi[1]-1e-9)
        cnt = np.bincount(inv.ravel(), minlength=len(U)); skin = np.zeros(s.N, bool)                                      # sides with one triangle that aren't on the walls
        for j in np.flatnonzero(cnt == 1):
            q = np.r_[U[j], nn+j*(K-1)+np.arange(K-1)]
            if not s.wall[q].all(): skin[q] = True
        s.skin = np.flatnonzero(skin); fix = skin | s.wall; s.free = np.flatnonzero(~np.r_[fix, fix]); gd = np.concatenate([G, G+s.N], 1); b2 = gd.shape[1]; s.I = np.repeat(gd, b2, 1).ravel(), np.tile(gd, (1, b2)).ravel(); q_ = s.Q.shape[1]; gp = np.arange(len(T)*q_).reshape(len(T), q_); s.IB = np.repeat(gp, b2, 1).ravel(), np.tile(gd, (1, q_)).ravel(); s.m_ = len(T)*q_; s.ps = pypardiso.PyPardisoSolver(mtype=11); print(dict(test=test, point=point, dt=dt, tri=len(T), unknowns=len(s.free)+s.m_), flush=True)
    def vert(s, q):                                # corners at the body's pose q: stretched along x between walls and a band that rides, or turned with an angle that fades from r = 1.4 to 2.85
        p = s.p0.copy()
        if s.turn: y = p-s.qm[:2]; r = np.hypot(*y.T); a = (q[2]-s.qm[2])*np.clip((2.85-r)/1.45, 0, 1); c, z = np.cos(a), np.sin(a); p = s.qm[:2]+np.stack([c*y[:, 0]-z*y[:, 1], z*y[:, 0]+c*y[:, 1]], 1)
        else: x = p[:, 0]; c = s.qm[0]; p[:, 0] = x+(q[0]-c)*np.interp(x, [0, c-1.5, c+1.5, s.room[0]], [0, 1, 1, 0])
        return np.r_[p, p[s.e].mean(1)]
    def wind(s, q, z):                             # speed of the corners when the body is at q and moves at z: the exact one at the step's end, not way / step (on a turn a chord would blow a wind through the wall)
        p = s.p0
        if s.turn: y = p-s.qm[:2]; r = np.hypot(*y.T); a = z[2]*np.clip((2.85-r)/1.45, 0, 1); Y = s.vert(q)[:s.nc]-s.qm[:2]; w = a[:, None]*np.stack([-Y[:, 1], Y[:, 0]], 1)
        else: c = s.qm[0]; w = np.stack([z[0]*np.interp(p[:, 0], [0, c-1.5, c+1.5, s.room[0]], [0, 1, 1, 0]), 0*p[:, 0]], 1)
        return np.r_[w, w[s.e].mean(1)]
    def nodes(s, V): X = np.zeros((s.N, 2)); X[s.G] = np.einsum('na,ead->end', s.lN, V[s.T]); return X
    def rig(s, X, q): y = X[s.skin]-q[:2]; o = np.zeros((s.n2, 3)); o[s.skin, 0] = 1; o[s.skin+s.N, 1] = 1; o[s.skin, 2] = -y[:, 1]; o[s.skin+s.N, 2] = y[:, 0]; return o
    def step(s, t, old, b0, brings, wind, wv):     # -> u, force, rubbing power, M
        q = s.m['pose'](t); V = s.vert(q); a = V[s.T[:, 0]]; J = np.stack([V[s.T[:, 1]]-a, V[s.T[:, 2]]-a], 2); dt = J[:, 0, 0]*J[:, 1, 1]-J[:, 0, 1]*J[:, 1, 0]; assert dt.min() > 0, 'folded'; Ji = np.stack([np.stack([J[:, 1, 1], -J[:, 0, 1]], 1), np.stack([-J[:, 1, 0], J[:, 0, 0]], 1)], 1)/dt[:, None, None]; D = np.einsum('qrn,erd->eqdn', s.g, Ji); W = s.w[None]*dt[:, None]; n = s.f.shape[1]; N = s.N
        A = np.einsum('eq,eqdn,eqfm->edfnm', W, D, D, optimize=True); lap = A[:, 0, 0]+A[:, 1, 1]; Ke = np.zeros((len(s.T), 2*n, 2*n)); Me = s.rho*np.einsum('q,e,qn,qm->enm', s.w, dt, s.f, s.f); c = np.zeros((len(s.T), len(s.w), 2))
        if wind is not None: c = np.stack([wind[s.G+d*N]@s.f.T for d in (0, 1)], 2)-np.einsum('qa,ead->eqd', s.lin, wv[s.T])
        Ce = s.rho*np.einsum('eq,qn,eqd,eqdm->enm', W, s.f, c, D, optimize=True); Ve = Ke.copy()
        for i in range(2):
            for j in range(2): Ve[:, i*n:(i+1)*n, j*n:(j+1)*n] = A[:, j, i]+(lap if i == j else 0)
        Ke[:] = Ve
        for i in range(2): Ke[:, i*n:(i+1)*n, i*n:(i+1)*n] += b0/s.dt*Me+Ce
        sq = lambda E: sp.csr_matrix((E.ravel(), s.I), (s.n2, s.n2)); M1 = np.zeros_like(Ke); M1[:, :n, :n] = M1[:, n:, n:] = Me; Km, M, Vm = sq(Ke), sq(M1), sq(Ve); B = sp.csr_matrix((np.einsum('q,e,qr,eqdn->erdn', s.w, dt, s.Q, D, optimize=True).ravel(), s.IB), (s.m_, s.n2))
        X = s.nodes(V); Z = s.rig(X, q); ub = Z@s.m['rate'](t); f = s.free; rhs = M@brings/s.dt-Km@ub; g = -(B@ub); A0, Bf = Km[f][:, f], B[:, f]; d1 = 1/np.sqrt(A0.diagonal()); d2 = 1/np.sqrt(np.maximum(np.asarray(Bf.power(2)@d1**2).ravel(), 1e-300)); S1, S2 = sp.diags(d1), sp.diags(d2); H = sp.bmat([[S1@A0@S1, S1@Bf.T@S2], [S2@Bf@S1, None]]).tocsr(); nf = len(f); r = np.r_[d1*rhs[f], d2*g]
        while True:                                # the small number that lets the factor stand; the repeated correction takes it out again. Raised where the factor fails
            Y = (H+sp.diags(np.r_[np.zeros(nf), np.full(s.m_, -s.small)])).tocsr(); Y.sort_indices(); z = s.ps.solve(Y, r)
            for s.it in range(1, 40):
                dz = s.ps.solve(Y, r-H@z); z += dz; old, s.last = s.last, abs(dz[:nf]).max()/max(abs(z[:nf]).max(), 1e-300)
                if s.last < 1e-9 or s.it > 4 and s.last > .7*old: break
            if s.last < 1e-6: break
            s.ps.free_memory(everything=True); s.small *= 10; print('small', s.small, 'last', s.last, flush=True)
            if s.small > 1e-3: raise SystemExit('no solve')
        u = ub.copy(); u[f] = d1*z[:nf]; p = d2*z[nf:]; F = Z.T@(Km@u+B.T@p-M@brings/s.dt); s.ps.free_memory(everything=True); return u, F, float(u@(Vm@u)), .5*float(u@(M@u)), M, V
    def run(s, T, fault=0., out=None, say=10):
        dt = s.dt; u1 = np.zeros(s.n2); u2 = u1; L = []; E1 = 0.; t0 = time.time(); q = s.m['pose']
        for i in range(1, int(round(T/dt))+1):
            t = i*dt; W = s.wind(q(t), s.m['rate'](t)); two = s.order == 2 and i > 1
            if two: u, F, D, E, _, _ = s.step(t, None, 1.5, 2*u1*(1+fault)-.5*u2, 2*u1-u2, W)
            else:                                  # backward step; the wind is carried on from the last two flows
                w = u1 if i == 1 else 2*u1-u2
                for _ in range(1 if i > 1 else 4): u, F, D, E, _, _ = s.step(t, None, 1., u1*(1+fault), w, W); w = u
            u2, u1 = u1, u; L.append([t, *F, E, dt*float(F@s.m['rate'](t)), dt*D, E1*(1+fault)**2]); E1 = E 
            if i % say == 0 or i == 1: print('%.4f' % t, np.round(F, 4).tolist(), 'E %.5g' % E, 'last %.0e' % s.last, round(time.time()-t0), 's', '%.1f GiB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
            if out: z = np.array(L); np.savez(out, t=z[:, 0], F=z[:, 1:4], E=z[:, 4], W=z[:, 5], D=z[:, 6], H=z[:, 7], tri=len(s.T))
        return np.array(L)
if __name__ == '__main__':
    a = sys.argv[1:]; o = dict(v.split('=') for v in a[2:]); dt, f, most, order = float(o.get('dt', .0125)), float(o.get('f', 1)), float(o.get('most', .3)), int(o.get('order', 2)); os.makedirs('out', exist_ok=True); Flow(a[0], a[1], dt, f, most, order).run(float(o.get('T', 1)), float(o.get('fault', 0)), 'out/%s-%s-%g-%g-%g-%d%s' % (a[0], a[1], dt, f, most, order, '-fault' if 'fault' in o else ''))
