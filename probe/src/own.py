"""own.py SCENEFILE SCENE POINT key=value: a second truth. Quadratic speeds, linear continuous pressure, curved sides, mesh moved by a smooth map, second-order backward steps. Rigid (told, free) and soft bodies."""
import sys, json, os, time, resource, numpy as np, scipy.sparse as sp, triangle
from scipy.spatial import cKDTree
import scene10 as sc
try: import pypardiso
except ImportError: pypardiso = None
s6 = 15**.5; _p = lambda a, b: [[a, b, b], [b, a, b], [b, b, a]]
Q = np.array([[1/3]*3]+_p((9-2*s6)/21, (6+s6)/21)+_p((9+2*s6)/21, (6-s6)/21)); QW = np.array([.225]+[(155+s6)/1200]*3+[(155-s6)/1200]*3)/2
def shape(L):                                      # nodes: corners, then middles of 01 12 20; slopes by (xi, eta) with L = (1-xi-eta, xi, eta)
    a, b, c = np.moveaxis(L, -1, 0); z = 0*a; N = np.stack([a*(2*a-1), b*(2*b-1), c*(2*c-1), 4*a*b, 4*b*c, 4*c*a], -1)
    da = np.stack([4*a-1, z, z, 4*b, z, 4*c], -1); db = np.stack([z, 4*b-1, z, 4*a, 4*c, z], -1); dc = np.stack([z, z, 4*c-1, z, 4*b, 4*a], -1); return N, np.stack([db-da, dc-da], -1)
N7, D7 = shape(Q); mid = [(0, 1), (1, 2), (2, 0)]
rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
def dist(x, b, q): return np.hypot(*(x-q[:2]).T)-b['R'] if 'R' in b else sc._bd(x, b, q)
class Size:
    def __init__(s, d, q, f, lay, hc, film, g, hmax): s.__dict__.update(d=d, q=q, f=f, lay=lay, hc=hc, film=film, g=g, hmax=hmax); s.c = np.concatenate([sc.corners(b, p) for b, p in zip(d['bodies'], q) if 'box' in b] or [np.zeros((0, 2))])
    def __call__(s, x):
        W, H = s.d['room']; w = np.maximum(np.min([x[:, 0], W-x[:, 0], x[:, 1], H-x[:, 1]], 0), 0); D = np.array([abs(dist(x, b, p)) for b, p in zip(s.d['bodies'], s.q)]); h = np.minimum(s.hmax, np.minimum(s.lay+s.g*D.min(0), .06+s.g*w)); A = np.sort(np.concatenate([D, w[None]]), 0); h = np.minimum(h, s.film*(A[0]+A[1])+1e-6)
        # two walls never make a film: A holds one wall only
        for c in s.c: h = np.minimum(h, s.hc+s.g*np.hypot(*(x-c).T))
        return h*s.f
def outline(P, closed_fn, size):                    # points along a closed curve given by fine samples
    h = size(P); L = np.hypot(*np.diff(np.r_[P, P[:1]], axis=0).T); g = (1/h+1/np.roll(h, -1))/2*L; G = np.r_[0, np.cumsum(g)]; n = max(3, int(np.ceil(G[-1]))); return np.interp(np.arange(n)*G[-1]/n, G, np.arange(len(P)+1))
class Mesh:
    def __init__(s, d, q, geo, soft=False):
        size = Size(d, q, **geo); V, S, M, holes = [], [], [], []; n = 0; W, H = d['room']
        def seg(a, b): t = np.linspace(0, 1, 4001); P = a+(b-a)*t[:, None]; g = 1/size(P); G = np.r_[0, np.cumsum((g[1:]+g[:-1])/2*np.diff(t)*np.hypot(*(b-a)))]; k = max(2, int(np.ceil(G[-1]))); return a+(b-a)*np.interp(np.arange(k)*G[-1]/k, G, t)[:, None]
        poly = lambda C: np.concatenate([seg(a, b) for a, b in zip(C, np.roll(C, -1, 0))]); out = [poly(np.array([[0, 0], [W, 0], [W, H], [0, H]], float))]
        for b, p in zip(d['bodies'], q):
            if 'box' in b: out.append(poly(sc.corners(b, p)))
            else: a = np.linspace(0, 2*np.pi, 60001)[:-1]; k = outline(p[:2]+b['R']*np.stack([np.cos(a), np.sin(a)], 1), None, size); a = np.interp(k, np.arange(60001), np.linspace(0, 2*np.pi, 60001)); out.append(p[:2]+b['R']*np.stack([np.cos(a), np.sin(a)], 1))
        for i, P in enumerate(out): m = len(P); V.append(P); S.append(np.stack([np.arange(m), (np.arange(m)+1) % m], 1)+n); M.append(np.full(m, i+1)); n += m
        T = dict(vertices=np.concatenate(V), segments=np.concatenate(S), segment_markers=np.concatenate(M)[:, None], vertex_markers=np.concatenate(M)[:, None]); fl = ''
        if soft: T['regions'] = np.array([[.05, .05, 0, 0]]+[[*p[:2], i+1, 0] for i, p in enumerate(q)]); fl = 'A'
        else: T['holes'] = np.array([p[:2] for p in q], float)
        T = triangle.triangulate(T, 'pq30Q'+fl)
        for it in range(40):
            X, t = T['vertices'], T['triangles']; c = X[t]; e = c[:, 1:]-c[:, :1]; a = abs(e[:, 0, 0]*e[:, 1, 1]-e[:, 0, 1]*e[:, 1, 0])/2; h = np.minimum(size(c.mean(1)), 1.4*size(X)[t].min(1)); am = .5*h*h
            if (a <= am*1.03).all(): break
            T['triangle_max_area'] = np.where(a <= am, 2*a, np.maximum(am, a/8))[:, None]; T = triangle.triangulate({k: v for k, v in T.items() if k not in ('neighbors',)}, 'rpq30aQ'+fl)
        s.t = t = t.astype(int); s.nv = len(X); s.reg = np.rint(T['triangle_attributes'][:, 0]).astype(int) if soft else np.zeros(len(t), int)
        E = np.sort(np.concatenate([t[:, list(k)] for k in mid]), 1); U, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); s.edge = U; s.e = np.concatenate([t, inv.reshape(3, -1).T+s.nv], 1); s.N = s.nv+len(U); mk = T['vertex_markers'].ravel()
        s.X = np.concatenate([X, X[U].mean(1)]); sg = T['segments']; sm = T['segment_markers'].ravel(); key = {tuple(sorted(a)): m for a, m in zip(sg.tolist(), sm)}; s.on = np.r_[mk, [key.get(tuple(a), 0) for a in U.tolist()]].astype(int)
        for i, (b, p) in enumerate(zip(d['bodies'], q)):
            if 'R' in b: k = s.on == i+2; y = s.X[k]-p[:2]; s.X[k] = p[:2]+y*(b['R']/np.hypot(*y.T))[:, None]
        s.ne = len(t); s.wall = np.flatnonzero(s.on == 1); s.b = [np.flatnonzero(s.on == i+2) for i in range(len(q))]
        if soft: P = np.full((len(q)+1, s.nv), -1); n = 0; s.pt = np.empty((s.ne, 3), int)
        if soft:
            for r in range(len(q)+1): v = np.unique(t[s.reg == r]); P[r, v] = np.arange(len(v))+n; n += len(v); s.pt[s.reg == r] = P[r][t[s.reg == r]]
            s.np = n
        else: s.pt = t; s.np = s.nv
        s.curved = np.zeros(s.N, bool); s.curved[s.nv:] = s.on[s.nv:] > 1
        s.I = np.concatenate([s.e, s.e+s.N], 1); al = np.concatenate([s.I, s.pt+2*s.N], 1); s.al = al; n = 2*s.N+s.np; s.n = n; r = np.repeat(al, 15, 1).ravel(); c = np.tile(al, (1, 15)).ravel(); k = r*n+c; uk, s.inv = np.unique(k, return_inverse=True); s.inv = s.inv.ravel(); s.ci = uk % n; s.ip = np.r_[0, np.cumsum(np.bincount(uk//n, minlength=n))]
    def geo(s, X):
        x = X[s.e]; J = np.einsum('qnk,enc->eqck', D7, x); det = J[..., 0, 0]*J[..., 1, 1]-J[..., 0, 1]*J[..., 1, 0]; iJ = np.stack([np.stack([J[..., 1, 1], -J[..., 0, 1]], -1), np.stack([-J[..., 1, 0], J[..., 0, 0]], -1)], -2)/det[..., None, None]; return det*QW, np.einsum('qnk,eqkc->eqnc', D7, iJ), det
    def quality(s, X): x = X[s.t]; e = x-np.roll(x, 1, 1); a = (e[:, 0, 0]*e[:, 1, 1]-e[:, 0, 1]*e[:, 1, 0]); return a/(e**2).sum((1, 2))*2/3**.5       # 1 = even triangle
    def move(s, D):                                 # smooth displacement of all nodes from that of the skins D (N,2), nan where free
        x = s.X[s.t]; e1, e2 = x[:, 1]-x[:, 0], x[:, 2]-x[:, 0]; A = (e1[:, 0]*e2[:, 1]-e1[:, 1]*e2[:, 0]); G = np.stack([np.stack([x[:, 1, 1]-x[:, 2, 1], x[:, 2, 0]-x[:, 1, 0]], 1), np.stack([x[:, 2, 1]-x[:, 0, 1], x[:, 0, 0]-x[:, 2, 0]], 1), np.stack([x[:, 0, 1]-x[:, 1, 1], x[:, 1, 0]-x[:, 0, 0]], 1)], 1)/A[:, None, None]
        K = np.einsum('eic,ejc->eij', G, G); K = sp.csr_matrix((K.ravel(), (np.repeat(s.t, 3, 1).ravel(), np.tile(s.t, (1, 3)).ravel())), (s.nv, s.nv)); fx = np.isfinite(D[:s.nv, 0]); fr = np.flatnonzero(~fx); fi = np.flatnonzero(fx); O = D.copy(); O[fr] = solve(K[fr][:, fr], -K[fr][:, fi]@D[fi]); m = ~np.isfinite(D[s.nv:, 0]); O[s.nv:][m] = O[s.edge[m]].mean(1); return O
    def read(s, F, y):                              # value of node fields F at places y (inverse of the curved map by Newton)
        T = cKDTree(s.X[s.t].mean(1)); best = np.full(len(y), -9.); val = np.zeros((len(y), F.shape[1])); todo = np.arange(len(y))
        for k in (6, 24, 120, 600):
            if not len(todo): break
            _, c = T.query(y[todo], min(k, s.ne)); 
            for j in range(c.shape[1]):
                if not len(todo): break
                e = c[:, j]; x = s.X[s.e[e]]; z = np.full((len(e), 2), 1/3)
                for _ in range(5): N, D = shape(np.concatenate([1-z.sum(1, keepdims=True), z], 1)); r = np.einsum('pn,pnc->pc', N, x)-y[todo]; J = np.einsum('pnk,pnc->pck', D, x); dz = np.linalg.solve(J, r[..., None])[..., 0]; z = z-np.clip(dz, -1, 1)
                L = np.concatenate([1-z.sum(1, keepdims=True), z], 1); m = L.min(1); w = m > best[todo]; i = todo[w]; best[i] = m[w]; val[i] = np.einsum('pn,pnc->pc', shape(L[w])[0], F[s.e[e[w]]]); g = best[todo] < -1e-9; todo, c = todo[g], c[g]
        s.miss = float(-min(best.min(), 0)); return val
def solve(A, B):
    A = sp.csr_matrix(A); A.sort_indices()
    if pypardiso: P = pypardiso.PyPardisoSolver(mtype=11); x = P.solve(A, B); P.free_memory(everything=True); return x
    return sp.linalg.splu(A.tocsc()).solve(B)
import scipy.sparse.linalg
class Run:
    def __init__(s, d, rho, dt, geo, soft=None, mu=1., qmin=.3, reps=1, order=2, th=1.):
        s.d, s.rho, s.dt, s.g, s.soft, s.mu, s.qmin, s.order = d, rho, dt, geo, soft, d['mu']*mu, qmin, order; s.q = np.array(d['q0'], float); s.nb = len(s.q); s.fr = d['move']['kind'] == 'free' if not soft else False; s.m = Mesh(d, s.q, geo, bool(soft)); s.X = s.m.X; z = np.zeros((s.m.N, 2)); s.u, s.um, s.dm = z, z.copy(), z.copy(); s.t = 0.; s.k = 0; s.reb = 0; s.V = np.zeros((s.nb, 3)); s.Vm = s.V.copy(); s.qm = s.q.copy(); s.pr = None
        if s.fr: s.M = sc.mass(d, rho); s.F = sc.push(d, rho)
        elif not soft: s.pose, s.rate = sc.pose(d), sc.rate(d)
        if soft:
            m = s.m; s.sn = np.unique(m.e[m.reg > 0]); s.inn = np.zeros(m.N, bool); s.inn[s.sn] = True; X0 = m.X.copy(); c = s.q[0, :2]; k = m.reg > 0; w, g, _ = m.geo(X0); w, g = w[k], g[k]; G = soft['G']; gx, gy = g[..., 0], g[..., 1]; a = np.concatenate([gx, -gy], -1); b = np.concatenate([gy, gx], -1); Ke = G*np.einsum('eq,eqi,eqj->eij', w, a, a)+G*np.einsum('eq,eqi,eqj->eij', w, b, b); I = m.I[k]; s.Ks = sp.csr_matrix((Ke.ravel(), (np.repeat(I, 12, 1).ravel(), np.tile(I, (1, 12)).ravel())), (2*m.N, 2*m.N))
            # F = grad x: F00 = sum gx x, F11 = sum gy y, F01 = sum gy x, F10 = sum gx y
            s.x0 = X0; D = np.full((m.N, 2), np.nan); D[m.wall] = 0; D[s.sn] = 0
            if 'stretch' in soft: D[s.sn] = (X0[s.sn]-c)@np.array(soft['stretch']).T+c-X0[s.sn]
            if 'turned' in soft: D[s.sn] = (X0[s.sn]-c)@rot(soft['turned']).T+c-X0[s.sn]
            s.X = m.X = X0+m.move(D)
    def roll(s, q0, q1):                            # disc skins of a pair turn with the line of centres, else slide without turning
        B = s.d['bodies']
        if s.nb == 2 and all('R' in b for b in B): a, b = (np.arctan2(*(z[1, :2]-z[0, :2])[::-1]) for z in (q0, q1)); r = (b-a+np.pi) % (2*np.pi)-np.pi; return [r, r]
        return [q1[i, 2]-q0[i, 2] if 'box' in b else 0. for i, b in enumerate(B)]
    def skin(s, X, q0, q1, r=1.): D = np.full((s.m.N, 2), np.nan); D[s.m.wall] = 0; R = s.roll(q0, q1); [D.__setitem__(v, (X[v]-q0[i, :2])@rot(R[i]).T+q1[i, :2]-X[v]) for i, v in enumerate(s.m.b)]; return D
    def body(s, X, V, q, i): v = s.m.b[i]; y = X[v]-q[i, :2]; return V[i, :2]+V[i, 2]*np.stack([-y[:, 1], y[:, 0]], 1)
    def remesh(s):
        old = s.m; N = Mesh(s.d, s.q, s.g); v = old.read(np.concatenate([s.u, s.um, s.dm], 1), N.X); s.m = N; s.X = N.X; s.u, s.um, s.dm = v[:, :2], v[:, 2:4], v[:, 4:]; s.reb += 1
        for a in (s.u, s.um, s.dm): a[N.wall] = 0
        R = s.roll(s.qm, s.q)
        for i, w in enumerate(N.b): xm = (N.X[w]-s.q[i, :2])@rot(-R[i]).T+s.qm[i, :2]; s.dm[w] = N.X[w]-xm; s.u[w] = s.body(N.X, s.V, s.q, i); y = xm-s.qm[i, :2]; s.um[w] = s.Vm[i, :2]+s.Vm[i, 2]*np.stack([-y[:, 1], y[:, 0]], 1)
        # read speeds aren't free of divergence on the new mesh (a false kick of pressure at the next step): nearest field that is, skins held. The older flow belongs to the old places: x - dm
        for k, (X, a) in enumerate(((N.X, s.u), (N.X-s.dm, s.um))):
            r = s.system(X, 0*X, 0*X, a, 1.)
            if r is None: continue
            A, b = r; W, g, M, xx, yy, xy = s.aux; n = N.N; A = A-s.visc(N, xx, yy, xy); fx = np.zeros(N.n, bool); fx[N.wall] = fx[N.wall+n] = True; fx[2*n] = True
            for v in N.b: fx[v] = fx[v+n] = True
            fr = np.flatnonzero(~fx); x = np.r_[a[:, 0], a[:, 1], np.zeros(N.np)]; Af = A[fr]; x0 = x.copy(); x0[fr] = 0; x[fr] = solve(Af[:, fr], b[fr]-Af@x0); a[:] = np.stack([x[:n], x[n:2*n]], 1)
    def visc(s, m, xx, yy, xy): K = np.zeros((m.ne, 15, 15)); K[:, :6, :6] = 2*xx+yy; K[:, 6:12, 6:12] = 2*yy+xx; K[:, :6, 6:12] = xy.transpose(0, 2, 1); K[:, 6:12, :6] = xy; return sp.csr_matrix((np.bincount(m.inv, K.ravel(), len(m.ci)), m.ci, m.ip), (m.n, m.n))
    def system(s, X1, w, us, hist, al):
        m = s.m; W, g, det = m.geo(X1); 
        if det.min() <= 0: return None
        mu = np.where(m.reg > 0, 0., s.mu)[:, None]*W; gx, gy = g[..., 0], g[..., 1]; ro = s.rho*np.where(m.reg > 0, s.soft['ratio'] if s.soft else 1., 1.); M = np.einsum('eq,qi,qj->eij', W, N7, N7)*ro[:, None, None]; c = np.einsum('qn,enc->eqc', N7, (us-w)[m.e]); C = np.einsum('eq,qi,eqj->eij', W*ro[:, None], N7, np.einsum('eqc,eqjc->eqj', c, g)); C[m.reg > 0] = 0
        xx, yy, xy = (np.einsum('eq,eqi,eqj->eij', mu, a, b) for a, b in ((gx, gx), (gy, gy), (gx, gy))); K = np.zeros((m.ne, 15, 15)); A = al*M+C; K[:, :6, :6] = A+2*xx+yy; K[:, 6:12, 6:12] = A+2*yy+xx; K[:, :6, 6:12] = xy.transpose(0, 2, 1); K[:, 6:12, :6] = xy; B = np.concatenate([np.einsum('eq,qv,eqi->eiv', W, Q, gx), np.einsum('eq,qv,eqi->eiv', W, Q, gy)], 1); K[:, :12, 12:] = -B; K[:, 12:, :12] = -B.transpose(0, 2, 1)
        b = np.zeros(m.n); h = np.einsum('eij,ejc->eic', M, hist[m.e]); np.add.at(b, m.e, h[..., 0]); np.add.at(b, m.e+m.N, h[..., 1]); A = sp.csr_matrix((np.bincount(m.inv, K.ravel(), len(m.ci)), m.ci, m.ip), (m.n, m.n)); s.aux = (W, g, M, xx, yy, xy); return A, b
    def step(s):
        if s.soft: return s.soft_step()
        m, dt = s.m, s.dt; o2 = s.k > 0 and s.order == 2; t1 = s.t+dt; q1 = np.array(s.pose(t1)) if not s.fr else s.q+dt*(1.5*s.V-.5*s.Vm if o2 else s.V)
        for rep in range(25 if s.fr else 1):
            for tr in range(2):
                m = s.m; D = m.move(s.skin(s.X, s.q, q1)); X1 = s.X+D; ql = m.quality(X1)
                if ql.min() > s.qmin*s.q0min(m) or tr or s.k == 0: break
                s.remesh()
            if o2: al = 1.5/dt; hist = (2*s.u-.5*s.um)/dt; w = (1.5*D-.5*s.dm)/dt; us = 2*s.u-s.um
            else: al = 1/dt; hist = s.u/dt; w = D/dt; us = s.u
            r = s.system(X1, w, us, hist, al); assert r is not None, 'cell turned over'
            A, b = r; N = m.N; T = sp.lil_matrix((m.n, 3*s.nb))
            for i, v in enumerate(m.b): y = X1[v]-q1[i, :2]; T[v, 3*i] = 1; T[v+N, 3*i+1] = 1; T[v, 3*i+2] = -y[:, 1:]; T[v+N, 3*i+2] = y[:, :1]
            T = T.tocsr(); fx = np.zeros(m.n, bool); fx[m.wall] = fx[m.wall+N] = True; fx[2*N] = True
            for v in m.b: fx[v] = fx[v+N] = True
            fr = np.flatnonzero(~fx); Af = A[fr]
            if not s.fr: V1 = np.array(s.rate(t1)).ravel(); x = T@V1; x[fr] = solve(Af[:, fr], b[fr]-Af@x)
            else:
                mm = s.M.ravel(); P = sp.hstack([sp.eye(m.n, format='csr')[:, fr], T]).tocsr(); K = (P.T@A@P).tocsr(); nf = len(fr); K = K+sp.diags(np.r_[np.zeros(nf), al*mm]); hv = ((2*s.V-.5*s.Vm) if o2 else s.V).ravel()/dt; z = solve(K, P.T@b+np.r_[np.zeros(nf), mm*hv+np.array(s.F(t1)).ravel()]); x = P@z; V1 = z[nf:]
            Fb = T.T@(A@x-b); V1 = V1.reshape(-1, 3)
            if not s.fr: break
            qn = (4*s.q-s.qm+2*dt*V1)/3 if o2 else s.q+dt*V1; er = abs(qn-q1).max(); q1 = qn
            if er < 1e-7: break
        u1 = np.stack([x[:N], x[N:2*N]], 1); W, g, M, xx, yy, xy = s.aux; ue = u1[m.e]; gr = np.einsum('eqnc,end->eqcd', g, ue); sy = gr+gr.transpose(0, 1, 3, 2); E = .5*np.einsum('eic,eij,ejc->', ue, M, ue); ds = .5*s.mu*np.einsum('eq,eqcd->', W, sy**2)
        s.pr = x[2*N:]; s.um, s.u, s.dm = s.u, u1, D; s.Vm, s.V, s.qm, s.q = s.V, V1, s.q, q1; s.X = m.X = X1; s.t = t1; s.k += 1
        return dict(t=t1, F=Fb.tolist(), q=q1.ravel().tolist(), V=V1.ravel().tolist(), E=E, diss=ds*dt, work=float(Fb@V1.ravel())*dt, n=m.n, reb=s.reb, qual=float(ql.min()), miss=getattr(m, 'miss', 0.), gap=sc.gap(s.d, q1), **({'its': rep+1, 'left': er} if s.fr else {}))
    def q0min(s, m):
        if not hasattr(m, 'q0'): m.q0 = m.quality(m.X).min()
        return m.q0
    def soft_step(s, reps=4):
        m, dt = s.m, s.dt; o2 = s.k > 0; t1 = s.t+dt; N = m.N; n2 = 2*N; sn = s.sn; K = s.k and s.xm; x1 = s.X[sn]+dt*(1.5*s.u-.5*s.um if o2 else s.u)[sn]; so = s.soft
        for rep in range(reps):
            D = np.full((N, 2), np.nan); D[m.wall] = 0; D[sn] = x1-s.X[sn]; D = m.move(D); X1 = s.X+D
            if o2: al = 1.5/dt; hist = (2*s.u-.5*s.um)/dt; w = (1.5*D-.5*s.dm)/dt; us = 2*s.u-s.um; base = (4*s.X-s.xm)/3; be = 2*dt/3
            else: al = 1/dt; hist = s.u/dt; w = D/dt; us = s.u; base = s.X.copy(); be = dt
            r = s.system(X1, w, us, hist, al); assert r is not None, 'cell turned over'
            A, b = r; Kb = sp.block_diag([s.Ks, sp.csr_matrix((m.np, m.np))]).tocsr(); A = A+be*Kb; b = b-Kb@np.r_[base[:, 0], base[:, 1], np.zeros(m.np)]
            W, g, _ = m.geo(X1); k = m.reg > 0; I = W[k]; xq = np.einsum('qn,enc->eqc', N7, X1[m.e[k]]); Ar = I.sum(); c = np.einsum('eq,eqc->c', I, xq)/Ar; yq = xq-c; J = np.einsum('eq,eqc->', I, yq**2); G = np.zeros((m.n, 3)); ek = m.e[k]
            np.add.at(G[:, 0], ek, np.einsum('eq,qi->ei', I, N7)/Ar); G[N:n2, 1] = G[:N, 0]; np.add.at(G[:, 2], ek, -np.einsum('eq,eq,qi->ei', I, yq[..., 1], N7)/J); np.add.at(G[:, 2], ek+N, np.einsum('eq,eq,qi->ei', I, yq[..., 0], N7)/J)
            if 'push' in so: b = b+so['push'](s, t1, I, ek, N)
            told = [j for j in range(3) if so['drive'][j][0] == 'told']; 
            for j in range(3):
                if so['drive'][j][0] == 'given': b = b+G[:, j]*so['drive'][j][1](t1)
            fx = np.zeros(m.n, bool); fx[m.wall] = fx[m.wall+N] = True; fx[n2] = True
            fr = np.flatnonzero(~fx); Af = A[fr][:, fr]; nt = len(told); GG = sp.csr_matrix(G[fr][:, told]); Z = sp.bmat([[Af, -GG], [-GG.T, None]]) if nt else Af; z = solve(Z, np.r_[b[fr], [-so['drive'][j][1](t1) for j in told]]); x = np.zeros(m.n); x[fr] = z[:len(fr)]; u1 = np.stack([x[:N], x[N:n2]], 1); lam = np.zeros(3); lam[told] = z[len(fr):]; xn = base[sn]+be*u1[sn]; er = abs(xn-x1).max(); x1 = xn
            if er < 1e-8: break
        X1 = X1.copy(); X1[sn] = x1; _, g0, _ = m.geo(s.x0); F = np.einsum('eqnc,end->eqdc', g0[k], X1[ek]); dF = F[..., 0, 0]*F[..., 1, 1]-F[..., 0, 1]*F[..., 1, 0]; xv = np.r_[X1[:, 0], X1[:, 1]]; El = .5*xv@(s.Ks@xv); W, g, M, *_ = s.aux; ue = u1[m.e]; ek2 = .5*np.einsum('eic,eij,ejc->e', ue, M, ue); gr = np.einsum('eqnc,end->eqcd', g, ue); sy = gr+gr.transpose(0, 1, 3, 2); ds = .5*s.mu*np.einsum('eq,eqcd->', W[~k], sy[~k]**2); vm = [float(x@G[:, j]) for j in range(3)]; mm = s.rho*so['ratio']*Ar
        s.xm = s.X; s.um, s.u, s.dm = s.u, u1, D; s.X = m.X = X1; s.t = t1; s.k += 1; v0 = getattr(s, 'v0', [0, 0, 0]); vm1 = getattr(s, 'vm1', [0, 0, 0]); acc = [(1.5*a-2*b_+.5*c_)/dt if o2 else (a-b_)/dt for a, b_, c_ in zip(vm, v0, vm1)]; s.vm1, s.v0 = v0, vm
        return dict(t=t1, drive=lam.tolist(), P=[lam[0]-mm*acc[0], lam[1]-mm*acc[1]], V=vm, c=c.tolist(), E=float(ek2.sum()), Es=float(El), diss=ds*dt, det=[float(dF.min()), float(dF.max())], area=float(Ar), its=rep+1, left=float(er), n=m.n, corners=X1[[int(np.argmin(np.hypot(*(s.x0-p).T))) for p in (sc.corners(s.d['bodies'][0], s.q[0]) if 'box' in s.d['bodies'][0] else s.q[:1, :2]+[[0, -s.d['bodies'][0]['R']]])]].tolist())
def soft_scene(e, com, rho=None):                   # scene words of the soft file -> mine
    b = e['rest']; body = {'R': b['R']} if b['kind'] == 'disc' else {'box': [b['w'], b['h']]}; rp = lambda t: sc.ramp(t)[1]; D = []
    for k in ('x', 'y', 'turn'):
        w = str(e.get('drive', {}).get(k, 'free')).split(' ', 1)
        if w[0] == 'free': D.append(('free',)); continue
        a = w[1].replace(' ', ''); f = (lambda t, a=a: float(a)) if 'r(t)' not in a else (lambda t, a=float(a.replace('*r(t)', '').replace('r(t)', '1')): a*rp(t)); D.append((w[0], f))
    s = dict(G=e['G'], ratio=1., drive=D)
    if 'stretch_at_start' in e: s['stretch'] = e['stretch_at_start']
    if 'turned' in e: s['turned'] = e['turned']
    return dict(room=com['room'], mu=1., bodies=[body], q0=[[*e['middle'], 0.]], T=e['T'], move=dict(kind='soft')), s, e['density']
def main(a):
    o = dict(v.split('=', 1) for v in a[3:]); A = json.load(open(a[0])); dt = float(o.pop('dt', .0125)); f = float(o.pop('f', 1)); mu = float(o.pop('mu', 1)); tag = o.pop('out', '-'.join(a[1:]).replace('=', '')); hard = a[2] == 'HARD'; geo = dict(f=f, lay=.01 if hard else .02, hc=.0008 if hard else .0015, film=.3, g=.25, hmax=.35); geo.update({k[2:]: float(o.pop(k)) for k in list(o) if k.startswith('g_')}); soft = None
    if 'scenes' in A: d, soft, rho = soft_scene(A['scenes'][a[1]], A['common'])
    else: d = dict(A[a[1]], name=a[1]); rho = d['rho'][a[2]] if a[2] != 'REST' else 0.
    T = float(o.pop('T', d['T'])); s = Run(d, rho, dt, geo, soft, mu, qmin=float(o.pop('qmin', .45))); assert not o, o; os.makedirs('out', exist_ok=True); R = []; t0 = time.time(); n = int(round(T/dt))
    for k in range(n):
        r = s.step(); R.append(r)
        if k < 3 or k % 10 == 9 or k == n-1: print(tag, k+1, '%.4f' % r['t'], *(['F', np.round(r['F'], 3).tolist()] if 'F' in r else ['drive', np.round(r['drive'], 2).tolist(), 'P', np.round(r['P'], 2).tolist(), 'V', np.round(r['V'], 4).tolist(), 'det', np.round(r['det'], 3).tolist(), 'left %.0e' % r['left']]), 'n', r['n'], 'reb', s.reb, 'sec %.0f GB %.2f' % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True); json.dump(R, open('out/%s.json' % tag, 'w'))
if __name__ == '__main__': main(sys.argv[1:])
