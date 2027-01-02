"""se.py: plane flow round one or two discs in a room, bodies told or free. Curved four-sided elements of degree N (speeds), N-1 (pressure, continuous), one layout that follows
the bodies smoothly and is never rebuilt; variable-step two-step backward rule at the nodes; numpy, scipy, MKL Pardiso if there.
python se.py SCENE POINT key=value ...   mode=march|one   N=8 dt=.005 c=.08 (free: share of the gap closed a step) mu=1.01 (planted) scenes=scenes.json tag="""
import sys, json, os, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scene10 as sc
from scipy.spatial import cKDTree
from numpy.polynomial import legendre as L
try: import pypardiso
except ImportError: pypardiso = None
def gll(n):
    c = np.zeros(n+1); c[n] = 1; return np.r_[-1., np.sort(L.legroots(L.legder(c)).real), 1.]
def lag(x, z):                                      # values and slopes at z of the polynomials on nodes x
    V = L.legvander(x, len(x)-1); I = np.linalg.inv(V); D = np.stack([L.legval(z, L.legder(np.eye(len(x))[k])) if k else 0*z for k in range(len(x))], 1); return L.legvander(z, len(x)-1)@I, D@I
class Lay:                                          # blocks: (function of (a, b) in [0,1]^2 and places, edges in a, edges in b)
    def __init__(s, d, N, lay='F', ref=1, rot=0.):
        s.d, s.N, s.rot = d, N, rot; s.R = [b['R'] for b in d['bodies']]; s.n = len(s.R); s.W, s.H = d['room']; q0 = np.array(d['q0'], float)
        g = lambda e: np.array(e, float)
        s.sh = g([0, .03, .1, .25, .55, 1]) if lay == 'F' else g([0, .008, .025, .07, .18, .45, 1]); s.et = g([0, .2, .8, 1]) if lay == 'F' else g([0, .06, .25, .75, .94, 1])
        if lay == 'G': s.et = g([0, .3, .6, .85, .94, .98, 1])       # one disc far from the floor: fine at the disc
        if ref > 1: f = lambda e: np.sort(np.r_[e, (e[1:]+e[:-1])/2]); s.sh, s.et = f(s.sh), f(s.et)
        s.nf, s.no, s.nm = (14 if getattr(s, 'soft', 0) else 12)*ref, 8*ref, len(s.et)-1; s.nw = 3*ref+1; s.ye = .7*min(s.R)
        if s.n == 2:
            s.beta = .45; s.tw = 0.; s.rc = s.R[0]+s.R[1]; m = np.array([s.W, s.H])/2; g0 = np.hypot(*(q0[1]-q0[0])[:2])-s.rc; c0, _ = s.mid(q0); s.rc += g0/2+.3*(min(c0[0], s.W-c0[0], c0[1], s.H-c0[1])-s.rc-g0/2); s.corner_blocks(q0)
        x = gll(N); s.x = x; s.build(q0)
    def frame(s, q): e = q[1, :2]-q[0, :2]; l = np.hypot(*e); e = e/l; return e, np.array([-e[1], e[0]]), l-s.R[0]-s.R[1]
    def mid(s, q): e, n, g = s.frame(q); return q[0, :2]+e*(s.R[0]+g/2+s.R[1]-s.R[0]), e
    def film(s, a, g, Re): ys = np.sqrt(2*Re*g); k = np.arcsinh(s.ye/ys); return ys*np.sinh(k*(2*a-1))
    def psi(s, q):                                  # angles of the element edges on the circle, anticlockwise from the lower side of the way 1 -> 2: body 2's outer arc, upper mouth, body 1's, lower mouth
        e, n, g = s.frame(q); f = np.arctan2(e[1], e[0]); f = f+s.tw; b = s.beta; p = np.pi/2; return f+np.r_[np.linspace(-p+b, p-b, s.no+1), p-b+2*b*s.et[1:], np.linspace(p+b, 3*p-b, s.no+1)[1:], 3*p-b+2*b*s.et[1:]]
    def corner_blocks(s, q0):
        s.tw = s.rot/2; P = s.psi(q0); s.tw = 0.; c, _ = s.mid(q0); s.ci = []   # corners' elements chosen for the middle of the turn of the line of centres
        for X in ((s.W, s.H), (0, s.H), (0, 0), (s.W, 0)):
            a = np.arctan2(X[1]-c[1], X[0]-c[0]); D = (P[:-1]-a+np.pi) % (2*np.pi)-np.pi; k = int(np.argmin(abs(D))); s.ci.append(k)
        assert len(set(s.ci)) == 4, s.ci
    def rect(s, k, t):                              # point on the walls for element k of the circle, local t: from corner to corner evenly
        M = 2*s.no+2*s.nm; C = np.array([(s.W, s.H), (0, s.H), (0, 0), (s.W, 0)], float); o = np.zeros((len(t), 2))
        for j in range(4):
            a, b = s.ci[j], s.ci[(j+1) % 4]; m = (b-a) % M; i = (k-a) % M
            if i < m: w = (i+t)/m; return C[j]*(1-w)[:, None]+C[(j+1) % 4]*w[:, None]
    def points(s, q):                               # (elements, (N+1)^2, 2): first index along, second across
        t = (s.x+1)/2; T = len(t); out = []; put = lambda P: out.append(P.reshape(-1, 2))
        def quad(f, A, B):
            for a0, a1 in zip(A[:-1], A[1:]):
                for b0, b1 in zip(B[:-1], B[1:]): put(f(a0+(a1-a0)*t, b0+(b1-b0)*t))
        lin = lambda P, Q, b: P[:, None]*(1-b)[None, :, None]+Q[:, None]*b[None, :, None]
        U = np.linspace(0, 1, s.nf+1); D = lambda a: np.stack([np.cos(a), np.sin(a)], -1)
        if s.n == 2:
            R1, R2 = s.R; e, n, g = s.frame(q); f = np.arctan2(e[1], e[0]); c1, c2 = q[0, :2], q[1, :2]; Re = R1*R2/(R1+R2); c0, _ = s.mid(q); t1 = t2 = np.arcsin(.7); y = lambda a, R: (lambda z: z*(1+(.7*R/s.ye-1)*(z/s.ye)**2))(s.film(a, g, Re))
            quad(lambda a, b: lin(c1+R1*D(f+np.arcsin(y(a, R1)/R1)), c2+R2*D(f+np.pi-np.arcsin(y(a, R2)/R2)), b), U, s.et)
            P = s.psi(q); nn = len(P)-1; E = lambda sg, w: (1-w)[:, None]*(c1+R1*D(f+sg*t1))+w[:, None]*(c2+R2*D(f+np.pi-sg*t2))
            for k in range(nn):
                C = lambda a: c0+s.rc*D(P[k]+(P[k+1]-P[k])*a)
                if k < s.no: S = lambda a: c2+R2*D(f+np.pi+t2+(2*np.pi-2*t2)*(k+a)/s.no)
                elif k < s.no+s.nm: i = k-s.no; S = lambda a, i=i: E(1, 1-(s.et[i]+(s.et[i+1]-s.et[i])*a))
                elif k < 2*s.no+s.nm: i = k-s.no-s.nm; S = lambda a, i=i: c1+R1*D(f+t1+(2*np.pi-2*t1)*(i+a)/s.no)
                else: i = k-2*s.no-s.nm; S = lambda a, i=i: E(-1, s.et[i]+(s.et[i+1]-s.et[i])*a)
                for b0, b1 in zip(s.sh[:-1], s.sh[1:]): put(lin(S(t), C(t), b0+(b1-b0)*t))
                w = np.r_[0, np.linspace(0, 1, s.nw)[1:-1], .93, 1]; 
                for b0, b1 in zip(w[:-1], w[1:]): put(lin(C(t), s.rect(k, t), b0+(b1-b0)*t))
        else:
            R, = s.R; c = q[0, :2]; g = c[1]-R; W, H = s.W, s.H; te = np.arcsin(s.ye/R); y = lambda a: s.film(a, g, R); yr = 1.2; p = np.pi/2
            quad(lambda a, b: lin(np.stack([c[0]+y(a), 0*a], 1), c+R*D(-p+np.arcsin(y(a)/R)), b), U, s.et)
            B = np.r_[s.sh*.45, .7, .95, 1]
            for sg, X in ((1, W), (-1, 0.)):
                E = c+R*D(-p+sg*te); E0 = np.array([c[0]+sg*s.ye, 0.])
                quad(lambda a, b: lin(E0*(1-a)[:, None]+E*a[:, None], np.stack([X+0*a, yr*a], 1), b), s.et, B)
            C = np.array([(W, yr), (W, H), (0, H), (0, yr)]); ns = [3*(s.no//8), 4*(s.no//8), 3*(s.no//8)]; nt = sum(ns); lo = 0
            for j, m in enumerate(ns):
                for i in range(m):
                    ang = lambda a, k=lo+i: -p+te+(2*np.pi-2*te)*(k+a)/nt; w = (i+t)/m; Q = C[j]*(1-w)[:, None]+C[j+1]*w[:, None]
                    for b0, b1 in zip(B[:-1], B[1:]): put(lin(c+R*D(ang(t)), Q, b0+(b1-b0)*t))
                lo += m
        return np.array(out)
    def build(s, q0):
        N, x = s.N, s.x; X = s.points(q0); ne = len(X); P = X.reshape(-1, 2); tr = cKDTree(P); pr = tr.query_pairs(1e-9, output_type='ndarray'); n, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), (len(P),)*2), directed=False)
        s.con = lab.reshape(ne, -1); s.nv = n; xp = gll(N-1); z, w = L.leggauss(N+2); A, dA = lag(x, z); B, _ = lag(xp, z); s.w = np.outer(w, w).ravel()
        s.V = np.einsum('qi,rj->qrij', A, A).reshape(len(s.w), -1); s.Va = np.einsum('qi,rj->qrij', dA, A).reshape(len(s.w), -1); s.Vb = np.einsum('qi,rj->qrij', A, dA).reshape(len(s.w), -1); s.Q = np.einsum('qi,rj->qrij', B, B).reshape(len(s.w), -1)
        I, _ = lag(x, xp); s.toP = np.einsum('pi,rj->prij', I, I).reshape(-1, (N+1)**2); XP = np.einsum('pi,eid->epd', s.toP, X).reshape(-1, 2); pr = cKDTree(XP).query_pairs(1e-9, output_type='ndarray'); m, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), (len(XP),)*2), directed=False); s.cop = lab.reshape(ne, -1); s.np = m
        s.pos = np.zeros((n, 2)); s.pos[s.con.ravel()] = P; s.sk = [np.flatnonzero(abs(np.hypot(*(s.pos-q0[i, :2]).T)-s.R[i]) < 1e-9) for i in range(s.n)]; Y = s.pos; s.wall = np.flatnonzero((Y[:, 0] < 1e-9) | (Y[:, 0] > s.W-1e-9) | (Y[:, 1] < 1e-9) | (Y[:, 1] > s.H-1e-9)); s.ne = ne
    def nodes(s, q): X = s.points(q); o = np.zeros((s.nv, 2)); o[s.con.ravel()] = X.reshape(-1, 2); return o
def turn(d):
    if d['move']['kind'] == 'free' or len(d['bodies']) < 2: return 0.
    a = [(lambda e: np.arctan2(e[1], e[0]))((q[1]-q[0])[:2]) for q in (sc.pose(d)(0.), sc.pose(d)(d['T']))]; return (a[1]-a[0]+np.pi) % (2*np.pi)-np.pi
class Flow:
    def __init__(s, lay, rho, mu, nop=False):
        s.l, s.rho, s.mu, s.nop = lay, rho, mu, nop; l = lay; n, m = l.nv, l.np; c = l.con; nl = c.shape[1]; s.nt = 2*n+m; dof = np.concatenate([c, c+n, l.cop+2*n], 1); s.dof = dof; k = dof.shape[1]; s.ii = np.repeat(dof, k, 1).ravel(); s.jj = np.tile(dof, (1, k)).ravel(); s.nl = nl
        fix = np.zeros(s.nt, bool); fix[l.wall] = fix[l.wall+n] = True; s.skin = np.concatenate(l.sk); fix[s.skin] = fix[s.skin+n] = True; fix[2*n] = True; s.free = np.flatnonzero(~fix); s.nf = len(s.free); s.solver = None
    def geo(s, X):
        l = s.l; Xe = X[l.con]; a = np.einsum('qi,eid->eqd', l.Va, Xe); b = np.einsum('qi,eid->eqd', l.Vb, Xe); J = a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]; assert (J*np.sign(J[:, :1]) > 0).all(), 'folded'
        dx = (b[..., 1, None]*l.Va-a[..., 1, None]*l.Vb)/J[..., None]; dy = (-b[..., 0, None]*l.Va+a[..., 0, None]*l.Vb)/J[..., None]; return abs(J)*l.w, dx, dy
    def matrix(s, X, a0, c):                        # a0: factor of the new speed in the rate; c: carrying speed less the mesh's, at nodes
        l = s.l; w, dx, dy = s.geo(X); s.wq = w; V = l.V; nl = s.nl; ne = l.ne; T = lambda A, B: np.matmul((A*w[..., None]).transpose(0, 2, 1), B); Vb = np.broadcast_to(V, dx.shape); mu, rho = s.mu, s.rho
        xx, yy, xy = T(dx, dx), T(dy, dy), T(dx, dy); s.Me = rho*T(Vb, Vb); C = a0*s.Me
        if c is not None and rho: cq = np.einsum('qi,eid->eqd', V, c[l.con]); C = C+rho*T(Vb, cq[..., 0, None]*dx+cq[..., 1, None]*dy)
        Qb = np.broadcast_to(l.Q, (ne,)+l.Q.shape); px, py = -T(dx, Qb), -T(dy, Qb); np_ = l.Q.shape[1]; k = 2*nl+np_; K = np.zeros((ne, k, k)); i, j, p = slice(0, nl), slice(nl, 2*nl), slice(2*nl, k)
        K[:, i, i] = mu*(2*xx+yy)+C; K[:, j, j] = mu*(xx+2*yy)+C; K[:, i, j] = mu*xy.transpose(0, 2, 1); K[:, j, i] = mu*xy; K[:, i, p] = px; K[:, j, p] = py; K[:, p, i] = px.transpose(0, 2, 1); K[:, p, j] = py.transpose(0, 2, 1); s.xy = (dx, dy)
        return sp.csr_matrix((K.ravel(), (s.ii, s.jj)), (s.nt, s.nt))
    def skinmap(s, q, X):                           # skin speeds from the bodies' (x, y, turn)
        l = s.l; n = l.nv; r, c, v = [], [], []
        for i, k in enumerate(l.sk): d = X[k]-q[i, :2]; o = np.ones(len(k)); r += [k, k+n, k, k+n]; c += [0*k+3*i, 0*k+3*i+1, 0*k+3*i+2, 0*k+3*i+2]; v += [o, o, -d[:, 1], d[:, 0]]
        return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (s.nt, 3*l.n))
    def lin(s, A, B):
        if pypardiso:
            if s.solver is None: s.solver = pypardiso.PyPardisoSolver()
            A = A.tocsr(); A.sort_indices(); s.solver.factorize(A); return s.solver.solve(A, B).reshape(B.shape)
        return sla.splu(A.tocsc()).solve(B)
    def solve(s, K, rhs, G, told=None, Mb=None, fb=None):
        """told: (3n,) speeds, or free: Mb (3n,) mass x a0, fb: load less old share. Returns full u, speeds, force the bodies put into the water"""
        f = s.free; KG = K@G; B = np.column_stack([rhs[f], KG[f].toarray()]); Z = s.lin(K[f][:, f], B); U0 = np.zeros((s.nt, B.shape[1])); U0[f, 0] = Z[:, 0]; U0[f, 1:] = -Z[:, 1:]; U0[:, 1:] += G.toarray()
        R = G.T@(K@U0); R[:, 0] -= G.T@rhs; s.R = R[:, 1:]
        if told is None: told = np.linalg.solve(np.diag(Mb)+R[:, 1:], fb-R[:, 0])
        return U0[:, 0]+U0[:, 1:]@told, told, R[:, 0]+R[:, 1:]@told
def coef(dt, dto):                                  # new, old, older factors of the rate; and carrying forward to the new time
    if dto is None: return (1/dt, -1/dt, 0.), (1., 0.)
    z = dt/dto; return ((1+2*z)/(1+z)/dt, -(1+z)/dt, z*z/(1+z)/dt), (1+z, -z)
def march(d, rho, o):
    N = int(o.get('N', 8)); L_ = Lay(d, N, o.get('lay', 'H' if rho > 500 else 'F'), int(o.get('ref', 1)), rot=float(o.get('rot', turn(d)))); mu = d['mu']*float(o.get('mu', 1)); F = Flow(L_, rho, mu); n = L_.nv; dt0 = float(o.get('dt', .005)); T = float(o.get('T', d['T'])); c = float(o.get('c', .08)); fr = d['move']['kind'] == 'free'; kk = int(o.get('it', 2))
    q = np.array(d['q0'], float); nb = L_.n; P, Rr = (None, None) if fr else (sc.pose(d), sc.rate(d)); M = sc.mass(d, rho).ravel() if fr else None; push = sc.push(d, rho) if fr else None
    X = L_.nodes(q); u = np.zeros(F.nt); V = np.zeros(3*nb); uo = qo = Xo = Vo = dto = None; t = 0.; log = []; t00 = time.time(); stop = float(o.get('stop', 0)); 
    while t < T-1e-12:
        g = min(sc.gap(d, q)); dt = dt0*(.1 if t < .3*dt0 else .4 if t < 1.5*dt0 else 1)
        if dto: dt = min(dt, 1.6*dto)
        def close(dt): return g-min(sc.gap(d, P(min(t+dt, T)) if not fr else q+dt*V.reshape(-1, 3)))
        kc = 0
        while abs(close(dt)) > c*g and kc < 40: dt *= .8; kc += 1
        for tg in d.get('stops', []):
            if t < tg-1e-12 and t+dt > tg-1e-9: dt = tg-t
        dt = min(dt, T-t); t1 = t+dt; (a0, a1, a2), (e1, e2) = coef(dt, dto)
        old = lambda x, y: a1*x+(a2*y if a2 else 0); ext = lambda x, y: e1*x+(e2*y if e2 else 0)
        V1 = ext(V, Vo) if fr else Rr(t1).ravel(); q1 = -(old(q, qo)-V1.reshape(-1, 3))/a0 if fr else P(t1); cu = ext(u, uo); xo = ro = None; its = 0
        if fr:
            while min(sc.gap(d, q1)) < .3*g: q1 = (q1+q)/2
        for it in range(25 if fr else kk):
            its += 1; X1 = L_.nodes(q1); wm = a0*X1+old(X, Xo); cc = np.stack([cu[:n], cu[n:2*n]], 1)-wm; K = F.matrix(X1, a0, cc); G = F.skinmap(q1, X1); up = old(u, uo); rhs = np.zeros(F.nt); e = -np.einsum('eij,ejd->eid', F.Me, np.stack([up[:n], up[n:2*n]], 1)[L_.con]); np.add.at(rhs, L_.con, e[..., 0]); np.add.at(rhs, L_.con+n, e[..., 1])
            if not fr: u1, _, Fo = F.solve(K, rhs, G, told=V1)
            else: u1, V1, Fo = F.solve(K, rhs, G, Mb=M*a0, fb=push(t1).ravel()-M*old(V, Vo))
            du = abs(u1[:2*n]-cu[:2*n]).max(); cu = u1
            if fr:
                rs = -(old(q, qo)-V1.reshape(-1, 3))/a0-q1; er = abs(rs).max()/min(g, .1)
                if er < 1e-6 and du < 1e-4: break
                if xo is None: y = q1+rs
                else: dr = rs-ro; th = (rs*dr).sum()/max((dr*dr).sum(), 1e-300); y = q1+rs-th*(q1-xo+dr)
                xo, ro = q1, rs
                while min(sc.gap(d, y)) < .2*g: y = (y+q1)/2
                q1 = y
        k0 = lambda v: .5*sum((v[j*n:(j+1)*n][L_.con]*np.einsum('eij,ej->ei', F.Me, v[j*n:(j+1)*n][L_.con])).sum() for j in (0, 1))
        uo, u, qo, q, Xo, X, Vo, V, dto, t = u, u1, q, q1, X, X1, V, V1, dt, t1; ke = k0(u); r = F.R
        log.append(dict(t=t, dt=dt, gap=min(sc.gap(d, q)), F=Fo.tolist(), q=q.ravel().tolist(), V=V.tolist(), its=its, du=du, ke=ke, bke=.5*float((M*V*V).sum()) if fr else 0.))
        if len(log) % 20 == 0: print('%4d t %.5f dt %.2e gap %.3e its %d du %.1e F %s %.0fs' % (len(log), t, dt, log[-1]['gap'], its, du, np.round(Fo, 3).tolist(), time.time()-t00), flush=True); save(o, log)
        if stop and log[-1]['gap'] < stop: break
    save(o, log); return log
def save(o, log): os.makedirs('out', exist_ok=True); json.dump(log, open('out/%s.json' % o['tag'], 'w'))
def one(d, rho, o):                                 # one plain step from rest at a place: matrix of forces by unit speeds
    N = int(o.get('N', 8)); L_ = Lay(d, N, o.get('lay', 'F'), int(o.get('ref', 1))); F = Flow(L_, rho, d['mu']*float(o.get('mu', 1))); q = np.array(d['q0'], float); X = L_.nodes(q); K = F.matrix(X, 1/float(o.get('dt', .05)) if rho else 0., None); G = F.skinmap(q, X); F.solve(K, np.zeros(F.nt), G, told=np.zeros(3*L_.n)); return F.R, F
if __name__ == '__main__':
    nm, pt = sys.argv[1:3]; o = dict(a.split('=') for a in sys.argv[3:]); d = sc.load(nm, o.get('scenes')); pf = float(o.get('pf', 1)); sy = float(o.get('sy', 0)); rho = 0. if pt == 'REST' else d['rho'][pt]; d['q0'][-1][1] += sy
    if pf != 1: d['move']['push_per_density'] = (pf*np.array(d['move']['push_per_density'])).tolist()
    o.setdefault('tag', nm+'_'+pt+''.join('_%s%s' % (k, v) for k, v in o.items() if k != 'scenes'))
    if o.get('mode') == 'one':
        out = {}
        for t in [float(x) for x in o.get('at', '0').split(',')]:
            if d['move']['kind'] != 'free': d['q0'] = sc.pose(d)(t).tolist() if t else d['q0']
            R, F = one(d, rho, o); out[t] = R.tolist(); print(nm, pt, t, 'unknowns', F.nf, 'gap', sc.gap(d, np.array(d['q0'])), 'diag', np.diag(R).tolist(), 'symmetry', float(abs(R-R.T).max()/abs(R).max()), flush=True)
        os.makedirs('out', exist_ok=True); json.dump(out, open('out/%s.json' % o['tag'], 'w'))
    else: march(d, rho, o)
