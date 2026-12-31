"""body.py: a round SOFT body: inside it the matter resists with K times the water's friction (one step of an elastic body: K = stiffness x step), its table is free inside and in the coat, no motion is told.
psi = S inside the true skin; w S + g T + w0 T0 in the water. Pushed by body forces: x, y, turning, squeezing. Read: work per time P = b.x for each push.
python body.py gap=..,N=..,K=50,inner=6,two=1 (0: no second table, planted)"""
import sys, json, time, math, resource, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
import skin
from skin import R, PI, ROOM, Grid
from soft import Soft
class Body(Soft):
    def __init__(s, gap, K=50., inner=6, two=1, rb=1., **k): s.K_, s.inner, s.two, s.rb = K, int(inner), two, rb; k.setdefault('var', 'C'); super().__init__(gap, **k); s.o.update(K=K, inner=inner, two=two)
    def nmot(s): return s.Gf.n
    def grid(s, c, N, rs, t):
        g, rim = super().grid(c, N, rs, t); m = len(rs); n = s.inner; h = np.linspace(0, 1, n+1)[1:]; fr = 1-h[:-1]**1.5; nv = len(g.V); V = [g.V]+[c+f*s.X for f in fr]+[c[None]]; I = lambda i, j: np.where(j == 0, (i % N)*m, nv+(j-1)*N+i % N); T = []; i = np.arange(N)
        for j in range(n-1): j_ = np.full(N, j); a, b, d, e = I(i, j_), I(i+1, j_), I(i+1, j_+1), I(i, j_+1); f = ((i+j) % 2 == 0); T += [np.stack([a, b, np.where(f, d, e)], 1), np.stack([np.where(f, a, b), d, e], 1)]
        j_ = np.full(N, n-1); T.append(np.stack([I(i, j_), I(i+1, j_), np.full(N, nv+(n-1)*N)], 1)); s.Ti = np.concatenate(T); V = np.concatenate(V); z = V[s.Ti]; o = (z[:, 1, 0]-z[:, 0, 0])*(z[:, 2, 1]-z[:, 0, 1])-(z[:, 1, 1]-z[:, 0, 1])*(z[:, 2, 0]-z[:, 0, 0]); s.Ti[o < 0] = s.Ti[o < 0][:, ::-1]; assert abs(o).min() > 0
        s.nc = len(g.T); s.Gf = Grid(V, np.concatenate([g.T, s.Ti])); return g, rim
    def mdof(s, k, q, nq): return nq+s.Gf.dof[q//3]
    def lift(s, x, k, N, q): return N
    def strips(s):                                 # slivers between the chord and the true skin, of the coat's parts
        W, m = [], []
        for i, P in enumerate(s.G[0].parts()):
            r = np.hypot(*(P-s.c[0]).T)
            if r.min() < s.Rm*1.0001: l = []; s.inside = True; s.wedges([tuple(z) for z in P], 0, W, l); m += [i]*len(l)
        s.inside = False; return np.array(W), np.array(m)
    inside = False
    def wedges(s, P, k, out, tag):
        if not s.inside: return super().wedges(P, k, out, tag)
        c = s.c[k]; X = np.array(P)-c; q = X.mean(0); t0 = math.atan2(q[1], q[0]); ang = [(math.atan2(y, x)-t0+PI) % (2*PI)-PI for x, y in X]; S = []; br = set(ang)
        for i in range(len(P)):
            j = (i+1) % len(P); a, b = ang[i], ang[j]
            if abs(a-b) < 1e-13: continue
            e = X[j]-X[i]; l = math.hypot(*e); nx, ny = e[1]/l, -e[0]/l; p = nx*X[i][0]+ny*X[i][1]; al = math.atan2(ny, nx)-t0
            if p < 0: p = -p; al += PI
            S.append((min(a, b), max(a, b), al, p)); br |= s.cross(p, al, min(a, b), max(a, b), t0)
        br = sorted(br)
        for a, b in zip(br, br[1:]):
            if b-a < 1e-13: continue
            q = (a+b)/2; z = sorted((p/math.cos(q-al), al, p) for u, v, al, p in S if u <= q <= v)
            if len(z) < 2: continue
            (rl, al, pl), (rh, ah, ph) = z[0], z[-1]; rq = float(s.rho(q+t0))
            if rl >= rq: continue
            if rh >= rq: ah, ph = 0., -1.
            out.append((a+t0, b+t0, al+t0, pl, ah+t0, ph, k)); tag.append(None)
    def place(s, W, B, u, v):
        if not (W[:, 5] < 0).any(): return super().place(W, B, u, v)
        dt = (W[:, 1]-W[:, 0])[:, None]; t = W[:, :1]+dt*u; lo = W[:, 3:4]/np.cos(t-W[:, 2:3]); hi = np.where(W[:, 5:6] < 0, s.rho(t), W[:, 5:6]/np.cos(t-W[:, 4:5])); r = lo+(hi-lo)*v; c = s.c[0]; return np.stack([c[0]+r*np.cos(t), c[1]+r*np.sin(t)], 2), r*(hi-lo)*dt, None, None
    def finish(s, A, E, nq, ntot, nm):
        s.I, s.Jx, s.Vx = [], [], []; g1, w1 = np.polynomial.legendre.leggauss(6); g1, w1 = (g1+1)/2, w1/2; u, v = [z.ravel() for z in np.meshgrid(g1, g1, indexing='ij')]; ww = np.outer(w1, w1).ravel(); b = np.zeros((ntot, 4)); Gf = s.Gf; a0 = s.a; s.inA = 0.; own = [[], [], []]; keepl = []
        def put(x, me, q):
            J = Gf.jets(q, x); d = nq+Gf.dof[q//3]; s.a = a0*s.rb/s.K_; s.add(d, s.K_*s.en(J, me)); s.a = a0; y = x-s.c[0]; X, Y = y[..., 0, None], y[..., 1, None]; px, py = J[..., 1], J[..., 2]; s.inA += me.sum()
            for i, F in enumerate((py, -px, -Y*py-X*px, X*py+Y*px)): np.add.at(b[:, i], d.ravel(), np.einsum('mp,mpd->md', me, F).ravel())
        p = Gf.parts()[3*s.nc:]; q = 3*s.nc+np.arange(len(p)); U, W_ = u[None, :, None], v[None, :, None]; x = p[:, :1]+U*(p[:, 1:2]-p[:, :1]+W_*(p[:, 2:3]-p[:, 1:2])); e, f = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]; ar = e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]; put(x, ar[:, None]*(ww*u), q)
        W, m = s.strips(); x, me, _, _ = s.place(W, None, u, v); put(x, me*ww, m); b /= s.inA; A = A+sp.csr_matrix((np.concatenate(s.Vx), (np.concatenate(s.I), np.concatenate(s.Jx))), (ntot, ntot))
        s.I, s.Jx, s.Vx = [], [], []; p = Gf.parts(); x = p[:, :1]+U*(p[:, 1:2]-p[:, :1]+W_*(p[:, 2:3]-p[:, 1:2])); e, f = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]; ar = e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]; q = np.arange(len(p)); s.add(nq+Gf.dof[q//3], s.en(Gf.jets(q, x), ar[:, None]*(ww*u))); E = E+sp.csr_matrix((np.concatenate(s.Vx), (np.concatenate(s.I), np.concatenate(s.Jx))), (ntot, ntot))
        V = s.room.V; on = lambda V: (V[:, 0] < 1e-9) | (V[:, 1] < 1e-9) | (V[:, 0] > ROOM[0]-1e-9) | (V[:, 1] > ROOM[1]-1e-9); keep = np.ones(ntot, bool); keep[:s.room.n] = ~np.r_[np.repeat(on(V), 3), on(V[s.room.E].mean(1))]
        if not s.two: keep[s.room.n:nq] = False
        fr = np.flatnonzero(keep); s.n = len(fr); Ac = (A+s.o['eps']*E).tocsr()[fr][:, fr]; d = 1/np.sqrt(Ac.diagonal()); S = (sp.diags(d)@Ac@sp.diags(d)).tocsc(); S = (S+S.T)/2; F = d[:, None]*b[fr]; s.lu = lu = sl.splu(S, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); z = lu.solve(F); s.res = []
        for _ in range(3): r = F-S@z; s.res.append(float(abs(r).max()/abs(F).max())); z = z+lu.solve(r)
        s.S = S; X = np.zeros((ntot, 4)); X[fr] = d[:, None]*z; s.P = b.T@X; s.weak = np.diag(X.T@(E@X))*s.o['eps']/np.diag(s.P)
if __name__ == '__main__':
    for q in sys.argv[1:]:
        k = {}
        for z in q.split(','): a, b = z.split('='); k[a] = b if a in ('var', 'bad', 'shape', 'skin') else int(b) if a in ('N', 'ng') else float(b)
        t = time.time(); c = k.pop('cond', 1); F = Body(**k)
        print(json.dumps(dict(F.o, unknowns=F.n, boxes=F.nbox, area_err=F.area-(48-PI*F.ab[0]*F.ab[1]), in_err=F.inA-PI*F.ab[0]*F.ab[1], res=F.res, neg=F.neg, P=[float('%.9g' % v) for v in np.diag(F.P)], weak=[float('%.2g' % v) for v in F.weak], cond=float('%.3g' % F.cond()) if c else None, sec=round(time.time()-t, 1), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2))), flush=True)
