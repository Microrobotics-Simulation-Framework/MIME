"""soft.py: as skin.py, for one body over the floor whose TRUE skin is a smooth closed cubic spline through the grid's N skin corners, and whose skin moves as told (not rigidly).
python soft.py shape=disc|egg,skin=circle|spline,set=rigid|soft,lift=exact|table|skin|skin2,gap=..,N=..,var=A|C,..."""
import sys, json, time, math, resource, numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import skin
from skin import R, PI, Flow, Grid, mul
EGG = (.92, .8/1.15)
class Soft(Flow):
    def __init__(s, gap, shape='disc', skin='circle', set='soft', lift='exact', **k): s.shape, s.skin, s.set, s.li = shape, skin, set, lift; super().__init__('wall', gap, **k); s.o.update(shape=shape, skin=skin, set=set, lift=lift)
    def shape0(s, kind, gap, N, turn):
        s.ab = (s.R, s.R) if s.shape == 'disc' else EGG; s.Rm = max(s.ab)*1.001; s.c = np.array([[s.c[0][0], s.ab[1]+gap*R]]); t = (turn+np.arange(N+1))*2*PI/N; s.N = N
        X = np.c_[s.ab[0]*np.cos(t), s.ab[1]*np.sin(t)]; X[-1] = X[0]; s.X = X[:-1]; s.sp = CubicSpline(t, X, bc_type='periodic'); s.t00 = t[0]; s.knots = np.arctan2(X[:-1, 1], X[:-1, 0])
    def at(s, t):                                  # the curve, its slope, its bend at the running number t
        if s.skin == 'circle': a, b = s.ab; c, d = np.cos(t), np.sin(t); return np.stack([a*c, b*d], -1), np.stack([-a*d, b*c], -1), np.stack([-a*c, -b*d], -1)
        t = s.t00+(t-s.t00) % (2*PI); return s.sp(t), s.sp(t, 1), s.sp(t, 2)
    def foot(s, y):                                # nearest place on the skin
        t = np.arctan2(y[..., 1]/s.ab[1], y[..., 0]/s.ab[0])
        for _ in range(30):
            X, X1, X2 = s.at(t); f = ((y-X)*X1).sum(-1); g = (X1*X1).sum(-1)-((y-X)*X2).sum(-1); d = np.clip(f/g, -.3, .3); t = t+d
            if abs(d).max() < 1e-13: break
        return t
    def way(s, x, c, full=False):
        if s.shape == 'disc' and s.skin == 'circle' and not full: return Flow.way(s, x, c)
        y = x-c; t = s.foot(y); X, X1, X2 = s.at(t); l = np.hypot(X1[..., 0], X1[..., 1]); n = np.stack([X1[..., 1], -X1[..., 0]], -1)/l[..., None]; D = ((y-X)*n).sum(-1)
        if not full: return D, n
        return D, n, (X1[..., 0]*X2[..., 1]-X1[..., 1]*X2[..., 0])/l**3
    def Dj(s, x, k):
        if k == s.K or (s.shape == 'disc' and s.skin == 'circle'): return Flow.Dj(s, x, k)
        D, n, kap = s.way(x, s.c[k], True); q = kap/(1+kap*D); o = np.zeros(x.shape[:-1]+(3, 6)); nx, ny = n[..., 0], n[..., 1]; o[..., 0, 0] = D; o[..., 0, 1] = nx; o[..., 0, 2] = ny; o[..., 0, 3] = q*ny*ny; o[..., 0, 4] = -q*nx*ny; o[..., 0, 5] = q*nx*nx; return o
    def rho(s, t):
        if s.shape == 'disc' and s.skin == 'circle': return s.R
        t = np.asarray(t, float); a, b = s.ab; e = np.stack([np.cos(t), np.sin(t)], -1); u = np.arctan2(e[..., 1]/b, e[..., 0]/a)
        for _ in range(12):
            X, X1, _ = s.at(u); f = X[..., 0]*e[..., 1]-X[..., 1]*e[..., 0]; g = X1[..., 0]*e[..., 1]-X1[..., 1]*e[..., 0]; d = f/g; u = u-d
            if abs(d).max() < 1e-14: break
        return (s.at(u)[0]*e).sum(-1)
    def cross(s, p, al, a, b, t0):
        if s.shape == 'disc' and s.skin == 'circle': return Flow.cross(s, p, al, a, b, t0)
        q = np.linspace(a, b, 9); q[0] += 1e-9*(b-a); q[-1] -= 1e-9*(b-a); f = p/np.cos(q-al)-s.rho(q+t0); o = set()
        if s.skin == 'spline' and f.min() < 0: z = (s.knots-t0+PI) % (2*PI)-PI; o |= {float(v) for v in z if a+1e-9 < v < b-1e-9}
        for i in range(8):
            if f[i]*f[i+1] < 0: o.add(brentq(lambda v: float(p/math.cos(v-al)-s.rho(v+t0)), q[i], q[i+1], xtol=1e-15))
        return o
    def grid(s, c, N, rs, t):
        n = s.way(s.X+c, c)[1]; m = len(rs); X = (c+s.X[:, None]+np.asarray(rs)[None, :, None]*n[:, None]).reshape(-1, 2); G, _ = skin.coat(c, N, s.R+np.asarray(rs), t); return Grid(X, G.T), X.reshape(N, m, 2)[:, -1]
    # ------------ told motion: potentials about the middle, z = (x + i y) / R
    def told_(s, x):                               # value, slopes, bends of the four functions: 1, R Im z^2/2, R Re z^6/6, R Im z^6/6
        y = x-s.c[0]; z = (y[..., 0]+1j*y[..., 1])/R; o = np.zeros(x.shape[:-1]+(4, 6)); o[..., 0, 0] = 1
        for i, (n, ph) in enumerate(((2, -1j), (6, 1), (6, -1j)), 1): f, d, e = ph*R*z**n/n, ph*z**(n-1), ph*(n-1)*z**(n-2)/R; o[..., i, 0] = f.real; o[..., i, 1] = d.real; o[..., i, 2] = -d.imag; o[..., i, 3] = e.real; o[..., i, 4] = -e.imag; o[..., i, 5] = -e.real
        return o
    def lift(s, x, k, N, q):
        f = (lambda z: s.rigid(z, 0)) if s.set == 'rigid' else s.told_
        if s.li == 'exact': return f(x)
        g = s.G[0]
        if not hasattr(s, 'co'):
            V, m = g.V, len(s.rs); s.co = np.zeros((g.n, 4)); F = f(V); base = np.arange(len(V))//m*m; H = f(V[base]); d = V-V[base]; mid = f(V[g.E].mean(1))
            for i in range(4):
                if s.li == 'table': s.co[:, i] = g.interp(F[:, i, 0], F[:, i, 1:3]); sl = mid[:, i, 1:3]
                else:
                    G = H[:, i, 1:3]
                    if s.li == 'skin2': h = H[:, i]; G = G+np.stack([h[:, 3]*d[:, 0]+h[:, 4]*d[:, 1], h[:, 4]*d[:, 0]+h[:, 5]*d[:, 1]], 1)
                    s.co[:, i] = g.interp(H[:, i, 0]+(d*(H[:, i, 1:3]+G)/2).sum(1), G); sl = (G[g.E[:, 0]]+G[g.E[:, 1]])/2; on = (g.E % m == 0).all(1); sl = np.where(on[:, None], mid[:, i, 1:3], sl)
                s.co[3*len(V):, i] = (sl*g.nor).sum(1)
        return np.einsum('mpda,mdi->mpia', N, s.co[g.dof[q//3]])
    def mean(s, x, k): return Flow.mean(s, x, k) if s.set == 'rigid' else np.zeros(x.shape[:-1]+(4, 2, 6))
if __name__ == '__main__':
    for q in sys.argv[1:]:
        k = {}
        for z in q.split(','): a, b = z.split('='); k[a] = b if a in ('var', 'bad', 'shape', 'skin', 'set', 'lift') else int(b) if a in ('N', 'ng') else float(b)
        t = time.time(); c = k.pop('cond', 1); F = Soft(**k); X = F.resist()
        print(json.dumps(dict(F.o, unknowns=F.n, boxes=F.nbox, area_err=F.area-(48-PI*F.ab[0]*F.ab[1]), res=F.res, neg=F.neg, M=[[float('%.9g' % v) for v in w] for w in X], cond=float('%.3g' % F.cond()) if c else None, sec=round(time.time()-t, 1), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2))), flush=True)
