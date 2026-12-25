"""python gr.py out.jsonl "form h seed" .. (slopes) | "form h seed ev" (events on a way of one cell): drag of a tilted box near a floor"""
import sys, json, time, traceback, numpy as np, scipy.sparse as sp
import iface, present, zpot_space as pot, pr
from fp import vg
from iface import scene, wall, rect, box
RIDGE = 1; BASE = dict(pot.OPT); BNG = present.NG
VIS = lambda X, m: 1+m*(1+np.sin(.7*X[:, 0]+.4*X[:, 1]))
def sc(p): x, y, a, lx, m = p; return scene('g', 'g', wall(rect(0, 0, 9, 6)), [box((x, y), lx, 2.2, a)])
OFF = (.13, .27)
class GP:
    def __init__(s, p, h):
        S = s.S = vg(present.space(sc(p), np.zeros((1, 3)), h, OFF)); W = S.W*VIS(S.X, p[4]); G = [S.G[0], S.G[3], S.G[1]+S.G[2]]; v = lambda W: sum(f*(g.T@sp.diags(W)@g) for f, g in zip((2, 2, 1), G)); s.A = (S.A-v(S.W)+v(W)).tocsr(); s.sig = (S.N, S.B.shape[0], hash(tuple(map(tuple, S.tree.L))), len(S.bx), int(S.has.sum())); s.np = len(S.X)
    def solve(s):
        S = s.S; n = 2*S.ns; x, p = S.kkt(s.A, np.arange(n))(-s.A[:n, n:].toarray(), -S.B[:, n:].toarray()); s.z = np.vstack([x, np.eye(3)]); s.y = p; s.R = s.quad(s.z, s.y); return s
    def quad(s, z, y, part=1.): b = y.T@(s.S.B@z); return z.T@(s.A@z)+part*(b+b.T)-y.T@(s.S.C@y)
    def hold(s, q): return s.quad(q.z, q.y)
    def ctrl(s, q): return s.quad(q.z, q.y, 0.)
    def state(s): return dict(state=int(s.S.N), unknowns=int(s.S.N+s.S.B.shape[0]), stored=int(sp.triu(s.A).nnz+s.S.B.nnz))
class GZ:
    def __init__(s, p, h):
        c = sc(p); S = iface.placed(c, np.zeros((1, 3))); s.sp = Q = pot.Space(c, (('r', 0), [0]), S, h, OFF); s.nt = Q.nt; s.np = Q.np; s.p = p; s.h = h; s.sig = tuple(sorted(Q.cell))
        if p[4]: raise ValueError
    def solve(s):
        Q = s.sp; A = s.L = Q.level(); X = pot.direct(A, np.eye(3)); n = A.nc*A.nt; r = np.einsum('zij,zjk->zik', A.B, X[:n].reshape(A.nc, A.nt, 3)); s.c = {z: r[k] for k, z in enumerate(Q.cell)}; s.num = X[n:]/A.dz[:, None]; s.R = s.hold(s); return s
    def hold(s, q):
        D = np.zeros((3, 3)); o = np.zeros((s.nt, 3)); nt = s.nt; g = {}; rho = pot.OPT['ridge']
        for _, _, c, R in s.sp.box:
            f = R@np.vstack([q.c.get(s.sp.cell[k], o) for k in c]+[q.num, np.eye(3)]); D += f.T@f
            for m, k in enumerate(c): b = R[:, m*nt:(m+1)*nt]; y = b@q.c.get(s.sp.cell[k], o); d = g.setdefault(k, [0., 0.]); d[0] = d[0]+(b*b).sum(0); d[1] = d[1]+y.T@y
        s.plain = D; r = 0.                                              # the ridge belongs to what is minimised, so to the slope as well
        for k, (d2, y) in g.items(): x = q.c.get(s.sp.cell[k], o); r = r+rho*((1+rho)*(x*d2[:, None]).T@x+y)
        s.rid = r; return D+(r if RIDGE else 0)
    ctrl = None
    def state(s): A = s.L; return dict(state=int(A.nc*A.nt+A.nz+3), unknowns=int(A.n), stored=int(sum(R.size for R in A.R)))
class GV(GZ):
    """the same with a viscosity that varies in space: the weight enters the points"""
    def __init__(s, p, h):
        f = pot.kn.columns; m = p[4]; pot.kn.columns = lambda H, B, b, c, n, nd, N, P, cc, h, tf, ta, tb, vel, r: f(H, B, b, c, n, nd, N, P, cc, h, tf, ta, tb, vel, r*np.sqrt(VIS(P, m)))
        try: super().__init__([*p[:4], 0.], h)
        finally: pot.kn.columns = f
K = {'P': GP, 'Z': GV}; NAME = ['x', 'y', 'angle', 'length', 'viscosity']
def start(seed): r = np.random.default_rng(700+seed); return np.array([4.3+r.uniform(-.5, .5), 1.75+r.uniform(-.05, .3), r.uniform(.1, .5), 3.+r.uniform(-.3, .3), .5])
def slopes(F, h, seed):
    p = start(seed); q = K[F](p, h).solve(); o = dict(state=q.state(), R=np.diag(q.R).tolist(), res=float(getattr(getattr(q, 'S', None), 'res', 0)))
    for k in range(5):
        A = o.setdefault(NAME[k], [])
        for d in (3e-3*h, 6e-4*h, 1e-4*h, 1e-5*h, 1e-6*h):
            e = np.eye(5)[k]*d; M = [K[F](p+j*e, h) for j in (-2, -1, 1, 2)]; f = lambda v: (8*(v[2]-v[1])-(v[3]-v[0]))/12/d
            if any(m.sig != q.sig for m in M) and F == 'P': A.append([d, None, None, None]); continue
            fd = f([m.solve().R for m in M]); sz = abs(fd).max(); err = abs(fd-f([m.hold(q) for m in M])).max()/sz; c = abs(f([m.ctrl(q) for m in M])-fd).max()/sz if q.ctrl else None; A.append([d, float(err), None if c is None else float(c), float(sz), all(m.np == q.np for m in M)])
    return o
def events(F, h, seed, n=40):
    """every change of the list of functions on a way of one cell, the walls' corners on lattice lines, and places without either: value and slope from both sides by a cubic through 4 points a side"""
    p = start(seed); at = lambda t: K[F](p+np.array([t, 0, 0, 0, 0]), h); T = np.linspace(0, h, n+1); G = [at(t).sig for t in T]; ev = []; e = 1.5e-3*h
    Q = [q for q in zip(T[:-1], T[1:], G[:-1], G[1:]) if q[2] != q[3]]; nev = len(Q)
    for a, b, u, v in [Q[i] for i in np.unique(np.linspace(0, len(Q)-1, 6).astype(int))] if Q else []:
        w = u
        while b-a > 1e-9*h:
            m = (a+b)/2
            if at(m).sig == w: a = m
            else: b = m
        ev.append((a, b))
    V = (np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])*[p[3], 2.2])@np.array([[np.cos(p[2]), np.sin(p[2])], [-np.sin(p[2]), np.cos(p[2])]]); g = h if F == 'Z' else h/2; ln = sorted({float((np.ceil((p[0]+v[0]-OFF[0])/g)+j)*g+OFF[0]-p[0]-v[0]) for v in V for j in range(2)}); ln = [t for t in ln if .01*h < t < h]; O = []
    def side(t, s):
        t0 = t+s*1e-9*h; X = [at(t0+s*e*j).solve() for j in range(4)]; y = [x.R for x in X]; ok = all(x.sig == X[0].sig for x in X); return y[0], s*(-11*y[0]+18*y[1]-9*y[2]+2*y[3])/6/e, ok, X[0]
    for kind, L in (('event', ev), ('line', [(t, t) for t in ln[:4]]), ('none', [(t*h, t*h) for t in (.3141, .7177)])):
        for u, v in L:
            (a, fa, oa, _), (b, fb, ob, _) = side(u, -1), side(v, 1); s = np.sqrt(np.outer(np.diag(a), np.diag(a))); O.append(dict(kind=kind, t=v, value=float((abs(b-a-(v-u+2e-9*h)*fa)/s).max()), slope=float(abs(fb-fa).max()/abs(fa).max()), sign=float((np.diag(b-a)/np.diag(a)).min()), clean=bool(oa and ob)))
    return dict(nev=nev, steps=n, at=O)
def jitter(F, h, seed):
    """drag at 33 places over a way of 3e-3 cells and over 3e-3 rad: what is left beside a cubic, over the drag"""
    p = start(seed); o = {}; z = np.linspace(-1, 1, 33)
    for k in (0, 2):
        y = np.array([K[F](p+np.eye(5)[k]*1.5e-3*h*q, h).solve().R for q in z]); s = np.sqrt(np.outer(np.diag(y[0]), np.diag(y[0]))); A = np.vander(z, 4); r = (y-(A@np.linalg.lstsq(A, y.reshape(33, 9), rcond=None)[0]).reshape(33, 3, 3))/s; o[NAME[k]] = [float(np.sqrt((r**2).mean(0)).max()), float(abs(r).max())]
    return o
if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for l in ' '.join(sys.argv[2:]).split('/'):
        a = l.split(); t = time.time(); fine = 'fine' in a; a = [z for z in a if z != 'fine']; pot.OPT.update({k: BASE[k]+(5 if fine else 0) for k in ('nq', 'nqo', 'nlow')}); present.NG = BNG+4 if fine else BNG
        r = dict(form=a[0], h=float(a[1]), seed=int(a[2]), kind=a[3] if len(a) > 3 else 'slope', fine=fine)
        try: r.update((dict(ev=events, jit=jitter)[a[3]] if len(a) > 3 else slopes)(a[0], float(a[1]), int(a[2])))
        except Exception: r['bad'] = traceback.format_exc()[-700:]
        r['sec'] = round(time.time()-t); fo.write(json.dumps(r)+'\n'); fo.flush(); print(json.dumps(r)[:1800], flush=True)
