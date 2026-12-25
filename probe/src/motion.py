"""motion arms: a change of the cells' size function in time, with inertia (no transport). python motion.py CASE key=value ..."""
import sys, json, time
from core import *
from statics import smooth, want2, NEST
arg = dict(q.split('=') for q in sys.argv[2:]); case = sys.argv[1]
flat = lambda x: 0. if x <= 0 else 1. if x >= 1 else float(np.exp(-1/x)/(np.exp(-1/x)+np.exp(-1/(1-x))))

class Step:
    """one backward Euler step: old values at the points, motions q, inertia number c = Re / dt"""
    def __init__(s, S, c):
        s.S = S; s.c = c; s.K = (S.A+c*S.M).tocsr() if c else S.A; s.d, s.lu = S.kkt(s.K)
    def __call__(s, q, uold=None):
        S = s.S; n = S.unk; r = np.zeros(n+S.nm)
        if uold is not None and s.c: r = s.c*rhs(S, uold)
        G = s.K[:n, n:]@q; b = np.concatenate([s.d*(r[:n]-G), -S.B[:, n:]@q])
        mul = lambda z: np.concatenate([s.d*(s.K[:n, :n]@(s.d*z[:n])+S.B[:, :n].T@z[n:]), S.B[:, :n]@(s.d*z[:n])])
        z = s.lu.solve(b); z += s.lu.solve(b-mul(z)); s.res = np.abs(b-mul(z)).max()
        full = np.concatenate([s.d*z[:n], q]); F = (s.K[n:]@full+S.B[:, n:].T@z[n:]-r[n:])
        return full, F
def rhs(S, uo):
    """old field against every function, from values at the points"""
    V = S.V; return V.T@np.concatenate([S.W*uo[:, 0], S.W*uo[:, 1]])
def values(S):
    """matrix from unknowns to velocities at the points"""
    w, gw, L, dL = S.fun(S.X, S.a); N, _ = S.basis(S.X, S.a, w, gw); n = len(S.X); m = 18+S.nm; I = np.arange(n)
    J = S.pc[:, None]*m+np.arange(9); ip = lambda A, J: sp.csr_matrix((A.ravel(), J.ravel(), np.arange(n+1)*J.shape[1]), (n, S.T.shape[0]))
    Jl = S.pc[:, None]*m+18+np.arange(S.nm)
    S.V = (sp.vstack([ip(np.hstack([N, L[:, 0]]), np.hstack([J, Jl])), ip(np.hstack([N, L[:, 1]]), np.hstack([J+9, Jl]))])@S.T).tocsr()
    return S
at = lambda S, full: (S.V@full).reshape(2, -1).T

def ramped(tree, crit):
    """the cells' size as a continuous function of the pose: strength of a split cell from the rule's own ratio, flat at both ends"""
    n, h = tree.n, tree.h; Int = set()
    for c in tree.L:
        while c[0]:
            c = (c[0]-1, c[1] >> 1, c[2] >> 1)
            if c in Int: break
            Int.add(c)
    lst = sorted(Int); H = np.array([h/2**c[0] for c in lst]); X = np.array([[c[1], c[2]] for c in lst]).reshape(-1, 2)*H[:, None]+tree.o
    th = dict(zip(lst, [flat(q-1) for q in crit(X, H)])) if lst else {}
    e = {}
    def eff(c):
        if c in e: return e[c]
        if c[0] == 0: e[c] = h
        else: p = (c[0]-1, c[1] >> 1, c[2] >> 1); e[c] = eff(p)*(1-.5*th[p])
        return e[c]
    K = tree.K; mn = {}
    for (k, i, j) in tree.L:
        m = 1 << (K-k); v = eff((k, i, j))
        for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
            p = ((i+a)*m, (j+b)*m); mn[p] = min(mn.get(p, 1e9), v)
    val = {}
    for i in range(n+1):
        for j in range(n+1): p = (i << K, j << K); val[p] = mn[p]
    for (k, i, j) in lst:
        m = 1 << (K-k); x, y = i*m, j*m; c = m//2; t = th[(k, i, j)]
        for a, b, p, r in ((0, -1, (c, 0), ((0, 0), (m, 0))), (0, 1, (c, m), ((0, m), (m, m))), (-1, 0, (0, c), ((0, 0), (0, m))), (1, 0, (m, c), ((m, 0), (m, m)))):
            z = (x+p[0], y+p[1])
            if z in val: continue
            q = (k, i+a, j+b); inside = 0 <= i+a < n << k and 0 <= j+b < n << k
            s = min(t, th.get(q, 0.)) if inside else t
            val[z] = (1-s)*.5*sum(val[(x+u, y+v)] for u, v in r)+s*mn.get(z, 0)
        val[(x+c, y+c)] = (1-t)*.25*sum(val[(x+u, y+v)] for u in (0, m) for v in (0, m))+t*mn[(x+c, y+c)]
    out = np.empty((len(tree.L), 4))
    for r, (k, i, j) in enumerate(tree.L):
        m = 1 << (K-k); out[r] = [val[((i+a)*m, (j+b)*m)] for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))]
    return out
def size_of(tree, lc):
    """l at points from another tree"""
    f = Fun(tree, [], [], lc)
    return lambda X: f.ell(X, tree.find(X))
def ratio(b, z, rho, beta):
    def crit(X, H):
        d = np.where(b.dist(X+H[:, None]/2) < 0, 0, np.maximum(b.dist(X+H[:, None]/2)-.71*H, 0)); return H/np.maximum(z/rho, beta*d)
    return crit

if __name__ == '__main__':
    name = '_'.join([case]+[f'{k}{v}' for k, v in arg.items()]); OUT = open(f'out_{name}.jsonl', 'w')
    def put(**k): OUT.write(json.dumps({a: (np.asarray(b).tolist() if isinstance(b, (np.ndarray, np.generic)) else b) for a, b in k.items()})+'\n'); OUT.flush()
    a = float(arg.get('a', .3)); rho, beta = NEST[arg.get('nest', 'c')]; rng = np.random.default_rng(int(arg.get('seed', 0)))
    o = -4.5-rng.random(2)*.9; cont = Disc((0, 0), 4, True)
    if case == 'freeze':              # M1, M2: body and geometry at rest, wall moves; the event at t = 0
        b = Disc((0, 0), a); bs = [cont, b]; M = [[], modes(b, 'xyr')]; de = float(arg.get('de', .15))*a/.3
        w0 = want2(bs, [None, a], rho, beta); b1 = Disc((0, 0), a+de); w1 = want2([cont, b1], [None, a], rho, beta)
        T0 = Tree(o, 10, 1., w0); T1 = Tree(o, 10, 1., lambda X, H: w0(X, H) | w1(X, H)); pts = points(T1, bs); q = np.array([1., .3, 1/a])
        put(leaves=[len(T0.L), len(T1.L)])
        mk = lambda T, kind, lc=None, S=None: values(Sys(T, bs, M, kind, lc=lc, S=S, mass=True, pts=(pts[0], pts[1], T.find(pts[0]))))
        P = size_of(T0, T0.lcorner())
        c0 = P(np.concatenate([T1.X+T1.H[:, None]*np.array(e)*(1-2e-9)+1e-9*T1.H[:, None] for e in ((0, 0), (1, 0), (0, 1), (1, 1))]))[0].reshape(4, -1).T; c1 = T1.lcorner()
        A0 = mk(T1, 'N', c0); A1 = mk(T1, 'N', c1); W1 = mk(T1, 'W'); W0 = mk(T0, 'W'); N0 = mk(T0, 'N')
        for Re in (.1, 1., 10., 100., 1000.):
            def run(S0, S1, n, steps=6):
                full, F0 = Step(S0, 0)(q); u = at(S0, full); St = Step(S1, Re*n); F = [F0]
                for k in range(steps): full, f = St(q, u); u = at(S1, full); F.append(f)
                return np.array(F)
            for n in (5, 20, 80, 320, 1280, 5120):
                for nm, S0, S1 in (('l_snap', A0, A1), ('l_same', A1, A1), ('all_W', W0, W1), ('all_N', N0, A1), ('leave_l', A1, A0), ('leave_W', W1, W0)):
                    F = run(S0, S1, n); dF = np.abs(np.diff(F, axis=0)).max(0); put(Re=Re, n=n, arm=nm, spike=dF/np.abs(F[0]), F=F[0])
    if case == 'ramp':                # l goes from the one to the other while the body travels one outer cell
        Re = float(arg['Re']); b = Disc((0, 0), a); bs = [cont, b]; M = [[], modes(b, 'xyr')]; de = .15*a/.3; band = float(arg.get('band', 1))
        w0 = want2(bs, [None, a], rho, beta); w1 = want2([cont, Disc((0, 0), a+de)], [None, a], rho, beta)
        T0 = Tree(o, 10, 1., w0); T1 = Tree(o, 10, 1., lambda X, H: w0(X, H) | w1(X, H)); pts = points(T1, bs); q = np.array([1., .3, 1/a])
        P = size_of(T0, T0.lcorner()); c0 = P(np.concatenate([T1.X+T1.H[:, None]*np.array(e)*(1-2e-9)+1e-9*T1.H[:, None] for e in ((0, 0), (1, 0), (0, 1), (1, 1))]))[0].reshape(4, -1).T; c1 = T1.lcorner()
        for n in [int(x) for x in arg['n'].split(',')]:
            for sh in ('lin', 'flat'):
                S = values(Sys(T1, bs, M, 'N', lc=c0, mass=True, pts=pts)); full, F0 = Step(S, 0)(q); u = at(S, full); F = [F0]; m = int(round(n*band))
                for k in range(1, m+6):
                    t = min(k/m, 1.); t = t if sh == 'lin' else flat(t)
                    if k <= m: S = values(Sys(T1, bs, M, 'N', lc=(1-t)*c0+t*c1, mass=True, pts=pts)); St = Step(S, Re*n)
                    full, f = St(q, u); u = at(S, full); F.append(f)
                F = np.array(F); put(Re=Re, n=n, shape=sh, spike=np.abs(np.diff(F, axis=0)).max(0)/np.abs(F0), total=np.abs(F[-1]-F0)/np.abs(F0), dev=np.abs(F-F0).max(0)/np.abs(F0))
    if case == 'rest':                # M3: steps of the force at a leaf change, no inertia
        for path in range(2):
            p0 = rng.uniform(-.5, .5, 2); th = rng.uniform(0, 6.28); d = np.array([np.cos(th), np.sin(th)]); old = None
            for k in range(int(arg.get('m', 240))):
                b = Disc(p0+d*k*.004, a); bs = [cont, b]; M = [[], modes(b, 'xyr')]; T = Tree(o, 10, 1., want2(bs, [None, a], rho, beta))
                if old is not None and T.L != old.L:
                    R = {}
                    for nm, t in (('0', old), ('1', T)):
                        pts = points(t, bs); lr = ramped(t, ratio(b, a, rho, beta))
                        for kd in 'WNHR': R[kd+nm] = Sys(t, bs, M, 'S' if kd == 'H' else 'N' if kd == 'R' else kd, S=smooth(bs, 1., rho, beta, [None, a]) if kd == 'H' else None, lc=lr if kd == 'R' else None, pts=pts).resist()[0]
                    put(a=a, path=path, k=k, dn=len(T.L)-len(old.L), **{kd: [abs(R[kd+'1'][i, i]/R[kd+'0'][i, i]-1) for i in range(3)] for kd in 'WNHR'})
                old = T
    if case == 'move':                # M4: the body really moves; functions fixed, l from a tree that follows
        Re = float(arg['Re']); form = arg['form']; n = int(arg['n']); Lp = float(arg.get('L', 1.)); p0 = np.array([-.5, .13]); d = np.array([np.cos(.35), np.sin(.35)]); path = [Disc(p0+d*Lp*z, a) for z in np.linspace(0, 1, 41)]
        ws = [want2([cont, z], [None, a], rho, beta) for z in path]
        TF = Tree(o, 10, 1., lambda X, H: np.any([w(X, H) for w in ws], 0)); q = np.array([d[0], d[1], 1/a]); old = None; pt = None
        for k in range(int(round(n*Lp))+1):
            b = Disc(p0+d*k/n, a); bs = [cont, b]; M = [[], modes(b, 'xyr')]; T = Tree(o, 10, 1., want2(bs, [None, a], rho, beta)); kw = {}
            if form == 'N': kw = dict(kind='S', S=size_of(T, T.lcorner()))
            if form == 'R': kw = dict(kind='S', S=size_of(T, ramped(T, ratio(b, a, rho, beta))))
            if form == 'H': kw = dict(kind='S', S=smooth(bs, 1., rho, beta, [None, a]))
            if form == 'W': kw = dict(kind='W')
            if form == 'F': kw = dict(kind='N')            # l of the fixed functions' own tree: no event
            pts = points(TF, bs, [old.S.bodies[1]] if old else ()); S = values(Sys(TF, bs, M, mass=True, pts=pts, **kw)); St = Step(S, Re*n if old else 0)
            full, F = St(q, old(pts[0]) if old else None); c = b.c.copy()
            old = Old(S, full, [lambda X: 0*X, lambda X, c=c: np.stack([q[0]-q[2]*(X[:, 1]-c[1]), q[1]+q[2]*(X[:, 0]-c[0])], 1)])
            put(k=k, F=F, ev=bool(pt is not None and pt != T.L), res=St.res); pt = T.L
