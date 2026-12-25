"""python run.py CASE key=value ...: one line of numbers a case, to out/"""
import sys, json, time, os
from nm import *
arg = dict(q.split('=') for q in sys.argv[2:]); case = sys.argv[1]; A = lambda k, d: type(d)(arg.get(k, d))
KS = A('kinds', 'PQC'); os.makedirs('out', exist_ok=True); OUT = open('out/'+'_'.join([case]+[f'{k}{v}' for k, v in arg.items()]).replace(',', '-')+'.jsonl', 'w')
def put(**k): z = json.dumps(k, default=lambda b: b.tolist() if hasattr(b, 'tolist') else float(b)); OUT.write(z+'\n'); OUT.flush(); print(z[:400], flush=True)
from functools import partial
Sys = partial(Sys, ng=A('ng', 6))
never = lambda X, H: np.zeros(len(X), bool)
def rel(R, F):
    """least and largest ratio over all motions, less 1; and of the diagonal"""
    w, V = np.linalg.eigh((R+R.T)/2); Z = V/np.sqrt(w); e = np.linalg.eigvalsh(Z.T@((F+F.T)/2)@Z)-1; return dict(lo=e[0], hi=e[-1], diag=np.diag(F)/np.diag(R)-1)
def rot(V, t, c): R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); return (np.asarray(V)-c)@R.T
def place(C, S, t, off):
    c = np.asarray(C).mean(0); B = [Poly(rot(C, t, c), True)]+[Poly(rot(P, t, c)) for P in S]; return B
def lattice(B, h, off, want=never, kmax=30):
    V = B[0].V if isinstance(B[0], Poly) else B[0].c+B[0].a*np.array([[-1, -1], [1, 1]]); lo, hi = V.min(0), V.max(0); o = lo-h*np.asarray(off)-1e-9; n = int(np.ceil(((hi-o)/h).max()+1e-9)); return Tree(o, n, h, want, kmax)
def wmat(B, X):
    return None
if case == 'still':                       # boxes and plates against the fitted reference, turned and shifted lattices
    import ref
    kind, g = arg['scene'], A('g', 1.); r0 = None; Rs = []
    for r, hm, eps in ((1.6, .3, .12), (1.35, .2, .06)): Rs.append(ref.solve(kind, g, r=r, hm=hm, eps=eps)[0])
    C, S, mv = ref.scene.scene(kind, g); put(scene=kind, g=g, ref=np.diag(Rs[1]), referr=rel(Rs[1], Rs[0]))
    rng = np.random.default_rng(A('seed', 0))
    for h in [float(x) for x in arg.get('h', '1,.5,.25').split(',')]:
        for t in range(A('m', 3)):
            th = 0. if t == 0 and 'al' in arg else rng.uniform(0, np.pi/2); off = rng.random(2); B = place(C, S, th, off); T = lattice(B, h, off); M = [[]]+[rigid(b, 'xyr') if i in mv else [] for i, b in enumerate(B[1:])]
            Q = np.zeros((3*len(mv),)*2)                  # reference motions are along the scene's axes
            for i in range(len(mv)): Q[3*i:3*i+3, 3*i:3*i+3] = [[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]
            for k in KS:
                s = Sys(T, B, M, k); F = s.resist(); put(scene=kind, g=g, h=h, th=th, off=off, kind=k, res=s.res, cond=min(z[0] for z in s.cond), **rel(Rs[1], Q.T@F@Q))
if case == 'disc':                        # closed values: disc in the middle of a round box
    a, c = A('a', 1.), 4.; ex = 4*np.pi*(a*a+c*c)/((a*a+c*c)*np.log(c/a)-(c*c-a*a)); et = 4*np.pi*a*a/(1-(a/c)**2); rng = np.random.default_rng(0); B = [Disc((0, 0), c, True), Disc((0, 0), a)]
    for h in (1., .5, .25):
        for t in range(A('m', 4)):
            off = rng.random(2); T = lattice(B, h, off)
            for k in KS: s = Sys(T, B, [[], rigid(B[1], 'xyr')], k); F = s.resist(); put(a=a, h=h, kind=k, res=s.res, err=np.diag(F)/np.array([ex, ex, et])-1)
if case == 'dfilm':                       # disc near the round wall: cells by a length along the film (kap cells) or none
    g = A('g', .1); a, c = 2., 4.; kap = A('kap', 0.); e = c-a-g; al = A('al', .3); B = [Disc((0, 0), c, True), Disc((e*np.cos(al), e*np.sin(al)), a)]; ell = 1/(1/a-1/c)
    def want(X, H):
        if not kap: return H*0 > 1
        x = X+H[:, None]/2; d = np.maximum(np.minimum(B[0].dist(x), B[1].dist(x)), 0); D = x-B[1].c; r = np.hypot(*D.T); G = B[0].dist(B[1].c+D/r[:, None]*a); G = np.maximum(G, g)
        lx = np.maximum(np.sqrt(2*ell*G), 0); near = (B[0].dist(x)+B[1].dist(x) < 3*G+1.5*H); return near & (H > lx/kap)
    T = lattice(B, 1., (.37, .61), want)
    for k in KS:
        s = Sys(T, B, [[], [(np.array([np.cos(al), np.sin(al)]), 0., B[1].c), (np.array([-np.sin(al), np.cos(al)]), 0., B[1].c), (np.zeros(2), 1., B[1].c)]], k); F = s.resist(); put(g=g, kap=kap, kind=k, n=len(T.L), res=s.res, cond=min(z[0] for z in s.cond), F=F)
if case == 'cond':                        # least number of the rows, and the scaled velocity block, for a strip of thickness d or a film g
    for d in [10.**-j for j in range(1, 8)]:
        for what in ('strip', 'film'):
            B = [Disc((0, 0), 4., True), box((0., d-1.) if what == 'strip' else (.3, -1.-.55), 2.3, 2. if what == 'strip' else 2., .0 if what == 'strip' else .1)]
            if what == 'film': y = B[1].V[:, 1].min()-d; B.append(box((0, y-.35), 5., .7)); M = [[], rigid(B[1], 'xyr'), []]
            else: M = [[], rigid(B[1], 'xyr')]
            T = Tree((-5., -5.), 10, 1., never) if what == 'strip' else Tree((-4.63, -4.51), 10, 1., never)
            for k in KS:
                s = Sys(T, B, M, k); F = s.resist(); K = s.Kn.toarray(); w = np.linalg.eigvalsh(K); Z = s.Bn@np.linalg.solve(K, s.Bn.T.toarray()); z = np.linalg.eigvalsh((Z+Z.T)/2); put(what=what, d=d, kind=k, kmin=w[0], kmax=w[-1], rows=z[:4], rmax=z[-1], piece=min(q[0] for q in s.cond), res=s.res, F=np.diag(F))
if case == 'seal':                        # a thin wall across the box, a disc on either side: what passes
    for t in [float(x) for x in arg.get('t', '.3,.1,.01,.001').split(',')]:
        for j in range(3):
            an = .17+.31*j; n = np.array([-np.sin(an), np.cos(an)]); B = [Disc((0, 0), 4., True), box((.1*j, .05), 12., t, an), Disc(1.9*n, .8), Disc(-1.8*n, .9)]; T = Tree((-4.63, -4.51), 10, 1., never)
            side = lambda X: (X-B[1].c)@n > 0; mask = lambda X: [np.ones(len(X))]*2+[side(X)*1., ~side(X)*1.]
            for k in KS: s = Sys(T, B, [[], [], rigid(B[2], 'xyr'), rigid(B[3], 'xyr')], k, mask=mask); F = s.resist(); d = np.sqrt(np.diag(F)); put(t=t, j=j, kind=k, leak=np.abs(F[:3, 3:]/d[:3, None]/d[3:]).max(), res=s.res, F=np.diag(F))
def rbox(c, w, t, r, m=6):
    """box with round corners (m chords each)"""
    V = []
    for i, (a, b) in enumerate(((1, -1), (1, 1), (-1, 1), (-1, -1))):
        for q in range(m+1): z = np.pi/2*(i-1+q/m); V.append([a*(w/2-r)+r*np.cos(z), b*(t/2-r)+r*np.sin(z)])
    V = np.array(V); V[np.abs(np.abs(V[:, 0])-w/2) < 1e-12, 0] = np.sign(V[np.abs(np.abs(V[:, 0])-w/2) < 1e-12, 0])*w/2
    return Poly(V+np.array(c), False, min(w, t))
class Path:
    """solids moving together at velocity V (and turning) past the event at t = 0"""
    def __init__(s, make, V, om=0.): s.make, s.V, s.om = make, np.array(V, float), om
def march(p, k, Re, ts, h=1., split=True):
    """backward Euler with inertia, no transport; forces at every time"""
    ct = Disc((0, 0), 4., True); T = Tree((-5., -5.), int(round(10/h)), h, never); S0 = None; F = []; res = 0
    for i, t in enumerate(ts):
        bs = p.make(t); B = [ct]+bs; M = [[]]
        for b in bs:
            b.ref = np.array(getattr(p, 'piv', lambda t: p.V*t)(t)); M.append(rigid(b, 'xyr'))
        q = np.tile([p.V[0], p.V[1], p.om], len(bs)); S = Sys(T, B, M, k, old=S0.bodies[1:] if S0 is not None and i else (), split=split)
        c = 0. if S0 is None else Re/(t-ts[i-1]); S.solver(c); r = None
        if S0 is not None: r = c*S.moment(oldfield(S0, full, S.X, vel))
        full, f = S.solve(q, r); F.append(f.reshape(len(bs), 3).sum(0)); res = max(res, S.res); S0 = S; P = B[1].ref.copy()
        vel = [lambda X: 0*X]+[lambda X, P=P: np.stack([p.V[0]-p.om*(X[:, 1]-P[1]), p.V[1]+p.om*(X[:, 0]-P[0])], 1)]*len(bs)
    return np.array(F), res
def times(dt, before=5, after=6, start=.35):
    """steps shrink towards the event, then are even; the event falls in the middle of a step"""
    t = [(-before+.5)*dt]
    while t[0] > -start: t.insert(0, t[0]-max(dt, .3*abs(t[0])))
    return np.array(t+[t[-1]+dt*j for j in range(1, before+after)]), before
def scene_(name, seed, shift=0., tilt=0.):
    """makers of moving solids; the event (a side, tip or pole on a lattice line) at t = 0 when shift = 0"""
    g = np.random.default_rng(seed); u = g.uniform(size=8); w, t = 1.5+1.5*u[0], 1.4+1.4*u[1]; y = -.5+u[2]; V = np.array([1., .35*(2*u[3]-1)]); lead = u[4] < .5 if 'end' not in arg else arg['end'] == 'lead'; z = shift
    if name in ('side', 'tilt'): X = (0. if lead else -1.)+(-w/2 if lead else w/2); rr = A('round', 0.); f = lambda s: [rbox((X+z+V[0]*s, y+V[1]*s), w, t, rr) if rr else box((X+z+V[0]*s, y+V[1]*s), w, t, tilt)]
    elif name == 'plate': X = -w/2 if lead else w/2-1; f = lambda s: [box((X+z+V[0]*s, y+V[1]*s), w, .08+.2*u[5], tilt)]
    elif name == 'comb': tt = .22+.2*u[5]; f = lambda s: [box((-tt/2+z+(j-1)*1.+V[0]*s, y+V[1]*s), tt, t, tilt) for j in range(3)]
    elif name == 'disc': a = .5+.9*u[0]; X = -a if lead else a-1; f = lambda s: [Disc((X+z+V[0]*s, y+V[1]*s), a)]
    p = Path(f, V); p.lead = bool(lead); return p
def jumps(F, m):
    """largest step of the force in the window after the event's step, the same before it, and the level: the change over the event with the even drift taken off"""
    d = np.abs(np.diff(F, axis=0)).max(1); b = F[m-1]-F[m-2]; return dict(spike=d[m-1:m+1].max(), after=d[m+1:].max(), before=d[m-3:m-1].max(), level=np.abs(F[-1]-F[m-1]-b*(len(F)-m)).max(), size=np.abs(F[m-1]).max())
if case == 'move':
    for sd in range(A('s0', 0), A('s0', 0)+A('m', 2)):
        for Re in [float(x) for x in arg.get('Re', '10,100').split(',')]:
            for j in [int(x) for x in arg.get('dt', '4,6,8,10,12').split(',')]:
                p = scene_(arg['scene'], sd, A('shift', 0.), A('ang', 0.)); hh = A('hh', 1.); ts, m = times(2.**-j*hh); i0 = len(ts)-(m+6)
                for k in KS:
                    t0 = time.time(); F, res = march(p, k, Re, ts, h=hh); put(hh=hh, scene=arg['scene'], seed=sd, lead=p.lead, Re=Re, dt=-j, kind=k, res=res, ang=A('ang', 0.), shift=A('shift', 0.), **{a: (b/Re if a != 'size' else b/Re) for a, b in jumps(F[i0:], m).items()}, F=F[i0:]/Re, sec=time.time()-t0)
if case == 'spin':                        # a box turning in place: many events, forces against dt
    Re, k = A('Re', 100.), arg['kind']; g = np.random.default_rng(A('seed', 0)); c = g.uniform(-.5, .5, 2); w, t = 2.2, 1.3
    for n in [int(x) for x in arg.get('n', '16,64,256').split(',')]:
        p = Path(lambda s: [box(c, w, t, .1+s)], (0, 0), 1.); p.piv = lambda s: c; ts = np.arange(int(.6*n)+1)/n; F, res = march(p, k, Re, ts); d = np.abs(np.diff(F, axis=0)); put(Re=Re, kind=k, n=n, jump=d[3:].max(0), F=F[::max(1, n//16)], res=res)
if case == 'rest':                        # step of the drag matrix at the event, nothing moving: a hair before and after
    for sd in range(A('s0', 0), A('s0', 0)+A('m', 4)):
        for hh in [float(x) for x in arg.get('h', '1,.5,.25').split(',')]:
            for j in (2, 3, 4, 5, 6):
                p = scene_(arg['scene'], sd); T = Tree((-5., -5.), int(round(10/hh)), hh, never)
                for k in KS:
                    Fs = []
                    for t in (-10.**-j*hh, 10.**-j*hh):
                        b = p.make(t)[0]; b.ref = b.c; s = Sys(T, [Disc((0, 0), 4., True), b], [[], rigid(b, 'xyr')], k); Fs.append(s.resist())
                    put(scene=arg['scene'], seed=sd, lead=p.lead, hh=hh, d=-j, kind=k, step=np.abs(np.diag(Fs[1])/np.diag(Fs[0])-1), res=s.res, F=np.diag(Fs[0]))
