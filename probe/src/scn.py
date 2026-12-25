"""eighty scenes of six kinds, and the comparison of a lattice run with a fitted mesh"""
import sys, json, time, traceback
from one import *
import one, fref
one.REACH = .5
FO = dict(all=ALL, xtie=dict(ALL, tie=0), xsplit=dict(ALL, split=0, tie=0), xown=dict(ALL, own=0, tie=0), pres=PRES)
SEED = 902117
KIND = ('ordinary', 'thin', 'spin', 'pair', 'film', 'slot', 'sealed', 'hole')
def lev(x): return 1.15*2.**-max(np.ceil(np.log2(1/x)), 0)
cont = lambda: box((.03, .02), 7.3, 7.1, 0, True)
O = np.array([-4.5, -4.5])
def reach(p, u):
    """way from p along u to the room's wall"""
    q = [((np.array([.03, .02])+z*np.array([7.3, 7.1])/2)-p)/np.where(np.abs(u) < 1e-15, 1e-300, u) for z in (-1, 1)]; q = np.concatenate(q); return q[q > 0].min()
def poly(c, a, n, th, r):
    z = np.sort(th+(np.arange(n)+r.uniform(-.25, .25, n))*2*np.pi/n); return Poly(np.array(c)+a*np.stack([np.cos(z), np.sin(z)], 1))
def scene(k, seed=SEED):
    """kind, bodies, sources, motions scored (columns), points a direction"""
    r = np.random.default_rng([seed, k]); kind = KIND[k % 8]; j = k//8; c = r.uniform(-.8, .8, 2); th = r.uniform(0, np.pi); u = np.array([np.cos(th), np.sin(th)]); v = np.array([-u[1], u[0]]); M = None; ng = 5
    if kind == 'ordinary': b = [[Disc(c, r.uniform(.5, 1.1)), box(c, r.uniform(1, 2.2), r.uniform(.8, 1.4), th), poly(c, r.uniform(.7, 1.2), int(r.integers(3, 7)), th, r)][j % 3]]; s = [Src(lev(.6), b[0])]
    if kind == 'thin': b = [box(c, r.uniform(1.2, 3.4), 10**r.uniform(-3, -1), th)]; s = [Src(lev(.3), b[0])]
    if kind == 'spin':
        a = 10**r.uniform(-2.3, -.8); b = [Disc(c, a) if j % 2 else box(c, 2*a, 2*a*r.uniform(.3, 1), th)]; s = [Src(lev(a/1.6 if j % 2 else b[0].t/2/1.6), b[0])]
    if kind == 'pair':
        a, a2 = r.uniform(.3, .8, 2); g = 10**r.uniform(-1.3, 0); w = np.array([np.cos(2*th), np.sin(2*th)]); b = [Disc(c-w*(a+g/2), a), Disc(c+w*(a2+g/2), a2)]
        if j % 2: b[1] = box(c+w*(a2+g/2), 2*a2, r.uniform(.6, 1.6), 2*th)
        s = [Src(lev(min(.6, q.t/1.6)), q) for q in b]+[Src(lev(min(1, np.sqrt(a*g)/2)), p=c)]
    if kind == 'film':
        ng = 9; g = 10**r.uniform(-3, -1.3); a, a2 = r.uniform(.3, .8, 2)
        if j % 3 == 0: b = [Disc(c-u*(a+g/2), a), Disc(c+u*(a2+g/2), a2)]; s = [Src(lev(q.a/1.6), q) for q in b]+[Src(lev(np.sqrt(2*a*a2/(a+a2)*g)/2), p=c)]
        elif j % 3 == 1: t = r.uniform(.4, .8, 2); L = r.uniform(.8, 1.6); b = [box(c+v*(g+t[0])/2, L, t[0], th), box(c-v*(g+t[1])/2, L, t[1], th)]; s = [Src(lev(.3), q) for q in b]+[Src(lev(3*g), p=c+e*u*L/2) for e in (-1, 1)]
        else: t = r.uniform(.4, .8); L = r.uniform(1.2, 2); b = [Disc(c+v*(g/2+a), a), box(c-v*(g+t)/2, L, t, th)]; s = [Src(lev(a/1.6), b[0]), Src(lev(.3), b[1]), Src(lev(np.sqrt(2*a*g)/2), p=c)]
    if kind in ('slot', 'hole'):                           # a wall across the room that stops short at both ends (slot), or two with a hole between (hole)
        ng = 9; q = j % 2; th = [0., np.pi/2][q]+(r.uniform(-.5, .5) if kind == 'hole' else 0); u = np.array([np.cos(th), np.sin(th)]); v = np.array([-u[1], u[0]]); g = 10**r.uniform(-2.3, -.3, 3); t = 10**r.uniform(-1.6, -.2)
        e = [reach(c+w*v*t/2, z*u) for z in (-1, 1) for w in (-1, 1)]; lo, hi = -min(e[:2])+g[0], min(e[2:])-g[1]; m = [(lo, hi)] if kind == 'slot' else [(lo, -g[2]/2), (g[2]/2, hi)]
        b = [box(c+u*(x+y)/2, y-x, t, th) for x, y in m]; s = [Src(lev(.5), z) for z in b]+[Src(lev(G), p=c+u*x+w*v*t/2) for x, G in ((lo-g[0]/2, g[0]), (hi+g[1]/2, g[1]))+(((0, g[2]),) if kind == 'hole' else ()) for w in (-1, 1)]
        M = np.array([[*v, 0], [*u, 0]]).T if kind == 'slot' else np.array([[*v, 0, *v, 0], [*u, 0, *u, 0], [*v, 0, 0, 0, 0], [0, 0, 0, *v, 0]]).T
    if kind == 'sealed':
        w = box(c, 14, 10**r.uniform(-3.3, -.6), th); n = v*(1 if r.random() < .5 else -1); a = r.uniform(.25, .7); p = c+n*(a+w.t/2+r.uniform(.2, .8))+u*r.uniform(-.5, .5); d = Disc(p, a) if j % 2 else box(p, a*1.3, a*.9, r.uniform(0, 3)); b = [w, d]; s = [Src(lev(.5), w), Src(lev(min(a/1.6, .5)), d)]
        M = np.eye(6)[:, 3:]
    if M is None: M = np.eye(3*len(b))
    return kind, b, s, M, ng, O+r.uniform(-.5, .5, 2)
def rebase(b, M):
    """speed scale of each motion: the fastest point of the bodies it moves, kept within the room"""
    o = []
    for q in M.T:
        z = 0
        for i, B in enumerate(b): R = B.a if isinstance(B, Disc) else min(np.hypot(*(B.V-B.c).T).max(), 3.6); z = max(z, np.hypot(*q[3*i:3*i+2])+abs(q[3*i+2])*R)
        o.append(z)
    return np.array(o)
def refs(b, q=(.55, .3), **k):
    o = []
    for z in q:
        for lay in (1.6, 1.9, 1.4, 2.2):
            try: o.append(fref.solve([cont()]+b, q=z, lay=lay, **k)); break
            except (RuntimeError, AssertionError) as e: err = e
        else: raise RuntimeError('reference: '+str(err))
    return o
def lattice(b, s, cfg, o, h=1., f=1., ng=5):
    S = Space([Src(q.s*f, q.b, q.p) for q in s], [cont()]+b, cfg, o, int(round(9/h)), h=h, ng=ng).matrices(); return S.resist(), S
def ferr(A, R, M):
    """largest error of an entry of the force matrix over the root of its diagonals; and of the diagonals alone"""
    A = M.T@A@M; R = M.T@R@M; d = np.sqrt(np.abs(np.diag(R))); return float(np.max(np.abs(A-R)/np.outer(d, d))), float(np.max(np.abs(np.diag(A)/np.diag(R)-1)))
def verr(S, I, M, sc, o):
    """mean velocity a unit cell: error over the larger of true mean and body speed; largest, and where; root mean square error over all"""
    U = np.array(S.at(I['X'], list((S.u@M).T))).transpose(1, 2, 0); V = I['u']@M; E = U-V; c = np.floor(I['X']-o).astype(int); c = c[:, 0]*20+c[:, 1]; n = c.max()+1; W = I['W']; ar = np.bincount(c, W, n); m = ar > .02; out = []
    for k in range(M.shape[1]):
        e = np.hypot(*[np.bincount(c, W*E[:, d, k], n) for d in (0, 1)])[m]/ar[m]; t = np.hypot(*[np.bincount(c, W*V[:, d, k], n) for d in (0, 1)])[m]/ar[m]; q = e/np.maximum(t, sc[k]); out.append((q.max(), np.sqrt((W[:, None]*E[..., k]**2).sum()/(W[:, None]*V[..., k]**2).sum()), np.abs(E[..., k]).max()/sc[k]))
    return [float(x) for x in np.max(out, 0)], U
def out(**k): print(json.dumps({a: (np.asarray(b).tolist() if isinstance(b, (np.ndarray, np.generic)) else b) for a, b in k.items()}), flush=True)
def score(k):
    t0 = time.time(); kind, b, s, M, ng, o = scene(k); sc = rebase(b, M); rec = dict(k=k, kind=kind, sizes=[(B.a,) if isinstance(B, Disc) else B.L.tolist() for B in b], ng=ng)
    (R0, _), (R, I) = refs(b); rec['ref'] = ferr(R0, R, M)[0]; rec['diag'] = np.diag(M.T@R@M); rec['refdiag'] = np.diag(M.T@R0@M)/rec['diag']-1; rec['nt'] = I['nt']
    for nm, h, f in (('all', 1., 1.), ('all', .5, .5), ('xtie', 1., 1.), ('pres', 1., 1.)):
        key = nm+('' if h == 1 else '_fine')
        try:
            A, S = lattice(b, s, FO[nm], o, h, f, ng); rec[key] = ferr(A, R, M); rec['d_'+key] = np.round(np.diag(M.T@A@M)/rec['diag']-1, 6).tolist(); rec['v_'+key], U = verr(S, I, M, sc, o); rec['n_'+key] = S.N; rec['tied_'+key] = [sum(v < 1 for (x, y), v in getattr(S, 'tl', {}).items() if x < y), sum(q[2] < 1 for q in S.tn)]
            if kind == 'sealed':
                w = b[0]; sd = (I['X']-w.c)@w.N[0]; far = sd*((b[1].c-w.c)@w.N[0]) < 0; rec['far_'+key] = float(np.abs(U[far]).max())
        except Exception as e: rec['bad_'+key] = traceback.format_exc()[-300:]
    rec['sec'] = time.time()-t0; out(**rec)
if __name__ == '__main__':
    for k in range(int(sys.argv[1]), int(sys.argv[2])):
        try: score(k)
        except Exception: out(k=k, kind=KIND[k % 8], bad=traceback.format_exc()[-400:])
