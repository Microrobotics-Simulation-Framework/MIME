"""scenes and judging. Truth: tru.py (seat R7SCG's fitted triangles; shares no line with the form)"""
import numpy as np, scipy.linalg as la, tru
from mcoat import *; from shapes import ell, taper
from laws.viscosity import Viscosity
from laws.volume import Volume
from laws.conduct import Conduct
ROOM = (6., 5.)
def bodies(name, mu, h, reach=.5):
    if not isinstance(name, str): return drawn(name, mu, h, reach)
    kw = dict(hb=.5*h, loc=1.*h, seg=.08, reach=reach); C = (3.1, 2.6); B = lambda a, b, c, th=0., m=mu, **q: Foot(boxshape(a, b), Rigid(c, th), m, **{**kw, 'seg': 9., **q})
    if name == 'block': return [B(1.6, 1.2, (3.1, .91), .3)]                               # tilted, lowest corner .1 over the floor
    if name == 'bent': return [Foot(boxshape(2.4, .5), Bend(C, .3, .8), mu, **kw)]
    if name == 'thin': return [Foot(boxshape(2.4, .1), Bend(C, .3, .5), mu, **kw)]
    if name == 'thinner': return [Foot(boxshape(2.4, .02), Bend(C, .3, .5), mu, **kw)]
    if name == 'L': return [Foot(ell(1.6, .6), Rigid(C, .3), mu, **{**kw, 'seg': 9.})]
    if name[:4] == 'post' and name != 'post': g = float(name[4:]); return [B(1.8, 1., (3.1, .55), 0.), B(.4, 1., (3.2, 1.05+g+.5), 0., 1e6)]
    if name[:4] == 'pair' and name != 'pair': g = float(name[4:]); return [Foot(boxshape(2.4, .5), Bend(C, 0., .5), mu, **kw), B(1.2, .6, (3.1, C[1]-.25-g-.3), 0.)]
    if name == 'post': return [B(1.8, 1., (3.1, .55), 0.), B(.4, 1., (3.2, 1.05+.05+.5), 0., 1e6)]
    if name == 'pair': return [Foot(boxshape(2.4, .5), Bend(C, 0., .5), mu, **kw), B(1.2, .6, (3.1, C[1]-.25-.05-.3), 0.)]
    raise KeyError(name)
def draw(seed, i):
    r = np.random.default_rng([seed, i]); k = ('box', 'L', 'bent', 'taper')[i % 4]; return dict(i=i, kind=k, a=float(r.uniform(1.2, 2.4)), b=float(r.uniform(.4, 1.1)), t=float(r.uniform(.15, .5)), curv=float(r.uniform(.3, 1.2)), th=float(r.uniform(-.6, .6)), gap=float(10**r.uniform(-1.5, -.3)), x=float(r.uniform(2.7, 3.3)), mu=float(10**r.uniform(0, 4)), K=float(10**r.uniform(0, 8)), J=float(10**r.uniform(-2, 5)), k=float(10**r.uniform(0, 6)))
def drawn(d, mu, h, reach):
    kw = dict(hb=.5*h, loc=1.*h, reach=reach); k = d['kind']; sh = boxshape(d['a'], d['b']) if k == 'box' else ell(1.6, .45+.4*d['t']) if k == 'L' else taper(d['a'], d['b']) if k == 'taper' else boxshape(d['a'], d['t']); mp = lambda y: Bend((d['x'], y), d['th'], d['curv']) if k == 'bent' else Rigid((d['x'], y), d['th']); sg = .08 if k == 'bent' else 9.; low = mp(0.).fwd(cap(sh.poly, .02))[:, 1].min(); return [Foot(sh, mp(d['gap']-low), mu, seg=sg, **kw)]
def gapof(name): return name['gap'] if isinstance(name, dict) and name['gap'] < .15 else .05 if name in ('post', 'pair') else float(name[4:]) if name[:4] in ('post', 'pair') else 9.
def bodyloads(b):
    c = b.P.mean(0); o = loads(b, 0, True); A = 1/o[0][1](b.P[:1])[0, 0]; f = [g for _, g in o]+[lambda x: (x-c)/A]; return f       # push x, push y, turn, shear, bend, squeeze
def refs(sc, make, fine):
    room = [(0, 0), (sc.room[0], 0), sc.room, (0, sc.room[1])]; polys = [b.P for b in sc.b]; return [make(room, polys, q) for q in ((.4, .2) if fine else (.5, .3))]
def rms(a, b, w): return 100*np.sqrt(((a-b)**2*w[:, None]).sum(0)/(b**2*w[:, None]).sum(0))
def blocks(y, w, X, size):
    """averages over rest blocks of that size: (blocks, cases), volumes"""
    k = np.unique(np.floor(X/size+1e-9), axis=0, return_inverse=True)[1].ravel(); W = np.bincount(k, w); return np.stack([np.bincount(k, w*y[:, j]) for j in range(y.shape[1])], 1)/W[:, None], W
def tri(sc, h): W = [b.world() for b in sc.b]; import layer, look; return look.pts(sc, W, 6, h)
r2 = lambda a: [float('%.3g' % z) for z in np.ravel(a)]
def flow(name, mu, K, h, fine=True, **q):
    bs = bodies(name, mu, h); n = len(bs); stuff = [[Viscosity(1.)]]+[[Viscosity(b.mu)]+([Volume(K*mu)] if K and i == 0 else []) for i, b in enumerate(bs)]; sc = MScene(bs, stuff, room=ROOM, h=h, readp=1, **q); L = [('v', 1, f) for f in bodyloads(bs[0])]; x, w, lab = tri(sc, h); sc.assemble(x, w, lab, L).solve()
    force = lambda X, t: np.stack([f(X)*(t == 1)[:, None] for _, _, f in L], 2); lam = [None]+[K*mu if K and i == 0 else None for i in range(n)]
    T = refs(sc, lambda room, P, z: tru.Flow(room, P, z, gap=gapof(name)).solve([1.]+[b.mu for b in bs], lam, force), fine); R = T[1]; m = 6 if K else 5; P, Q = sc.P[:m, :m], R.W[:m, :m]; e, a, z = pct(P, Q); m5 = pct(P[:5, :5], Q[:5, :5]); d = dict(scene=name, mu=mu, K=K, h=h, own=r2(pct(T[0].W[:m, :m], Q)[0]), err=r2(e), mix=r2(m5[1:]), n=sc.nlive, res=float('%.1g' % sc.res), nf=sc.nf, pts=len(x), diag=sc.P.diagonal().tolist())
    X, p, g = R.press(1); k_ = np.arange(0, len(X), max(1, len(X)//6000)); X, g, p = X[k_], g[k_], p[k_, :m]; _, D = sc.at(1, X, 'v'); J = bs[0].mp.inv(X); Y = np.stack([J[0][0], J[1][0]], 1)
    f, l = R.find(X); G = np.einsum('qab,nbd->nqad', tru.dshp(l)[:, :, :].reshape(len(X), 1, 6, 3), R.g[f])[:, 0] if 0 else np.einsum('nab,nbd->nad', tru.dshp(l), R.g[f]); Dt = np.stack([np.einsum('nad,nac->ncd', G, R.U[c*R.n+R.D[f]]) for c in (0, 1)], 1)      # n, comp, case, dir
    dev = lambda D: np.stack([D[:, 0, 0]-D[:, 1, 1], D[:, 0, 1]+D[:, 1, 0]], 0); s1 = dev(D)[:, :, :m]; s2 = np.stack([Dt[:, 0, :, 0]-Dt[:, 1, :, 1], Dt[:, 0, :, 1]+Dt[:, 1, :, 0]], 0)[:, :, :m]; two = lambda a: np.concatenate(list(a)); d['shape_pt'] = r2(rms(two(s1), two(s2), np.r_[g, g]))
    avs = lambda a, z: blocks(a, g, Y, z)
    for z in (.35, ):
        q1, q2 = avs(s1[0], z), avs(s2[0], z); q3, q4 = avs(s1[1], z), avs(s2[1], z); d['shape_av'] = r2(rms(np.r_[q1[0], q3[0]], np.r_[q2[0], q4[0]], np.r_[q1[1], q1[1]]))
    p = p*np.sign((sc.pressure('v', 1, [Viscosity(mu)], L, x, w, lab, 1)[0](X)[:, :m]*p*g[:, None]).sum()); p = p-(p*g[:, None]).sum(0)/g.sum()
    for c_ in (1, .5): f_, ev = sc.pressure('v', 1, [Viscosity(mu)], L, x, w, lab, c_); y_ = f_(X)[:, :m]; a_, b_ = avs(y_, .35), avs(p, .35); d['pull_pt%g' % c_] = r2(rms(y_, p, g)); d['pull_av%g' % c_] = r2(rms(a_[0], b_[0], a_[1])); d['ev%g' % c_] = float('%.1g' % ev)
    if K:
        pr = -K*mu*(D[:, 0, 0]+D[:, 1, 1])[:, :m]; d['press_pt'] = r2(rms(pr, p, g)); a_, b_ = avs(pr, .35), avs(p, .35); d['press_av'] = r2(rms(a_[0], b_[0], a_[1]))
        p0 = (p*g[:, None]).sum(0)/g.sum(); p1 = (pr*g[:, None]).sum(0)/g.sum(); d['net'] = r2(abs(p1).max()/abs(p).max())
    return d
PHI = dict(top=lambda X, Y, h: (1+Y/h[1])/2, bottom=lambda X, Y, h: (1-Y/h[1])/2, right=lambda X, Y, h: (1+X/h[0])/2, middle=lambda X, Y, h: 1-(X/h[0])**2, topmid=lambda X, Y, h: (1+Y/h[1])/2*(1-(X/h[0])**2))
def plain(name, J, h, fine=True, mat=None, **q):
    bs = bodies(name, 1., h, 0.); n = len(bs); sc = MScene(bs, [[Conduct(1., 'T')]]+[[Conduct(np.array(mat)*J if mat else J, 'T')] for b in bs], (('T', 'plain'),), room=ROOM, h=h, **q); b = bs[0]; H = b.sh.box[1]; rest = lambda x: (lambda a: (a[0][0], a[1][0]))(b.mp.inv(x)); warm = lambda x: np.exp(-((x-np.array([1.2, 4.]))**2).sum(1)/.5)
    L = [('T', 1, lambda x: 0*x[:, 0]+1), ('T', 1, lambda x: rest(x)[0]/H[0]), ('T', 1, lambda x: rest(x)[1]/H[1]), ('T', 0, warm)]; x, w, lab = tri(sc, h); sc.assemble(x, w, lab, L).solve()
    src = lambda X, t: np.stack([f(X)*(t == r) for _, r, f in L], 1); hold = {i: 0. for i in range(4)}; T = refs(sc, lambda room, P, z: tru.Plain(room, P, z, gap=gapof(name)).solve([1.]+[np.array(mat)*J if mat else J]*n, [0.]*(n+1), src, hold), fine); R = T[1]; Q = R.F.T@R.U; e, a, z = pct(sc.P, Q)
    d = dict(scene=name, J=J, h=h, own=r2(pct(T[0].F.T@T[0].U, Q)[0]), err=r2(e), mix=r2([a, z]), n=sc.nlive, res=float('%.1g' % sc.res), nf=sc.nf); X = R.xy[R.face(1)]; X_, Y_ = rest(X); fl = []; fo = []; gap = []
    for k, f in PHI.items():
        t = R.through(1, f(X_, Y_, H)); u = sc.pull('T', 1, lambda X, Y: f(X, Y, H)); v = sc.pull('T', 1, lambda X, Y: f(X, Y, H), 0); t0 = T[0].through(1, f(*rest(T[0].xy[T[0].face(1)]), H)); fl.append(u-t); gap.append(u-v); fo.append(t0-t); d.setdefault('scale', []).append(t)
    S = np.abs(np.array(d.pop('scale'))).max(0); d['pull'] = r2(100*np.abs(np.array(fl)/S).max(0)); d['pull_own'] = r2(100*np.abs(np.array(fo)/S).max(0)); d['two_sides'] = r2(100*np.abs(np.array(gap)/S).max(0))
    a, bb = b.P, np.roll(b.P, -1, 0); ln = np.hypot(*(bb-a).T); nn = np.stack([bb[:, 1]-a[:, 1], a[:, 0]-bb[:, 0]], 1)/ln[:, None]; g_, wg = np.polynomial.legendre.leggauss(4); Z = np.concatenate([(a+bb)/2+(bb-a)/2*t for t in g_]); N = np.concatenate([nn]*4); wz = np.concatenate([ln/2*u for u in wg]); eps = 1e-6; k = np.array([J])[0]; M_ = np.array(mat)*J if mat else np.eye(2)*J; j1 = -np.einsum('nd,de,nec->nc', N, M_, sc.at(1, Z-eps*N, 'T')[1]); j0 = -np.einsum('nd,ndc->nc', N, sc.at(0, Z+eps*N, 'T')[1])
    fz = lambda j: np.stack([(f(*rest(Z), H)*wz)@j for f in PHI.values()]); tt = np.stack([R.through(1, f(X_, Y_, H)) for f in PHI.values()]); d['slope_in'] = r2(100*np.abs((fz(j1)-tt)/S).max(0)); d['slope_out'] = r2(100*np.abs((fz(j0)-tt)/S).max(0)); u0 = sc.at(1, Z-eps*N, 'T')[0]; u1 = sc.at(0, Z+eps*N, 'T')[0]; d['jump'] = float('%.1g' % (100*abs(u1-u0).max()/abs(u0).max())); r_ = np.sqrt(((j1-j0)**2*wz[:, None]).sum(0)/(j0**2*wz[:, None]).sum(0)); d['pt_mismatch'] = r2(100*r_); return d
