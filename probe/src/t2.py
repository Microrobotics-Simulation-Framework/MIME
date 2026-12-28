"""python t2.py h CASE ..: plain fields with a jump of material at a face. Core scene and own truth (pref) side by side"""
import sys, json, time, math, numpy as np, mscene as ms, mref, pref, core
from core import Field
from laws.viscosity import Viscosity
from laws.volume import Volume
from laws.given import Given
from laws.conduct import Conduct
from laws.keep import Keep
from laws.swell import Swell
from oldscene import push
h = float(sys.argv[1]); off = (.37*h, .21*h); r3 = lambda a: [float('%.3g' % x) for x in np.ravel(a)]; T = lambda P: ms.rot(P, .3)+np.array([1.1, .7]); room = T(ms.PLAIN); WALL = {('side', i): ('one', 'wall', 0.) for i in range(4)}; COLD = {i: 0. for i in range(4)}; qs = [lambda X: np.ones(len(X)), lambda X: X@[math.cos(.3), math.sin(.3)]-3., lambda X: X@[-math.sin(.3), math.cos(.3)]-1.]
def scene(polys, K, c, kind='plain'): return dict(room=room.tolist(), open=[], a=1., fluid=ms.mat(1., rho=c[0]), bodies=[dict(poly=np.asarray(p).tolist(), mat=ms.mat(float(np.linalg.eigvalsh(np.eye(2)*k)[0]) if np.ndim(k) == 0 else float(np.linalg.eigvalsh(k)[0]), rho=x)) for p, k, x in zip(polys, K[1:], c[1:])], given=[None]*len(polys), loads=[], drive=[])
def sides(P, U0, U1, K0, K1, d=2e-9):
    """flux through each side of a polygon from outside and inside: U(X) -> slopes (n, 2) standing on that side"""
    o = []; x, w = np.polynomial.legendre.leggauss(8)
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = np.hypot(*(b-a)); n = np.array([b[1]-a[1], a[0]-b[0]])/L; c = np.r_[0, .5**np.arange(18, 0, -1), 1-.5**np.arange(2, 19), 1]; z = np.concatenate([p+(q-p)*(x+1)/2 for p, q in zip(c[:-1], c[1:])]); v = np.concatenate([(q-p)*w/2 for p, q in zip(c[:-1], c[1:])])*L; X = a+z[:, None]*(b-a); k = lambda K, g: (g@(np.eye(2)*K if np.ndim(K) == 0 else np.array(K)).T)@n
        f0, f1 = k(K0, U0(X+d*n)), k(K1, U1(X-d*n)); i = (z > .05) & (z < .95); o.append([f0@v, f1@v, math.sqrt(((f0-f1)[i]**2*v[i]).sum()/max((f0[i]**2*v[i]).sum(), 1e-300))])
    return np.array(o)
def plain(polys, K, c, heated, q=(.5, .25), cold=False):
    """heating 1, x, y in one stuff; walls at 0"""
    sc = scene(polys, K, c); laws = [[Conduct(k, 'T'), Keep(x, 'T')] for k, x in zip(K, c)]; laws[heated] += [Given('heating', (lambda f: lambda p: f(p.x))(f), i) for i, f in enumerate(qs)]; sp_ = core.Space(dict(room=sc['room'], polys=polys, laws=laws, fields=[Field('T', 'plain', ('heating',), WALL)], rate=1., cases=3), h, off); sp_.F['T'].fix.update({sp_.F['T'].col(k_)+i: 0. for k_ in sp_.F['T'].at for i in range(10)} if cold else {}); o = sp_.solve(); W = np.einsum('ni,ni->i', o.F, o.Z)[:3]
    R = [pref.Ref(sc, K, c, COLD, lambda X, t: np.stack([f(X)*(t == heated) for f in qs], 1), z) for z in q]; X = ms.points(sc)[0]; A = o.value('T', X)[:3].T; B = R[1].at(X); d = dict(err_pct=r3(100*(W/R[1].work-1)), truth_moves_pct=r3(100*(R[0].work/R[1].work-1)), T_pct=r3(100*np.sqrt(((A-B)**2).sum(0)/(B**2).sum(0))), N=o.sp.N, pts=o.sp.npt)
    fl = [sides(np.asarray(polys[heated-1]), lambda X, i=i: o.value('T', X, 0, 'slope')[i], lambda X, i=i: o.value('T', X, heated, 'slope')[i], K[0], K[heated]) for i in range(1 if len(polys) > 1 else 3)] if len(polys) == 1 else []
    if fl: top = [abs(f[:, 0]).max() for f in fl]; d['flux_sides_pct'] = r3([100*abs(f[:, 0]-f[:, 1]).max()/t for f, t in zip(fl, top)]); d['flux_rms_pct'] = r3([100*f[:, 2].max() for f in fl]); d['flux_total_pct'] = r3([100*(-f[:, 0].sum()/ms.area(polys[0])-1) for i, f in enumerate(fl) if i == 0]) if not any(c) else None
    if fl: g = sides(np.asarray(polys[0]), lambda X: o.value('T', X, 0, 'slope')[0], lambda X: R[1].slope(X, 0)[..., 0], K[0], K[0]); g1 = sides(np.asarray(polys[0]), lambda X: R[1].slope(X, 0)[..., 0], lambda X: o.value('T', X, 1, 'slope')[0], K[0], K[1]); d['flux_vs_truth_pct'] = dict(outside=r3(100*g[:, 2].max()), inside=r3(100*g1[:, 2].max()), sides_out=r3(100*abs(g[:, 0]-g[:, 1]).max()/abs(g[:, 1]).max()), sides_in=r3(100*abs(g1[:, 0]-g1[:, 1]).max()/abs(g1[:, 0]).max()))
    return d
def box(g, ang=.35): return T(ms.drop(ms.bar(3., 0, 1.6, .8, ang), g))
def cases(n):
    p = n.split(':'); k = p[0]; f = lambda i, z: float(p[i]) if len(p) > i else z
    if k == 'jump': return plain([box(f(3, .1))], [1., f(1, 100.)], [f(2, 0.)]*2, 1)                      # jump:k:c:gap
    if k == 'cold': return plain([box(.1)], [1., f(1, 100.)], [0.]*2, 1, cold=True)
    if k == 'flat': return plain([box(f(3, .1), 0.)], [1., f(1, 100.)], [f(2, 0.)]*2, 1)
    if k == 'tilt': a = .9+.3+.35; Q = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); return plain([box(f(3, .1))], [1., Q@np.diag([10., 1.])@Q.T*f(1, 1.)], [f(2, 0.)]*2, 1)
    if k == 'touch': return plain([T(ms.bar(2.6, .6, .8, .8)), T(ms.bar(3.4, .6, .8, .8))], [1., f(1, .01), f(2, 100.)], [f(3, 0.)]*3, 1)
    if k == 'near2': g = f(3, .01); return plain([T(ms.bar(2.6-g/2, .6, .8, .8)), T(ms.bar(3.4+g/2, .6, .8, .8))], [1., f(1, .01), f(2, 100.)], [0.]*3, 1)
    if k == 'even':                                                            # nothing driven, room insulated: an even field stays even, shares of three outlines
        B = [T(ms.bar(1.6, 1.6, 1.2, .5, .2)), T(ms.bar(3.1, 1.75, 1.2, .5, .2)), T(ms.bar(4.6, 1.9, 1.2, .5, -.3))]; mem = type('M', (), dict(recall=lambda s, f_, X, r, what: np.ones(len(X))))(); o = core.solve(dict(room=room, polys=B, laws=[[Conduct(k_, 'T'), Keep(c_, 'T')] for k_, c_ in ((1., 1.), (100., 2.), (.01, 1.), (5., .1))], fields=[Field('T', 'plain')], rate=10.), h, off, mem); X = ms.points(dict(room=room, bodies=[dict(poly=b) for b in B]), .15)[0]; return dict(even_err=float(abs(o.value('T', X)[-1]-1).max()), N=o.sp.N)
    if k in ('rigid', 'soft', 'swell'): return flow(k, f(1, 100.), f(2, 0.))
    if k == 'volt':                                                            # voltage 1 to 0 across the room, heats T; other walls insulated
        P = box(.1); K = [1., f(1, 100.)]; H = {('side', 3): ('one', 'in', 1.), ('side', 1): ('one', 'out', 0.)}; sc = scene([P], K, [0., 0.]); o = core.solve(dict(room=sc['room'], polys=[P], laws=[[Conduct(k_, 'V', power=True), Conduct(1., 'T')] for k_ in K], fields=[Field('V', 'plain', (), H), Field('T', 'plain', ('heating', 'loss'), WALL)]), h, off); c = lambda f_, n_: float(o.pull[o.sp.F[f_].col(('g', n_))]); I = c('V', 'in'); s = o.sp; go = s.factor(s.K); z = o.Z[:, -1].copy(); iv = [s.F['V'].col(('g', x)) for x in ('in', 'out')]; own = np.array([k_[0] == 'V' for k_, w in zip(s.col, s.wide.values()) for _ in range(w)]); book = []
        for _ in range(5): y = np.where(own, z, 0.); r_ = s.K@y; book.append(float('%.2g' % abs(y@r_/r_[iv[0]]-1))); r_[iv] = 0; x0 = np.zeros(s.N); fx = s.F['V'].fix; z = z+go(-r_[:, None], x0, np.zeros(1))[:, 0]-0; z[iv] = [1., 0.]
        R = [pref.Ref(sc, K, [0., 0.], {3: 1., 1: 0.}, lambda X, t: np.zeros((len(X), 1)), z) for z in (.5, .25)]; I_ = [float(r.out(3)[0]) for r in R]; return dict(current_err_pct=100*(I/I_[1]-1), truth_moves_pct=100*(I_[0]/I_[1]-1), in_out=abs(I+c('V', 'out'))/I, heat_out_vs_IV=abs(-c('T', 'wall')/I-1), helper_taken_back=book, N=o.sp.N, loops=o.sp.loops)
    if k == 'marchx': from core.opt import OPT; OPT.update(nq=16, fac=.6); return march(int(p[1]), f(2, 100.), f(3, 1.))
    if k == 'march': return march(int(p[1]), f(2, 100.), f(3, 1.))
    raise KeyError(n)
def flow(kind, k, c):
    """a pushed box heats the room by rubbing; heat goes through the box to the cold wall. rigid: the box moves in one piece and still has an inside for heat"""
    P = box(.1); l = [dict(ms.loads(np.array(P), ms.mat(None), 0)[0], f0=[3., 1.]), None][:1]; m = ms.mat(None) if kind == 'rigid' else ms.mat(2., lam=None); sc = ms.scene('f', ms.PLAIN, [(ms.drop(ms.bar(3., 0, 1.6, .8, .35), .1), m)], noload=True, open=[1] if kind == 'swell' else []); sc['drive'] = l; body = [Conduct(k, 'T'), Keep(c, 'T'), Given('force', push(l[0]))]+([] if kind == 'rigid' else [Viscosity(2.)]); hold = {('stuff', 1): 'move'} if kind == 'rigid' else {}
    if kind == 'swell': body += [Volume(3.), Swell(.3, 'T')]
    rate = 10. if c else 0.; o = core.solve(dict(room=sc['room'], ends=sc['open'], polys=[P], laws=[[Viscosity(1.), Conduct(1., 'T'), Keep(c, 'T')], body], fields=[Field('v', 'flow', ('force',), hold, net='volume rate'), Field('T', 'plain', ('heating', 'loss'), WALL)], rate=rate), h, off); s = o.sp; z = o.Z[:, -1]; X, W = s.points(1); mean = float(o.value('T', X, 1)[-1]@W/W.sum()); lost = 0.
    for L in s.laws:
        for a in L:
            if a.role == 'dissipation': t, q = o.T[a]; lost += z@(o.rows(a)@z)-2*z@t+q
    kept = sum((c*rate)*float(o.value('T', X_, r)[-1]@W_) for r in (0, 1) for X_, W_ in [s.points(r)]) if c else 0.; out = -float(o.pull[s.F['T'].col(('g', 'wall'))]); d = dict(loss=lost, books=abs((out+kept)/lost-1), loops=s.loops, left=s.left, T_body=mean, N=s.N)
    if kind != 'swell':
        E = []
        for q in (.5, .25):
            r = mref.Ref(sc, q); src = (r.mu0[:, None]*r.g2(r.U[:, -1])).reshape(-1, 1); t = pref.Ref(sc, [1., k], [c*rate]*2, COLD, lambda X, tag: src, mesh=(r.P, r.T, r.tag)); E.append([float(t.mean(1)[0]), float((r.w*r.mu0[:, None]*r.g2(r.U[:, -1])).sum())])
        d.update(T_body_err_pct=100*(mean/E[1][0]-1), loss_err_pct=100*(lost/E[1][1]-1), truth_moves_pct=r3(100*(np.array(E[0])/E[1]-1)))
    return d
def march(n, k, c, step=1/16):
    """hot box in an insulated room; the whole scene is carried over the cells, so nothing but the cells changes. Heat kept; box mean against one still run and against the truth"""
    P0 = box(.1); d = step*np.array([math.cos(.5), math.sin(.5)]); rate = 20.; old = None; M = []; Q = []; cap = [1., c]
    start = type('M', (), dict(recall=lambda s, f_, X, r, what: np.full(len(X), float(r == 1))))()
    for i in range(n):
        P = P0+d*i; o = core.solve(dict(room=room+d*i, polys=[P], laws=[[Conduct(1., 'T'), Keep(cap[0], 'T')], [Conduct(k, 'T'), Keep(cap[1], 'T')]], fields=[Field('T', 'plain')], rate=rate), h, off, old or start, (lambda X, r: X-d) if i else None); q = [(o.sp.points(r)) for r in (0, 1)]; T_ = [o.value('T', X, r)[-1] for r, (X, w) in enumerate(q)]; Q.append(sum(cap[r]*float(T_[r]@q[r][1]) for r in (0, 1))); M.append(float(T_[1]@q[1][1]/q[1][1].sum())); old = o
    sc = scene([P0], [1., k], [cap[0]*rate, cap[1]*rate]); O = []
    for q in (.5, .25):                                                        # truth: the same steps on one fitted mesh
        r = None; m = []; mesh = mref.mesh(sc, q)
        for i in range(n):
            prev = (lambda X, t: (t == 1).astype(float)[:, None]) if r is None else None; val = None if r is None else np.einsum('qa,ta->tq', mref.N, r.U[:, 0][r.D]).reshape(-1, 1); cc = np.array(cap)*rate; r = pref.Ref(sc, [1., k], cc, {}, (lambda X, t: prev(X, t)*cc[t][:, None]) if val is None else (lambda X, t: val*cc[t][:, None]), mesh=mesh); m.append(float(r.mean(1)[0]))
        O.append(m)
    M, O, Q = np.array(M), np.array(O), np.array(Q); e = M-O[1]; dT = abs(np.diff(np.r_[1., O[1]])); jump = abs(np.diff(e, 2)); return dict(heat_drift_per_step=float(abs(np.diff(Q)/Q[0]).max()), heat_first=float(Q[0]/ms.area(P0)/c-1), err_pct=r3([100*abs(e/O[1]).max()]), truth_moves_pct=r3([100*abs(O[0]/O[1]-1).max()]), jump_pct=r3([100*jump.max()/O[1].min()]), jump_of_change_pct=r3([100*(jump/dT[2:]).max()]), mean=r3(M[[0, 1, -1]]))
for n in sys.argv[2:]:
    t = time.time(); d = dict(case=n, h=h); d.update(cases(n)); d['sec'] = round(time.time()-t, 1); print(json.dumps(d), flush=True)
