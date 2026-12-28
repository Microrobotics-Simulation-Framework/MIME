"""My scenes. python scenes.py OUT name:gap[:key=value...] ... ; keys: rule, h (cell factor), ts, nq, mu, rho, rhob, lay (first layer length; x4 up to the depth), pw, w, tru (0: no second truth)."""
import json, time
from own import *
from truth import truth, rigid_loads
def build(k, g, f=1., mu=1e6, **kw):
    kw = dict(mu=mu, hb=.5*f, **kw); B = lambda *a, **z: Body(*a, **kw, **z)
    if k == 'ellf': a, b, t = .9, .45, .4; return [B('ell', (a, b), (4.1, g+math.hypot(a*math.sin(t), b*math.cos(t))), t)]
    if k == 'flat': return [B('box', (1.4, .7), (4.35, 3.05+.35+g/2)), B('box', (2.2, .5), (4., 3.05-.25-g/2))]
    if k == 'tilt':                                  # box at .2 over the ellipse
        t = .2; e = B('ell', (1.1, .6), (4.05, 2.4)); b = np.array([.8, .4]); n = np.array([math.sin(t), -math.cos(t)]); T = np.array([math.cos(t), math.sin(t)]); p = -n; q = np.array([1.1**2*p[0], .6**2*p[1]])/math.hypot(1.1*p[0], .6*p[1]); c = np.array([4.05, 2.4])+q+p*(g+.4)+.15*T; return [e, B('box', (1.6, .8), c, t)]
    if k == 'boxt': t = .1; return [B('box', (1.6, 1.2), (4.2, 3.1-.6-g/2)), B('box', (1.6, 1.2), (4.4, 3.1+g/2+.6*math.cos(t)+.8*math.sin(t)), t)]
    if k == 'discs': return [B('disc', (.8,), (3.4-g/2, 3.1)), B('disc', (.8,), (5.+g/2, 3.1))]
    if k == 'uneq': return [B('disc', (1.1,), (3.6, 2.9)), B('disc', (.35,), (3.6+(1.45+g)*math.cos(.5), 2.9+(1.45+g)*math.sin(.5)))]
    if k == 'dfloor': return [B('disc', (.8,), (4.2, .8+g))]
    if k == 'corn': return [B('disc', (.6,), (.6+g, .6+g))]
    if k == 'three': r = (1.4+g)/math.sqrt(3); return [B('disc', (.7,), (4.1+r*math.cos(t), 3.+r*math.sin(t))) for t in (.3, .3+2*math.pi/3, .3+4*math.pi/3)]
    if k == 'hair': return [B('hair', (1.6, .4, g), (4., 3.))]
    if k == 'arc': return [B('hair', (1.6, .4, 2.), (4., 3.))]
    if k == 'reach': return [B('box', (1.6, 1.), (3.6, 3.)), B('disc', (.6,), (3.6+.8+.6+g, 3.1))]
    if k == 'lone': return [B('box', (1.6, .8), (4.1, 3.1), .2)]
def opening(b):                                      # pinch, shear of the two ends of a bent bar; bend of any body
    A = 1.; f = lambda x: (x-b.c); n = lambda x: np.exp(-((x-b.c-np.array([-b.dims[0], 0]))**2).sum(1)/.18)*np.where(x[:, 1] > b.c[1], 1., -1.)
    return [lambda x: np.c_[0*x[:, 0], n(x)], lambda x: np.c_[n(x), 0*x[:, 0]]]
def loadset(bs, soft):
    o = []
    for i, b in enumerate(bs):
        o += rigid_loads(b.poly(), i)
        if b.kind == 'hair': o += [(i, f) for f in opening(b)]
        elif soft: L = 2*max(b.h); q = np.array([math.cos(b.th), math.sin(b.th)]); m = np.array([-q[1], q[0]]); A = 4*b.h[0]*b.h[1]; o += [(i, lambda x, b=b, A=A: (x-b.c)*np.array([1., -1.])/A), (i, lambda x, b=b, q=q, m=m, A=A, L=L: m*(6*((x-b.c)@q/L)**2-.5)[:, None]/A)]
    return o
def slitsize(b):                                     # size near the slit of a bent bar: half its width, growing away
    R, t, g = b.dims; a, c = b.c+[-R-t/2, 0], b.c+[-R+t/2, 0]
    return lambda x: .5*g+.4*np.maximum(np.hypot(np.maximum(np.maximum(a[0]-x[:, 0], x[:, 0]-c[0]), 0), np.abs(x[:, 1]-a[1]))-g/2, 0)
def slittruth(bs, L, rho, fine):                     # the borrowed triangles, with my size rule (theirs does not see a slit in one body)
    from types import SimpleNamespace as NS
    import core as C, film as Fm
    W = [b.poly() for b in bs]; sc = NS(b=[NS(mu=b.mu, rho=b.rhob) for b in bs], room=(8., 6.), mu=1., rho=rho); ly = .5*rho**-.5 if rho else 1.; o = []
    for a, lo, fl, k in ((fine*1.6, .07, .004, .9), (fine, .045, .0012, .55)): z = Fm.fsize(W, (8., 6.), a, min(lo, ly*lo/.05), .5, fl, [corners(w) for w in W if len(corners(w))]); q = slitsize(bs[0]); o.append(C.FEM(sc, C.mesh(W, (8., 6.), lambda x: np.minimum(z(x), k*q(x))), L))
    o[1].own = C.pct(o[0].P, o[1].P)[0]; return o[1]
def marchtruth(bs, L, f, rho, n):                   # triangles, fixed pose, own old speed kept at the triangles' points
    from types import SimpleNamespace as NS
    import core as C, film as Fm
    W = [b.poly() for b in bs]; sc = NS(b=[NS(mu=b.mu, rho=b.rhob) for b in bs], room=(8., 6.), mu=1., rho=rho); M = C.mesh(W, (8., 6.), Fm.fsize(W, (8., 6.), .3, min(.045, .4*rho**-.5), .5, .003, [corners(w) for w in W if len(corners(w))])); lab = np.repeat(M[2], 16); V, T = M[:2]; r = C.trirule(4)[0]; xq = (V[T[:, 0]][:, None]+r[None, :, :1]*(V[T[:, 1]]-V[T[:, 0]])[:, None]+r[None, :, 1:]*(V[T[:, 2]]-V[T[:, 0]])[:, None]).reshape(-1, 2); o = np.zeros((n, len(f)))
    for k, j in enumerate(f):
        i, g = L[j]; push = np.where((lab == i+1)[:, None], g(xq)/(rho+bs[i].rhob), 0.); u = 0*xq
        for m in range(n): F = C.FEM(sc, M, [], uold=lambda x, l: u+push); u = np.stack([np.einsum('qi,ti->tq', F.B, F.z[F.G+d*F.N, 0]).ravel() for d in (0, 1)], 1); o[m, k] = (F.W.ravel()*(rho+bs[i].rhob)*(u*push).sum(1)).sum()
    return o
def run(t, keep={}):
    p = t.split(':'); k, g = p[0], float(p[1]); o = dict(rule='B', h=1., ts=1., nq=8, mu=1e6, rho=0., rhob=0., lay=0., fac=4., pw=4., w=1., tru=1, reg=1e-13, fine=.3, p=3, rig=0, qr=0, march=0, ml=-1)
    for s in p[2:]: a, v = s.split('='); o[a] = v if a == 'rule' else float(v)
    lay = [o['lay']*o['fac']**j for j in range(12) if o['lay']*o['fac']**j < .999*o['w']] if o['lay'] else []
    bs = build(k, g, o['h'], o['mu'], w=o['w'], rhob=o['rhob'], layers=lay, p=int(o['p']), rig=o['rig']); L = loadset(bs, o['mu'] < 1e5); W = [b.poly() for b in bs]; key = (k, g, o['mu'], o['rho'], o['rhob'], o['fine'])
    if key not in keep and o['tru']: keep[key] = slittruth(bs, L, o['rho'], o['fine']) if k in ('hair', 'arc') else truth(W, [b.mu for b in bs], rho=o['rho'], rhob=[b.rhob for b in bs], loads=L, fine=o['fine'])
    T = keep.get(key); a = time.time(); pts = points(W, ts=o['ts'], n=int(o['nq']), lay=.7*o['lay'], slit=slitsize(bs[0]) if k in ('hair', 'arc') else None); s = Scene(bs, h=o['h'], rule=o['rule'], rho=o['rho'], pw=o['pw']).assemble(pts, L).solve(o['reg'])
    if o['qr']: s.solveqr(pts, L)
    r = dict(task=t, n=s.n, pts=len(pts[0]), res=float('%.1g' % s.res), sec=round(time.time()-a, 1)); r['P'] = [float('%.7g' % v) for v in np.diag(s.P)]
    if T: e, lo, hi = misfit(s.P, T.P); r.update(worst=round(float(np.abs(e).max()), 2), mix=round(max(-lo, hi), 2), soft=round(hi, 2), err=e.round(2).tolist(), own=round(float(np.abs(T.own).max()), 3))
    if o['march']:
        n = int(o['march']); f = [0, 1] if o['ml'] < 0 else [int(o['ml'])]; A = s.march(f, n, o['reg']); km = key+('march',)
        if km not in keep: keep[km] = marchtruth(bs, L, f, o['rho'], n)
        r.update(marched=(100*(A/keep[km]-1)).round(2).tolist(), true=keep[km].round(7).tolist())
    s.pts = pts; s.T = T; s.L = L; return r, s
def kicks(t, g0, g1, n):                             # n small moves of the gap: each load's power against a smooth line (polynomial of degree 6 in log gap over the whole way)
    G = np.geomspace(g0, g1, n); k, rest = t.split(':', 1); P = np.array([run('%s:%.10g:%s:tru=0' % (k, g, rest))[0]['P'] for g in G]); u = np.linspace(-1, 1, n); y = np.log(P); A = np.polynomial.chebyshev.chebvander(u, 7); e = 100*(y-A@np.linalg.lstsq(A, y, rcond=None)[0]); d = 100*np.diff(y, 3, axis=0)/8
    return dict(task='kicks '+t, off=[round(float(v), 3) for v in np.abs(e).max(0)], third=[round(float(v), 3) for v in np.abs(d).max(0)], worst=round(float(np.abs(e).max()), 3), mix=0, soft=round(float(np.abs(d).max()), 3), pts=0, n=n, res=0, P=P[:, :3].tolist())
if __name__ == '__main__':
    f = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        if t.startswith('kicks='): a, b, c, t = t[6:].split(',', 3); r = kicks(t, float(a), float(b), int(c))
        else: r, s = run(t)
        print({k: v for k, v in r.items() if k != 'P'}, flush=True); f.write(json.dumps(r)+'\n'); f.flush()
