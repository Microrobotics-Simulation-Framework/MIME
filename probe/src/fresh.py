"""Fresh scenes. python fresh.py OUT SEED FIRST LAST [key=val,...]: whole and half cells against fitted triangles. The seed is drawn by somebody else after the freeze.
Four kinds in turn: 0 two bodies (or a body over a wall) close together; 1 one odd shape; 2 one bent bar or sheet, up to nearly closed; 3 a narrow stiff post over a soft face. Half of them in dense water."""
import sys, json, time
from look import *
def dist2(P, Q):
    f = lambda P, Q: min(segway(P[:, 0], P[:, 1], a, b)[0].min() for a, b in zip(Q, np.roll(Q, -1, 0))); return min(f(P, Q), f(Q, P))
def place(s, th, mu, fixed, u, g, C):              # push shape s along direction u away from the fixed outline until the least gap is g
    lo, hi = 0., 6.; s_ = Shape(fixed)
    for _ in range(40):
        t = (lo+hi)/2; P = Rigid(C+t*u, th).fwd(s.poly); bad = s_.inside(P[:, 0], P[:, 1]).any() or Shape(P).inside(fixed[:, 0], fixed[:, 1]).any() or dist2(P, fixed) < g
        if bad: lo = t
        else: hi = t
    return Foot(s, Rigid(C+hi*u, th), mu)
def body(r):
    k = r.integers(4)
    if k == 0: return disc(r.uniform(.4, .9), 120)
    if k == 1: return boxshape(r.uniform(.8, 2.), r.uniform(.5, 1.2))
    if k == 2: return boxshape(r.uniform(1.5, 3.), r.uniform(.05, .3))
    a = np.arange(120)*2*np.pi/120; return Shape(np.stack([r.uniform(.7, 1.1)*np.cos(a), r.uniform(.3, .6)*np.sin(a)], 1), curved=True)
def make(seed, n, f=1.):
    for t in range(50):
        r = np.random.default_rng([seed, n, t]); k = n % 4; C = np.array([4.2, 3.05])+r.uniform(-.2, .2, 2); g = 10**r.uniform(-2.5, -.5); mu = lambda: 10**r.uniform(0, 6); th = r.uniform(0, 2*np.pi); rho = 10**r.uniform(2, 4) if (n//4) % 2 else 0.; off = tuple(r.uniform(0, 1, 2)); sc = None
        if k == 0:
            if r.random() < .3:
                s = body(r); P = Rigid((0, 0), th).fwd(s.poly); b = [Foot(s, Rigid((C[0], g-P[:, 1].min()), th), mu(), hb=.5*f, loc=f)]
            else: s, q = body(r), body(r); a = r.uniform(0, 2*np.pi); u = np.array([np.cos(a), np.sin(a)]); m1, m2 = mu(), mu(); A = Foot(s, Rigid(C-.6*u, th), m1, hb=.5*f, loc=f); z = place(q, r.uniform(0, 6.28), m2, A.P, u, g, C-.6*u); b = [A, Foot(q, z.mp, m2, hb=.5*f, loc=f)]
        if k == 1:
            j = r.integers(3); s = sh_.ell(r.uniform(1.2, 2.), r.uniform(.2, .6)) if j == 0 else sh_.taper(r.uniform(1.5, 3.), r.uniform(.3, .8)) if j == 1 else sh_.rotor(r.uniform(.3, .5), r.uniform(.5, 1.), r.uniform(.06, .16), int(r.integers(2, 6))); g = 0; b = [Foot(s, Rigid(C, th), mu(), hb=.5*f, loc=f)]
        if k == 2: A = r.uniform(2., 4.); H = 10**r.uniform(-1.7, -.3); c = min(r.uniform(.2, 1.6), .7*2/H); c = min(c, (2*np.pi)/(A+max(H, .02)+g)); b = [Foot(boxshape(A, H), Bend(C, th, c), mu(), hb=.5*f, loc=f, seg=.08)]
        if k == 3: H = 10**r.uniform(-1.2, .1); s = boxshape(r.uniform(1.5, 3.), H); m = 10**r.uniform(1, 3); b = [Foot(s, Rigid(C-[0, .5], 0.), m, hb=.5*f, loc=f)]; q = boxshape(r.uniform(.2, .6), 1.); t_ = r.uniform(-.1, .1); z = Rigid((C[0]+r.uniform(-.5, .5), 0.), t_); P = z.fwd(q.poly); b.append(Foot(q, Rigid((z.c[0], C[1]-.5+H/2+g-P[:, 1].min()), t_), 1e6, hb=.5*f, loc=f))
        lo = min(p.P.min() for p in b); hi = [max(p.P[:, d].max() for p in b) for d in (0, 1)]
        if lo > .002 and hi[0] < 7.998 and hi[1] < 5.998: break
    return FScene(b, h=f, rho=rho, off=off), dict(kind=int(k), gap=float(g), mu=[float('%.3g' % z.mu) for z in b], rho=float('%.3g' % rho))
if __name__ == '__main__':
    seed, a, z = [int(v) for v in sys.argv[2:5]]; o = dict(v.split('=') for v in sys.argv[5].split(',')) if len(sys.argv) > 5 else {}
    for n in range(a, z):
        ref = None
        for f in [float(v) for v in o.get('f', '1/.5').split('/')]:
            try:
                sc, d = make(seed, n, f); W = [b.world() for b in sc.b]; L = ld(sc)
                if ref is None: ref, own = truths('', sc, W, L)
                s = time.time(); x, w, lab = pts(sc, W, int(o.get('ng', 5)), f); sc.assemble(x, w, lab, L).solve(); e, p, q = pct(sc.P, ref.P); r = dict(task='%d:%d' % (seed, n), set='', cell=f, **d, err=e.round(2).tolist(), mix=[round(float(p), 2), round(float(q), 2)], truth=own.round(2).tolist(), n=sc.nlive, nf=sc.nf, pts=len(x), res=float('%.1g' % sc.res), sec=round(time.time()-s, 1))
            except Exception as ex: r = dict(task='%d:%d' % (seed, n), set='', cell=f, failed=repr(ex))
            print(json.dumps(r), flush=True); open(sys.argv[1], 'a').write(json.dumps(r)+'\n')
