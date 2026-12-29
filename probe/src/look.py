"""python look.py OUT key=val,... scene ...   scenes: film.scene kinds  kind:gap:mu ; shape:name:mu ; bent:shape:curv:mu ; mid:shape:gap:mu ; bars:gap"""
import sys, json, time
from film import *
from foot import *
from layer import *
import shapes as sh_
def build(t, f, o):
    k, *a = t.split(':'); g_ = lambda k_, z, c=float: c(o.get(k_, z)); kw = dict(hb=g_('hb', .5)*f, w=g_('w', 1), p=g_('pb', 3, int), fine=g_('fine', 4, int), rf=g_('rf', 3), loc=g_('loc', 1)*f, part=g_('part', 2), cuts=eval(o['cuts'].replace('_', ',')) if 'cuts' in o else None, split=g_('split', 1, int), marks=g_('marks', 2, int), ccut=g_('ccut', 1, int), rigid=bool(g_('rig', 0, int))); C = (4.2, 3.05); rho = 0.
    if a and a[-1].startswith('r'): rho = float(a.pop()[1:])
    B = lambda s, c, th=0., mu=1e6, **q: Foot(s, Rigid(c, th), mu, **{**kw, **q})
    if k == 'shape':
        s = dict(L=lambda: sh_.ell(1.6, .6), taper=lambda: sh_.taper(3., .6), rotor=lambda: sh_.rotor(), disc=lambda: disc(.8, 120), box=lambda: boxshape(1.6, 1.2), plate=lambda: boxshape(3., .1))[a[0]](); b = [B(s, C, .3, float(a[1]))]
    elif k == 'bent': s = ((2., .3), (4., .05), (1.6, 1.2))[int(a[0])]; b = [Foot(boxshape(*s), Bend(C, .2, float(a[1])), float(a[2]), seg=.08, **kw)]
    elif k == 'fork': g, m = float(a[0]), float(a[1]); z = float(a[2]) if len(a) > 2 else 0.; b = [B(Shape([[-.8, -.6], [.8, -.6], [.8, .6], [z+g/2, .6], [z+g/2, -.2], [z-g/2, -.2], [z-g/2, .6], [-.8, .6]]), C, .2, m)]
    elif k == 'sheet': b = [B(boxshape(3., float(a[0])), C, .3, float(a[1]))]
    elif k == 'ring': A, H, c, m = [float(z) for z in a[:4]]; b = [Foot(boxshape(A, H), Bend(C, .2, c), m, seg=.08, **kw)]
    elif k == 'mid': A, H = ((3., .1), (1.6, 1.2))[int(a[0])]; b = [B(boxshape(A, H), (4.2, 2.4), 0., float(a[2])), B(boxshape(.3, 1.), (4.25, 2.4+H/2+float(a[1])+.5))]
    elif k == 'bars': g = float(a[0]); b = [B(boxshape(2., .3), (4.2, 3.05-.15-g/2)), B(boxshape(2., .3), (4.2, 3.05+.15+g/2))]
    else:
        q = scene(k, float(a[0]), float(a[1]), f); b = [Foot(disc(.8, 120) if z.sh.R else z.sh, z.mp, z.mu, **kw) for z in q.b]
    q = {k_: (tuple(float(z) for z in o[k_].split('/')) if o[k_] else ()) for k_ in ('Ls', 'pose') if k_ in o}; q |= {k_: int(o[k_]) for k_ in ('p', 'phi', 'wall') if k_ in o}; q |= {k_: float(o[k_]) for k_ in ('D', 'DP') if k_ in o}
    sc = FScene(b, h=f, rho=rho, **q); sc.ends = k == 'ring'; return sc
def ld(sc):
    o = [l for i, b in enumerate(sc.b) for l in loads(b, i, b.mu < 1e5)]
    if getattr(sc, 'ends', 0):                     # pull the two ends of a bent bar apart, and slide them past each other
        b = sc.b[0]; h = b.sh.box[1][0]
        def end(k):
            def f(x): X, Y = b.mp.inv(x); v = np.sign(X[0])*np.clip((abs(X[0])-.7*h)/(.3*h), 0, 1); n = np.stack([X[1], X[2]] if k == 0 else [Y[1], Y[2]], 1); return n/np.hypot(*n.T)[:, None]*v[:, None]*(1. if k == 0 else np.sign(X[0])[:, None]*np.sign(X[0])[:, None])
            return f
        o += [(0, end(0)), (0, end(1))]
    return o
def cr_(P):
    o = []
    for p in P: a, b = p-np.roll(p, 1, 0), np.roll(p, -1, 0)-p; t = np.abs(np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))); o += [p[t > .3]] if (t > .3).any() else []
    return o
def msh(sc, W, a, lo, hi, fl, first, r):
    M = mesh(W, sc.room, fsize(W, sc.room, a, lo, hi, fl, cr_(W)))
    return strips(M, W, cuts(lo, sc.rho**-.5, r, first)) if sc.rho else M
def truths(t, sc, W, L):
    q = [FEM(sc, msh(sc, W, a, lo, .5, fl, c, r), L) for a, lo, fl, c, r in ((.5, .07, .004, .8, 2.), (.3, .045, .0015, .5, 1.7))]; return q[1], pct(q[0].P, q[1].P)[0]
def pts(sc, W, ng=6, f=1.): return mpts(msh(sc, W, .45, .08, .35*min(1, 1.4*f), .004, .8, 2.5), ng)
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); o = dict(z.split('=') for z in sys.argv[2].split(',') if z)
    for t in sys.argv[3:]:
        ref = None
        for f in [float(z) for z in o.get('f', '1').split('/')]:
            s = time.time(); sc = build(t, f, o); W = [b.world() for b in sc.b]; L = ld(sc)
            if ref is None: ref, own = truths(t, sc, W, L); st = time.time()-s
            s = time.time(); x, w, lab = pts(sc, W, int(o.get('ng', 6)), f); sc.assemble(x, w, lab, L); ta = time.time()-s; sc.solve(); e, a, z = pct(sc.P, ref.P); r = dict(task=t, set=sys.argv[2], cell=f, err=e.round(2).tolist(), mix=[round(float(a), 2), round(float(z), 2)], truth=own.round(2).tolist(), n=sc.nlive, nf=sc.nf, pts=len(x), res=float('%.1g' % sc.res), sec=[round(st, 1), round(ta, 1), round(time.time()-s-ta, 1)]); print(json.dumps(r), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
