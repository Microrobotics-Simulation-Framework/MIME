import sys, json, time, os
RULES = os.environ.get('RULES', 'p').split(',')
from shapes import *
from scipy.spatial import cKDTree
def fsize(polys, room, a=.35, lo=.05, hi=.5, floor=1e-3, cr=()):
    """triangle size: small where two surfaces are close (sum of the ways to the two nearest different surfaces)"""
    T = [cKDTree(cap(P, .01)) for P in polys]; C = cKDTree(np.concatenate(cr)) if len(cr) else None
    def f(x):
        d = [t.query(x)[0] for t in T]+[x[:, 0], room[0]-x[:, 0], x[:, 1], room[1]-x[:, 1]]; d = np.sort(np.array(d), 0); s = np.minimum(np.minimum(hi, lo+a*d[0]), np.maximum(a*(d[0]+d[1]), floor)); return np.minimum(s, floor+a*C.query(x)[0]) if C else s
    return f
def scene(kind, g, mu=1e6, f=1., rule='p', **kw):
    hb = .5*f; B = lambda a, b, c, th=0.: Body(boxshape(a, b), Rigid(c, th), mu, hb=hb, **kw); D = lambda c: Body(disc(.8, 720), Rigid(c, 0.), mu, hb=hb, fit=False, **kw)
    lift = lambda a, b, th: b/2*math.cos(th)+a/2*abs(math.sin(th))
    if kind == 'floor': b = [B(1.6, 1.2, (4.2, .6+g))]
    if kind == 'floort': b = [B(1.6, 1.2, (4.2, g+lift(1.6, 1.2, .1)), .1)]
    if kind == 'dfloor': b = [D((4.2, .8+g))]
    if kind == 'discs': b = [D((4.2-.8-g/2, 3.1)), D((4.2+.8+g/2, 3.1))]
    if kind == 'boxes': b = [B(1.6, 1.2, (4.2, 3.1-.6-g/2)), B(1.6, 1.2, (4.4, 3.1+.6+g/2))]
    if kind == 'boxt': b = [B(1.6, 1.2, (4.2, 3.1-.6-g/2)), B(1.6, 1.2, (4.4, 3.1-g/2+g+lift(1.6, 1.2, .1)), .1)]
    if kind == 'sheets': b = [B(3., .1, (4.2, 3.1-.05-g/2)), B(3., .1, (4.4, 3.1+.05+g/2))]
    if kind == 'corner': b = [B(1.6, 1.2, (.8+g, .6+g))]
    if kind == 'dcorner': b = [D((.8+g, .8+g))]
    if kind == 'three': b = [B(1.6, 1.2, (4.2-.8-g/2, .6+g)), B(1.6, 1.2, (4.2+.8+g/2, .6+g))]
    return Scene(b, h=f, wz=kw.get('w', 1.), rule=rule)
def allloads(sc): return [l for i, b in enumerate(sc.b) for l in loads(b, i, b.mu < 1e5)]
def rel(sc):                                       # mixtures that press: one body, or both against each other
    return None
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        kind, g, mu = t.split(':'); g, mu = float(g), float(mu); ref = None
        for rule, f in [(r, f) for r in RULES for f in (1., .5)]:
            sc = scene(kind, g, mu, f, rule); W = [b.world() for b in sc.b]; L = allloads(sc); cr = [b.world() for b in sc.b if not b.sh.curved]
            if ref is None: q = [FEM(sc, mesh(W, sc.room, fsize(W, sc.room, a, lo, .5, fl, cr)), L) for a, lo, fl in ((.5, .07, .006), (.3, .045, .002))]; ref = q[1]; print(t, 'truth', ref.n, pct(q[0].P, ref.P)[0].round(2), flush=True)
            s = time.time(); x, w, lab = mpts(mesh(W, sc.room, fsize(W, sc.room, .45, .08, .35, .008, cr)), 6); sc.assemble(x, w, lab, L).solve(); e, a, z = pct(sc.P, ref.P); r = dict(task=t, rule=rule, cell=f, err=e.round(2).tolist(), mix=[round(float(a), 2), round(float(z), 2)], n=sc.nlive, pts=len(x), res=float('%.1g' % sc.res), sec=round(time.time()-s, 1)); print(json.dumps(r), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
