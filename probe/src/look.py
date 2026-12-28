"""python look.py OUT key=val,... scene ...   scenes: film.scene kinds  kind:gap:mu ; shape:name:mu ; bent:shape:curv:mu ; mid:shape:gap:mu ; bars:gap"""
import sys, json, time
from film import *
from foot import *
from layer import *
import shapes as sh_
def build(t, f, o):
    k, *a = t.split(':'); hb = float(o.get('hb', .5))*f; w = float(o.get('w', 1.)); kw = dict(hb=hb, w=w, p=int(o.get('pb', 3)), fine=int(o.get('fine', 0)), rf=float(o.get('rf', 3)), loc=float(o.get('loc', 1))*f, cor=tuple(float(z) for z in o['cor'].split('/')) if 'cor' in o else (), pf=int(o.get('pf', 3)), fre=int(o.get('fre', 1)), cR=float(o.get('cR', 1)), cang=int(o.get('cang', 2)), **({'rigid': bool(int(o['rig']))} if 'rig' in o else {})); C = (4.2, 3.05); rho = 0.
    B = lambda s, c, th=0., mu=1e6, **q: Foot(s, Rigid(c, th), mu, **{**kw, **q})
    if a and a[-1].startswith('r'): rho = float(a.pop()[1:])
    if k == 'shape':
        kw['fine'] = kw['fine'] or dict(L=2, rotor=4).get(a[0], 0)+int(round(-math.log2(f)))*0
        s = dict(L=lambda: sh_.ell(1.6, .6), taper=lambda: sh_.taper(3., .6), rotor=lambda: sh_.rotor(), disc=lambda: disc(.8, 120), box=lambda: boxshape(1.6, 1.2), plate=lambda: boxshape(3., .1))[a[0]](); b = [B(s, C, .3, float(a[1]))]
    elif k == 'bent': s = ((2., .3), (4., .05), (1.6, 1.2))[int(a[0])]; b = [Foot(boxshape(*s), Bend(C, .2, float(a[1])), float(a[2]), seg=.08, **kw)]
    elif k == 'mid': A, H = ((3., .1), (1.6, 1.2))[int(a[0])]; b = [B(boxshape(A, H), (4.2, 2.4), 0., float(a[2])), B(boxshape(.3, 1.), (4.25, 2.4+H/2+float(a[1])+.5))]
    elif k == 'bars': g = float(a[0]); b = [B(boxshape(2., .3), (4.2, 3.05-.15-g/2)), B(boxshape(2., .3), (4.2, 3.05+.15+g/2))]
    else:
        q = scene(k, float(a[0]), float(a[1]), f); b = [Foot(disc(.8, 120) if z.sh.R else z.sh, z.mp, z.mu, **kw) for z in q.b]
    q = {k_: (tuple(float(z) for z in o[k_].split('/')) if o[k_] else ()) for k_ in ('Ls', 'pose') if k_ in o}; q |= {k_: int(o[k_]) for k_ in ('p', 'nkU', 'nkZ', 'phi', 'b1') if k_ in o}; q |= {k_: float(o[k_]) for k_ in ('D', 'DP') if k_ in o}
    return FScene(b, h=f, rho=rho, **q)
def ld(sc): return [l for i, b in enumerate(sc.b) for l in loads(b, i, b.mu < 1e5)]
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
