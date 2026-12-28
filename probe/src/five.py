import sys, json, time
from film import *
def make(kind, a, f):
    v = [float(z) for z in a]; C = (4.2, 3.05); hb = .5*f
    if kind == 'bent':                             # shape no., curvature, stiffness, degree along, coat
        A, B = ((2., .3), (4., .05), (1.6, 1.2))[int(v[0])]; w = v[4]; near = tuple(t for t in (.15, .05, .0167) if t > B/4 or t == .15 or t == .05); return Scene([Body(boxshape(A, B), Bend(C, .2, v[1]), v[2], hb=hb, p=(int(v[3]), 3), w=w, near=tuple(t*min(1, w) for t in near))], h=f)
    if kind == 'light':                            # density/step, ladder (1) or not (0)
        ar = v[0]; near = [.15, .05]
        while v[1] and near[-1] > .8*ar**-.5: near.append(near[-1]/3)
        b = Body(boxshape(4., .06), Rigid(C, .2), 100., hb=hb, p=(4, 3), near=tuple(near)); b.rho = -.999*ar; return Scene([b], h=f, rho=ar)
    if kind == 'mid':                              # 0 sheet / 1 block, gap, rule 0 p / 1 F, stiffness
        A, B = ((3., .1), (1.6, 1.2))[int(v[0])]; near = (.15, .05, .0333) if v[0] == 0 else (.15, .05); b = Body(boxshape(A, B), Rigid((4.2, 2.4), 0.), v[3], hb=hb, near=near); c = Body(boxshape(.3, 1.), Rigid((4.25, 2.4+B/2+v[1]+.5), 0.), 1e6, hb=hb); return Scene([b, c], h=f, rule='pF'[int(v[2])])
    if kind == 'bars': g = v[0]; mk = lambda y: Body(boxshape(2., .3), Rigid((4.2, y), 0.), 1e6, hb=hb); return Scene([mk(3.05-.15-g/2), mk(3.05+.15+g/2)], h=f, rule='pF'[int(v[1])])
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        kind, *a = t.split(':'); ref = None
        for f in (1., .5):
            sc = make(kind, a, f); W = [b.world(.04) for b in sc.b]; L = allloads(sc); cr = [b.world() for b in sc.b]; ar = sc.rho; ly = .5*ar**-.5 if ar else 1.
            if kind == 'mid' and a[3]: L = loads(sc.b[0], 0, True)+loads(sc.b[1], 1, False)
            if ref is None: q = [FEM(sc, mesh(W, sc.room, fsize(W, sc.room, a_, min(lo, 1.2*lo/.07*ly), .5, fl, cr)), L) for a_, lo, fl in ((.5, .07, .004), (.3, .045, .0012))]; ref = q[1]; tr = pct(q[0].P, ref.P)[0].round(2).tolist()
            s = time.time(); x, w, lab = mpts(mesh(W, sc.room, fsize(W, sc.room, .45, min(.08, ly), .35, .004, cr)), 6); sc.assemble(x, w, lab, L).solve(); e, lo, hi = pct(sc.P, ref.P); r = dict(task=t, cell=f, err=e.round(2).tolist(), mix=[round(float(lo), 2), round(float(hi), 2)], truth=tr, n=sc.nlive, pts=len(x), res=float('%.1g' % sc.res), sec=round(time.time()-s, 1)); print(json.dumps(r), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
