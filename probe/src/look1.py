from shapes import *
import time
def neg(f): return lambda X, Y: [-r for r in f(X, Y)]
def both(f): return lambda X, Y: f(X, Y)+[-r for r in f(X, Y)]
D = disc(.8); rp = D.ramps; ref = {}
for mu in (100., 1e6):
    for nm, rm, kw, h in (('out', rp, {}, 1), ('in', neg(rp), {}, 1), ('both', both(rp), {}, 1), ('out p4', rp, dict(p=(4, 4)), 1), ('out hb .25', rp, dict(hb=.25), 1), ('out h .5', rp, {}, .5), ('out hb .25 p4', rp, dict(hb=.25, p=(4, 4)), 1), ('out hb.35', rp, dict(hb=.35), 1), ('both hb.25', both(rp), dict(hb=.25), 1)):
        D.ramps = rm; b = Body(D, Rigid((4.1, 3.05), .2), mu, fit=False, share='box', **kw); sc = Scene([b], h=h); L = loads(b, 0, False); W = b.world()
        if mu not in ref: ref[mu] = FEM(sc, mesh([W], sc.room, near([W], .04, .35, .5)), L)
        x, w, lab = mpts(mesh([W], sc.room, near([W], .08, .4, .3)), 6); sc.assemble(x, w, lab, L).solve(); print(mu, nm, sc.nlive, pct(sc.P, ref[mu].P)[0].round(2), '%.0e' % sc.res, flush=True)
