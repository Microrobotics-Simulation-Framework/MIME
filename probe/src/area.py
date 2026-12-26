"""the parts fill the fluid exactly: area against room less bodies; and points inside solids"""
import sys, numpy as np, scenes, vform, iface, time
from hard import make as hm
from wide import make as wm
for nm, sc, nb in [(s+str(g), wm(s, g), 1) for s, g in (('level', .5), ('tilt', .001), ('round', .1), ('plate', .1), ('nook', .03))]+[(s, *hm(s, .1)) for s in ('gate', 'cee', 'chamber', 'pair', 'slot', 'valve')]+[('disc', scenes.FILM['disc'](.01)[0], 1)]:
    P = np.zeros((nb, 3)); S = iface.placed(sc, P); t = time.time(); r = []
    for key, inn in vform.bits(sc):
        b = vform.Bit(sc, S, key, inn); q, _, _, _ = vform.pieces(b, 1., scenes.OFF); w = sum(vform.quad(p, 4)[1].sum() for p in q); A = abs(vform.area(b.outer))-sum(abs(vform.area(np.array(p))) if k == 'p' else vform.area(b.obst[-1]) for k, p in b.curves[1:]); r.append((len(q), len(b.C), '%.1e' % (sum(map(vform.area, q))-A), '%.1e' % (w-A)))
    print(nm, r, '%.1fs' % (time.time()-t), flush=True)
