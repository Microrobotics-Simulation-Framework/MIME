from march2 import *
room = Room(0, 0, 16, 12, .5); r = np.random.default_rng(3)
for name in ('box', 'tri'):
    bd = form(name, .5, star=1)[0]; print(name, 'columns', bd.ns, 'rows', bd.nr, 'D %.3f far %.3f tf %.3f area %.4f J %.4f' % (bd.D, bd.far, bd.tf, bd.area, bd.J))
    X, Y = r.uniform(-2, 2, (2, 500)); S, t = bd.back(X, Y); k = t > 0; x, y = bd.xy(S[k], t[k]); print('back and forth', abs(x-X[k]).max(), abs(y-Y[k]).max())
    for q in ((4.15, 3.05, 0.), (4.3, 3.1, .4), (4., 3., 1.)):
        a = [Mats(bd, room, q, nq=n) for n in (6, 9)]; m = a[0]; print('area', sum(P.w.sum() for P in m.P)-(48-bd.area), 'pieces', m.npc, 'n', 2*m.free.sum(), 'points doubled: M %.1e K %.1e' % tuple(abs(u-v).max()/abs(v).max() for u, v in ((a[0].M, a[1].M), (a[0].Kxx, a[1].Kxx))), 'pair', pairconst(m).round(4)[:3])
