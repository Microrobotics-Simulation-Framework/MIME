"""tests aimed at young cuts: plate ends, narrow openings, contact, several ends in one cell, corners, integration points"""
from scn import *
def err(b, s, cfg, o, h, f, ng, R, I, M, sc, **g):
    old = {a: getattr(one, a) for a in g}
    for a, v in g.items(): setattr(one, a, v)
    try:
        A, S = lattice(b, s, cfg, o, h, f, ng); v, _ = verr(S, I, M, sc, o); div = (S.G[0]+S.G[3])@(S.u@M); P = np.stack([np.bincount(S.pc, S.W*div[:, k], S.npc) for k in range(M.shape[1])]); tl = [z for (x, y), z in getattr(S, 'tl', {}).items() if x < y]
        return dict(d=np.round(np.diag(M.T@A@M)/np.diag(M.T@R@M)-1, 7).tolist(), v=v[0], l2=v[1], lost=(np.abs(P).sum(1)/2/sc).tolist(), young=float(min(tl, default=1)), tied=sum(z < 1 for z in tl), nt=sum(q[2] < 1 for q in S.tn), N=S.N)
    except Exception as e: return dict(bad=traceback.format_exc()[-200:])
    finally:
        for a, v in old.items(): setattr(one, a, v)
SET = dict(all=(ALL, {}), xtie=(dict(ALL, tie=0), {}), R25=(ALL, dict(REACH=.25)), R1=(ALL, dict(REACH=1.)), C01=(ALL, dict(CT=.01)), C1=(ALL, dict(CT=1.)), pres=(PRES, {}))
def ends(d):
    """plate whose ends lie d cells past a lattice line, cells all alike"""
    for h in (1., .5, .25, .125):
        x = 1.5+d*h; b = [box((0, .137), 2*x, .03, 0)]; R, I = refs(b, (.35,))[0]; M = np.array([[0, 1., 0], [0, 0, 1]]).T; sc = rebase(b, M)
        for nm, (cfg, g) in SET.items(): out(test='ends', delta=d, h=h, form=nm, **err(b, [Src(1.15*h, b[0])], cfg, O, h, 1., 5, R, I, M, sc, **g))
def near(g):
    """plate across the room, gaps g and .3 or g and g at its ends, cells at the gaps x times the gap"""
    r = np.random.default_rng([31, int(1e5*g)])
    for g2 in (g, .3):
        t = .05; lo, hi = .03-3.65+g2, .03+3.65-g; b = [box(((lo+hi)/2, .21), hi-lo, t, 0)]; R, I = refs(b, (.35,))[0]; M = np.array([[0, 1., 0]]).T; sc = rebase(b, M)
        for x in (4, 2, 1, .5):
            s = [Src(.575, b[0])]+[Src(lev(min(1, x*G)), p=np.array([X, .21+z*t/2])) for X, G in ((lo-g2/2, g2), (hi+g/2, g)) for z in (-1, 1)]
            for i in range(5):
                o = O+r.uniform(-.5, .5, 2)
                for nm in ('all', 'xtie'): cfg, k = SET[nm]; out(test='near', g=g, g2=g2, x=x, i=i, form=nm, **err(b, s, cfg, o, 1., 1., 9, R, I, M, sc, **k))
def contact(kind, cells):
    """one end of a moving plate comes to rest on a wall (room) or on a held body (tee); the other end stays open"""
    t = .05; M = np.zeros((3 if kind == 'room' else 6, 1)); M[1] = 1; f = float(cells)
    for i in range(3):
        o = O+np.random.default_rng([7, i]).uniform(-.5, .5, 2)
        for g in (.1, .03, .01, .003, 1e-3, 1e-4, 1e-6, 1e-9, 0., -1e-9, -1e-6, -1e-3, -.02):
            X = .03+3.65 if kind == 'room' else 1.2; lo, hi = .03-3.65+.1, X-g; b = [box(((lo+hi)/2, .21), hi-lo, t, 0)]+([] if kind == 'room' else [box((X+.1, 0), .2, 14, 0)]); sc = np.array([1.])
            try: R, I = refs(b, (.4,))[0]; F = float(R[1, 1])
            except Exception as e: R = I = None; F = None
            q = max(abs(g), f); s = [Src(lev(.5), z) for z in b]+[Src(lev(.1), p=np.array([lo-.05, .21+z*t/2])) for z in (-1, 1)]+[Src(lev(q), p=np.array([X, .21+z*t/2])) for z in (-1, 1)]
            for nm in ('all', 'xtie', 'pres'):
                cfg, k = SET[nm]
                try: A, S = lattice(b, s, cfg, o, 1., 1., 9); tl = [z for (x, y), z in getattr(S, 'tl', {}).items() if x < y]; out(test='contact', kind=kind, cells=f, i=i, g=g, form=nm, F=float(A[1, 1]), ref=F, young=min(tl, default=1), tied=sum(z < 1 for z in tl), nreg=S.nreg)
                except Exception as e: out(test='contact', kind=kind, cells=f, i=i, g=g, form=nm, bad=str(e)[-200:])
def many(kind):
    """several ends or arms in one cell; all bodies move as one"""
    r = np.random.default_rng([11, len(kind)])
    for e in ((.4, .1, .03) if kind == 'two' else (.4, .2, .08) if kind == 'comb' else (.3, .8, 1.5)):
        if kind == 'two': b = [box((-e/2-.9, .1), 1.8, .04, 0), box((e/2+.9, .1), 1.8, .04, 0)]
        if kind == 'comb': b = [box(((j-1.5)*e, .1*(-1)**j), .03, 1.6, 0) for j in range(4)]
        if kind == 'vee': b = [box((.75*np.cos(z), .75*np.sin(z)), 1.5, .05, z) for z in (.3, .3+e)]
        n = len(b); M = np.stack([np.tile([1., 0, 0], n), np.tile([0, 1., 0], n), np.concatenate([[-B.c[1], B.c[0], 1.] for B in b])], 1); R, I = refs(b, (.35,))[0]; sc = np.array([1, 1, 1.6])
        for i in range(3):
            o = O+r.uniform(-.5, .5, 2)
            for h in (1., .5, .25, .125):
                for nm in ('all', 'xtie', 'xsplit', 'pres'): out(test=kind, e=e, i=i, h=h, form=nm, **err(b, [Src(1.15*h, z) for z in b], SET[nm][0] if nm in SET else FO[nm], o, h, 1., 7, R, I, M, sc))
def pts(k):
    """error against the number of integration points a direction, other scenes than the scored ones"""
    kind, b, s, M, _, o = scene(k, 77); sc = rebase(b, M); R, I = refs(b, (.35,))[0]
    for ng in (4, 5, 6, 7, 9, 12, 16, 21):
        for nm in ('all', 'xown', 'pres'): out(test='pts', k=k, kind=kind, ng=ng, form=nm, **err(b, s, FO[nm], o, 1., 1., ng, R, I, M, sc))
if __name__ == '__main__':
    a = sys.argv; f = dict(ends=lambda x: ends(float(x)), near=lambda x: near(float(x)), contact=lambda x: contact(*x.split(':')), many=many, pts=lambda x: pts(int(x)))[a[1]]
    for x in a[2:]:
        try: f(x)
        except Exception: out(test=a[1], arg=x, bad=traceback.format_exc()[-400:])
