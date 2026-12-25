"""narrow places: error against the number of integration points, the net volume the rows cannot meet, and volume moved between cells"""
from scn import *
FO['xfade'] = dict(ALL, fade=0); FO['bare'] = dict(ALL, fade=0, tie=0)
def one_(b, s, M, o, R, I, nm, ng):
    sc = rebase(b, M); A, S = lattice(b, s, FO[nm], o, 1., 1., ng); v, _ = verr(S, I, M, sc, o); U = S.u@M; div = (S.G[0]+S.G[3])@U; n = len(S.tree.L)
    P = np.stack([np.bincount(S.a, S.W*div[:, k], n) for k in range(M.shape[1])]); Q = np.stack([np.bincount(S.pc, S.W*div[:, k], S.npc) for k in range(M.shape[1])])
    return dict(d=np.round(np.diag(M.T@A@M)/np.diag(M.T@R@M)-1, 6).tolist(), v=v[0], net=(np.abs(S.volR@U).max(0)/sc).tolist(), cell=(np.abs(P).max(1)/sc).tolist(), cells=(np.abs(P).sum(1)/2/sc).tolist(), piece=(np.abs(Q).sum(1)/2/sc).tolist(), res=S.res, faded=sum(0 < z < 1 for z in getattr(S, 'st', {}).values()))
def scenes(k):
    kind, b, s, M, _, o = scene(k); R, I = refs(b, (.4,))[0]
    for ng in ((5, 7, 9, 12, 16, 20) if kind in ('slot', 'hole', 'film') else (5,)):
        for nm in ('all', 'xown', 'pres') if ng in (9, 16) else ('all',): out(test='scene', k=k, kind=kind, ng=ng, form=nm, **one_(b, s, M, o, R, I, nm, ng))
    for nm in ('xfade', 'bare'): out(test='scene', k=k, kind=kind, ng=9 if len(b) else 5, form=nm, **one_(b, s, M, o, R, I, nm, 9))
def deep(g):
    r = np.random.default_rng([31, int(1e5*g)]); t = .05; lo, hi = .03-3.65+g, .03+3.65-g; b = [box(((lo+hi)/2, .21), hi-lo, t, 0)]; R, I = refs(b, (.35,))[0]; M = np.array([[0, 1., 0]]).T
    s = [Src(.575, b[0])]+[Src(lev(g), p=np.array([X, .21+z*t/2])) for X in (lo-g/2, hi+g/2) for z in (-1, 1)]
    for i in range(4):
        o = O+r.uniform(-.5, .5, 2)
        for ng in (5, 9, 12, 16, 20): out(test='deep', g=g, i=i, ng=ng, form='all', **one_(b, s, M, o, R, I, 'all', ng))
if __name__ == '__main__':
    for x in sys.argv[2:]:
        try: (scenes if sys.argv[1] == 'scenes' else deep)(int(x) if sys.argv[1] == 'scenes' else float(x))
        except Exception: out(arg=x, bad=traceback.format_exc()[-300:])
