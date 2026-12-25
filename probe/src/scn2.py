"""fresh scenes, half of them slots, holes and hidden ends; the frozen code beside the mended one, two ways to place cells"""
import scn, one, onem
from scn import *
from p4cells import Cells
NEW = 7740251
FO2 = dict(old=(one, dict(one.ALL)), mend=(onem, dict(onem.ALL)), xtie=(onem, dict(onem.ALL, tie=0)))
def ends(j, seed):
    """a wall whose ends are hidden in the room's wall by a little: both (sealed, a body beside moves) or one (the wall moves)"""
    r = np.random.default_rng([seed, 991, j]); q = (j//2) % 2; th = [0., np.pi/2][q]+(r.uniform(-.35, .35) if j % 4 > 1 else 0); u = np.array([np.cos(th), np.sin(th)]); v = np.array([-u[1], u[0]]); c = r.uniform(-.8, .8, 2); t = 10**r.uniform(-2, -.5); e = 10**r.uniform(-2.5, -.3, 2)
    d = [reach(c+w*v*t/2, z*u) for z in (-1, 1) for w in (-1, 1)]; g = 10**r.uniform(-2, -.3); lo = -max(d[:2])-e[0]; hi = max(d[2:])+e[1] if j % 2 == 0 else min(d[2:])-g; w = box(c+u*(lo+hi)/2, hi-lo, t, th); o = O+r.uniform(-.5, .5, 2)
    if j % 2: return 'end', [w], [Src(lev(.5), w)]+[Src(lev(g), p=c+u*(hi+g/2)+z*v*t/2) for z in (-1, 1)], np.array([[1.*(q == 1), 1.*(q == 0), 0]]).T, 9, o     # only the motion along the room's wall keeps the volume
    n = v*(1 if r.random() < .5 else -1); a = r.uniform(.25, .6); p = c+n*(a+t/2+r.uniform(.15, .8))+u*r.uniform(-.5, .5); D = Disc(p, a) if j % 4 else box(p, a*1.3, a*.9, r.uniform(0, 3))
    return 'closed', [w, D], [Src(lev(.5), w), Src(lev(min(a/1.6, .5)), D)], np.eye(6)[:, 3:], 9, o
LIST = [8*j+i for i in range(5) for j in range(6)]+[8*j+i for i in (5, 7) for j in range(10)]+[1000+j for j in range(10)]
def get(k, seed): return ends(k-1000, seed) if k >= 1000 else scene(k, seed)
def lat(b, s, nm, o, h, f, ng):
    m, cfg = FO2[nm.split('@')[0]]; m.REACH = .5; bs = [cont()]+b; w = None; src = [m.Src(q.s*f, q.b, q.p) for q in s]
    if '@' in nm: w = Cells(bs, h); src = [m.Src((B.a if isinstance(B, Disc) else B.t)/1.2, B) for B in b]
    kw = {} if w is None else dict(want=w); m.BETA = .4 if w is None else .7
    if w is not None:
        n = len(m.Tree(o, int(round(9/h)), h, w).L)
        if n > 9000: raise ValueError('cells %d' % n)
    S = m.Space(src, bs, cfg, o, int(round(9/h)), h=h, ng=ng, **kw).matrices(); return S.resist(), S
def score(k, seed, forms):
    t0 = time.time(); kind, b, s, M, ng, o = get(k, seed); sc = rebase(b, M); rec = dict(k=k, seed=seed, kind=kind, sizes=[(B.a,) if isinstance(B, Disc) else B.L.tolist()[:2] for B in b])
    (R0, _), (R, I) = refs(b); rec['ref'] = ferr(R0, R, M)[0]
    for nm, h, f in forms:
        key = nm+('' if h == 1 else '_fine')
        try:
            A, S = lat(b, s, nm, o, h, f, 9 if '@' in nm else ng); rec[key] = ferr(A, R, M); rec['v_'+key], U = verr(S, I, M, sc, o); rec['n_'+key] = len(S.tree.L); rec['young_'+key] = min(getattr(S, 'tl', {0: 1}).values(), default=1); Q = S.u@M; rec['net_'+key] = float((np.abs(S.volR@Q).max(0)/sc).max()); rec['joint_'+key] = len(getattr(S, 'joint', {})); rec['res_'+key] = S.res
            if kind in ('sealed', 'closed'): w = b[0]; far = ((I['X']-w.c)@w.N[0])*((b[1].c-w.c)@w.N[0]) < 0; rec['far_'+key] = float((np.abs(U[far]).max((0, 1))/sc).max())
        except Exception: rec['bad_'+key] = traceback.format_exc()[-300:]
        one.BETA = onem.BETA = .4
    rec['sec'] = time.time()-t0; out(**rec)
FORMS = [('old', 1., 1.), ('mend', 1., 1.), ('mend', .5, .5), ('mend@', 1., 1.), ('xtie', 1., 1.)]
if __name__ == '__main__':
    seed = NEW if sys.argv[1] == 'new' else SEED; L = LIST if seed == NEW else list(range(80)); L = [k for k in L if k > 1000 and k % 2] if sys.argv[1] == 'new' and len(sys.argv) > 4 and sys.argv[4] == 'ends' else L; a, n = int(sys.argv[2]), int(sys.argv[3])
    for k in L[a::n]:
        try: score(k, seed, FORMS if sys.argv[-1] == 'ends' else [FORMS[3]])
        except Exception: out(k=k, bad=traceback.format_exc()[-400:])
