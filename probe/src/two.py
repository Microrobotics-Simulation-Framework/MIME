"""python two.py OUT SEED NAMES(a/b/..) key=val,...  seat R7SIN's scenes and judge; form: own copy with the ladder law, no marks, no corner list, no functions of other bodies. key: k, r, f, inner, drop=2.3, ls=std|half|none (water's lengths), lad=0 (the old list, for control)"""
import sys, json, time, resource
import foot, lad, slot
from scenes7 import *
import scenes7
from judge import judge
from core import pct, mesh
from score import sc_
from scipy.spatial import cKDTree
import look
def scene(seed, name, f, o):
    kw = dict(marks=0, rf=5); sc, d, pry = get(seed, name, f, fine=0, **kw); W = [b.world() for b in sc.b]; hb = .5*f
    if not int(o.get('lad', 1)): sc, d, pry = get(seed, name, f, fine=int(o.get('fine', 4)), **kw); return sc, d, pry, None
    lad.SET.clear(); lad.SET.update(k=o.get('k', '.1'), r=o.get('r', '5'), inner=int(o.get('inner', 0)), prune=int(o.get('prune', 1)), gz=o.get('gz', '1'), drop=tuple(int(z) for z in o['drop'].split('.')) if 'drop' in o else ())
    F = lad.feats(W, sc.room, hb); R = []
    for b, z in zip(sc.b, F): p = np.array([q for q, _ in z]).reshape(-1, 2); X = b.mp.inv(p) if len(p) else (np.zeros((1, 0)),)*2; R.append([(x, y, l) for x, y, (_, l) in zip(X[0][0], X[1][0], z)])
    F0, known = foot.Foot, [(b.sh.poly, b.mp.fwd(b.sh.poly[:3]), z) for b, z in zip(sc.b, R)]; S0 = foot.FScene
    class G(F0):
        def __init__(s, sh, mp, *a, **q): z = [w for P, X, w in known if P.shape == sh.poly.shape and np.allclose(P, sh.poly) and np.allclose(X, mp.fwd(sh.poly[:3]))]; super().__init__(sh, mp, *a, lads=z[0] if z else [], **q)       # generators also make bodies on trial
    L = None if o.get('ls', 'std') == 'std' else () if o['ls'] == 'none' else 'half'
    class S(S0):
        def __init__(s, b, **q):
            q['pose'] = ()
            if L is not None: m = min([l for z in F for _, l in z]+[q.get('rho') and q['rho']**-.5 or 9.]); q['Ls'] = (1.,) if L == () else tuple(.5**j for j in range(1, 2+int(np.ceil(np.log2(.5/max(float(o.get('k', .1))*min(m, .5), 1e-3))))))
            super().__init__(b, **q)
    foot.Foot = G; keep = scenes7.FScene, fresh2.FScene, scenes7.F1.FScene; scenes7.FScene = fresh2.FScene = scenes7.F1.FScene = S
    try: sc, d, pry = get(seed, name, f, **kw)
    finally: foot.Foot = F0; scenes7.FScene, fresh2.FScene, scenes7.F1.FScene = keep
    return sc, d, pry, F
def points(sc, W, F, k, ng, f, gr=.2):
    a, lo, hi, fl, first, r = .45, .08, .35*min(1, 1.4*f), .004, .8, 2.5; s0 = look.fsize(W, sc.room, a, lo, hi, fl, look.cr_(W))
    if F is None: size = s0
    else:
        q = [z for G in F for z in G]; P = np.array([z[0] for z in q]); h = np.array([k*z[1] for z in q])
        def size(x):
            s = s0(x)
            for i in range(0, len(x), 4000): s[i:i+4000] = np.minimum(s[i:i+4000], (h+gr*np.hypot(x[i:i+4000, None, 0]-P[:, 0], x[i:i+4000, None, 1]-P[:, 1])).min(1))
            return s
    M = mesh(W, sc.room, size)
    if sc.rho: M = look.strips(M, W, look.cuts(lo, sc.rho**-.5, r, first))
    return mpts(M, ng)
def main(out, seed, names, o):
    for name in names:
        ref = None
        for f in [float(v) for v in o.get('f', '1').split('/')]:
            try:
                t = time.time(); sc, d, pry, F = scene(seed, name, f, o); W = [b.world() for b in sc.b]; L = ld(sc); nb = len(L)
                if pry: L = L+[(0, pry(sc.b[0]))]
                if ref is None: ref, co, nt = judge(W, [b.mu for b in sc.b], L, sc.room, sc.rho); own = sc_(co, ref, nb)
                tj = time.time()-t; t = time.time(); x, w, lab = points(sc, W, F, float(o.get('k', .1)), int(o.get('ng', 5)), f, float(o.get('gr', .15))); print('n', sc.N, 'pts', len(x), 'depth', [len(b.fine) for b in sc.b], [len(z) for z in F or []], flush=True)
                sc.assemble(x, w, lab, L); sc.solve(reg=1e-10); P10 = sc.P; sc.solve(reg=1e-12); r = dict(name=name, set=','.join(a+'='+v for a, v in o.items() if a != 'f'), cell=f, **d, **sc_(sc.P, ref, nb), lift10=round(float(100*abs(np.diag(P10)/np.diag(sc.P)-1).max()), 3), res=float('%.1g' % sc.res), own=own, n=sc.nlive, own_n=[int(b.nt+b.nq+b.nx) for b in sc.b], nf=sc.nf, pts=len(x), depth=[len(b.fine) for b in sc.b], short=min([l for z in F or [] for _, l in z], default=None), sec=[round(tj), round(time.time()-t)], gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1))
            except Exception as ex: import traceback; traceback.print_exc(); r = dict(name=name, cell=f, set=str(o), failed=repr(ex)[:200])
            print(json.dumps(r), flush=True); open(out, 'a').write(json.dumps(r)+'\n')
if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]), sys.argv[3].split('/'), dict(v.split('=') for v in sys.argv[4].split(',')) if len(sys.argv) > 4 else {})
