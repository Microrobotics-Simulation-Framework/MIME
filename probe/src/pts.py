"""Points that never follow the gap: Gauss points fixed in each body's rest grid (tensor; for ramp shapes triangles fitted once to the rest shape), handed over by a share of wider reach; the room's own points take the rest."""
import sys, json, time
from film import *
def jumpfree(sc, wo=1.6):
    """shares of the points: same rule p, reach wo"""
    s = Scene([_wide(b, wo) for b in sc.b], sc.room, sc.h, rule='p', wz=1.); return s
class _wide:
    def __init__(s, b, wo): s.b, s.wo, s.n = b, wo, 0; s.mp = b.mp; s.lo, s.hi = b.sh.box[0]-wo, b.sh.box[1]+wo
    def ingrid(s, X, Y): return (X > s.lo[0]) & (X < s.hi[0]) & (Y > s.lo[1]) & (Y < s.hi[1])
    def q(s, X, Y): return jq(s.b.sh.out(X, Y), s.wo)
_C = {}
def rest(b, ng, wo, tri):
    k = (id(b.sh), ng, wo, tri, len(b.br[0]))
    if k in _C: return _C[k]
    if b.fit:
        g = [gauss(np.r_[e[0]-(wo-b.w), e, e[-1]+(wo-b.w)], ng) for e in b.br]; X = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); w = np.outer(g[0][1], g[1][1]).ravel(); i = (abs(X) < b.sh.box[1]).all(1)
    else:
        L = b.sh.box[1]+wo; P = b.sh.poly[::4] if b.sh.R else b.sh.poly; M = mesh([P+L], tuple(2*L), lambda x: np.full(len(x), tri), hs=tri); X, w, i = mpts(M, ng); X = X-L; i = b.sh.out(X[:, 0], X[:, 1])[0] < 0
    _C[k] = X, w, i; return _C[k]
def gauss(e, n): x, w = np.polynomial.legendre.leggauss(n); d = np.diff(e)[:, None]; return (e[:-1, None]+d*(x+1)/2).ravel(), (d*w/2).ravel()
def fixedpts(sc, ng=6, wo=1.6, tri=.3):
    S = jumpfree(sc, wo); xs, ws, ls = [], [], []
    for i, b in enumerate(sc.b):
        X, w, ins = rest(b, ng, wo, tri); x = b.mp.fwd(X); k = (x > 1e-9).all(1) & (x < np.array(sc.room)-1e-9).all(1)
        for j, o in enumerate(sc.b):
            if j != i: R = o.mp.inv(x); k &= o.sh.out(R[0][0], R[1][0])[0] > 1e-12
        x, w, ins = x[k], w[k], ins[k]; om = np.where(ins, 1., S.shares(x)[0][i][0]); k = om > 0; xs.append(x[k]); ws.append((w*om)[k]); ls.append(np.where(ins, i+1, 0)[k])
    g = [gauss(np.unique(k), ng) for k in sc.kr]; x = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); w = np.outer(g[0][1], g[1][1]).ravel(); k = np.ones(len(x), bool)
    for b in sc.b: R = b.mp.inv(x); k &= b.sh.out(R[0][0], R[1][0])[0] > 0
    x, w = x[k], w[k]; om = 1-sum(c[0] for c in S.shares(x)[0]); k = om > 1e-15; return np.concatenate(xs+[x[k]]), np.concatenate(ws+[(w*om)[k]]), np.concatenate(ls+[np.zeros(k.sum(), int)])
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        kind, g, rule = t.split(':'); g = float(g); mu = 100. if kind == 'sheets' else 1e6; sc = scene(kind, g, mu, 1., rule); W = [b.world() for b in sc.b]; L = allloads(sc); cr = [b.world() for b in sc.b if not b.sh.curved]
        x, w, lab = mpts(mesh(W, sc.room, fsize(W, sc.room, .45, .08, .35, .008, cr)), 6); P0 = sc.assemble(x, w, lab, L).solve().P; n0 = len(x); r = dict(task=t, exact_pts=n0)
        for ng, tri in ((6, .3), (10, .3), (16, .3)):
            x, w, lab = fixedpts(sc, ng, tri=tri); sc.assemble(x, w, lab, L).solve(); e, a, z = pct(sc.P, P0); r['ng%d' % ng] = dict(pts=len(x), area=round(float(w.sum()/48-1)*100, 4), err=e.round(2).tolist(), mix=[round(float(a), 2), round(float(z), 2)])
        print(json.dumps(r), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
