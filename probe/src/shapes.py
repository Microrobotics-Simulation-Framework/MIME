"""boxes with the smooth size, and a cheap surface integral. python shapes.py box|cheap PART"""
import sys, json
from core import *
from statics import want2, NEST, worst, smooth
case = sys.argv[1]; part = int(sys.argv[2]); OUT = open(f'out_{case}_{part}.jsonl', 'w'); rng = np.random.default_rng(1100+part)
def put(**k): OUT.write(json.dumps({a: (np.asarray(b).tolist() if isinstance(b, (np.ndarray, np.generic)) else b) for a, b in k.items()})+'\n'); OUT.flush()
def near(b, X):
    """distance to a convex polygon and its slope (outside)"""
    d = np.full(len(X), np.inf); g = np.zeros((len(X), 2))
    for P, T, L in zip(b.V, b.T, b.L):
        u = np.clip((X-P)@T, 0, L); D = X-P-u[:, None]*T; r = np.hypot(*D.T); k = r < d; d[k] = r[k]; g[k] = D[k]/np.maximum(r[k], 1e-300)[:, None]
    return d, g
def smoothp(b, z, rho, beta):
    def S(X): d, g = near(b, X); q = z/rho+beta*d; v = 1+1/q; return 1/v, (beta/q**2/v**2)[:, None]*g
    return S
class Cheap(Disc):
    """the disc's surface integral from node values, away from walls"""
    def tree(s, T, walls, far=1.3):
        P = np.array(sorted(T.nid, key=T.nid.get), float)*T.h/2**T.K/2+T.o; ce = T.X+T.H[:, None]/2
        s.T = T; s.ex = np.min([np.abs(b.dist(ce)) for b in walls], 0) < far*T.H
        v = np.zeros(len(P)); u = np.unique(T.ln[~s.ex]); v[u] = Disc.phi(s, P[u])[0]
        us = set(u.tolist())
        for p, c in T.hang.items():
            if all(m in us for m, _ in c): v[p] = sum(v[m]*w for m, w in c)
        s.v = v; s.nev = len(u); return s
    def phi(s, X):
        T = s.T; a = T.find(X); e = s.ex[a]; P = np.zeros(len(X)); G = np.zeros((len(X), 2))
        if e.any(): P[e], G[e] = Disc.phi(s, X[e])
        i = ~e; H = T.H[a[i]]; t = (X[i]-T.X[a[i]])/H[:, None]; (fx, dx), (fy, dy) = q2(t[:, 0]), q2(t[:, 1]); c = s.v[T.ln[a[i]]].reshape(-1, 3, 3)
        P[i] = np.einsum('nji,ni,nj->n', c, fx, fy); G[i, 0] = np.einsum('nji,ni,nj->n', c, dx, fy)/H; G[i, 1] = np.einsum('nji,ni,nj->n', c, fx, dy)/H
        return P, G
if case == 'box':
    for asp in (2, 10, 50):
        for hl in (1., .1, .01):
            o = -4.5-rng.random(2)*.9; b = box(rng.uniform(-.2, .2, 2), 2*hl, 2*hl/asp, rng.uniform(.1, 1.4)); bs = [Disc((0, 0), 4, True), b]; M = [[], modes(b, 'xyr')]; rr = {}; t = 2*hl/asp; z = t if asp < 20 else hl/2.5
            for ns in 'gcmf':
                rho, beta = NEST[ns]; T = Tree(o, 10, 1., want2(bs, [None, z], rho, beta)); pts = points(T, bs, ng=5)
                R = {k: Sys(T, bs, M, 'S' if k[0] == 'H' else k, S=smoothp(b, t if k == 'Ht' else 2*hl, rho, beta) if k[0] == 'H' else None, pts=pts).resist()[0] for k in (('N', 'W') if ns == 'g' else ('W', 'N', 'Ht', 'Hl'))}
                if ns == 'g': F = R['N']; ref = 100*worst(R['W'], F)
                else: put(asp=asp, hl=hl, nest=ns, n=len(T.L), ref=ref, **{k: 100*worst(R[k], F) for k in R}, **{'t'+k: 100*(R[k][2, 2]/F[2, 2]-1) for k in R})
if case == 'cheap':
    for q in range(3):
        o = -4.5-rng.random(2)*.9
        for a in (1., .1, .01):
            for ns in 'cmf':
                rho, beta = NEST[ns]; bs = [Disc((0, 0), 4, True), Disc((.2, .1), a)]; T = Tree(o, 10, 1., want2(bs, [None, a], rho, beta)); M = [[], modes(bs[1], 'xyr')]; pts = points(T, bs)
                N0 = Sys(T, bs, M, 'N', pts=pts).resist()[0]
                for far in (1.3, 2., 3.):
                    c = [Cheap((0, 0), 4, True).tree(T, bs, far), Cheap((.2, .1), a).tree(T, bs, far)]; ex = c[0].ex
                    R = Sys(T, c, M, 'N', pts=pts).resist()[0]
                    put(a=a, nest=ns, far_at=far, diff=[100*(R[i, i]/N0[i, i]-1) for i in range(3)], worst=100*worst(R, N0), npt=len(pts[1]), far=int((~ex[pts[2]]).sum()), nodes=c[0].nev)
