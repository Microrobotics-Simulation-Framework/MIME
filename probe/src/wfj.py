"""Judge's own piecewise cubics on tetrahedra split in 12 (slope continuous), and flows u = curl A of three of them.
Written from the definition: inside point = centre of the inscribed ball; face point = where the line of two inside points meets the face."""
import numpy as np, itertools
import scipy.sparse as sp
AL = np.array([a for a in itertools.product(range(4), repeat=4) if sum(a) == 3]); FA = np.array([1, 1, 2, 6])
CO = 6/FA[AL].prod(1)
def bern(L):
    """20 cubic pieces at barycentric points L (...,4): value, d/dL (4), d2/dL2 (4,4)"""
    pw = np.stack([np.ones_like(L), L, L*L, L**3], -1)                       # (...,4,4)
    d1 = np.stack([0*L, np.ones_like(L), 2*L, 3*L*L], -1); d2 = np.stack([0*L, 0*L, 2*np.ones_like(L), 6*L], -1)
    f = [np.stack([q[..., i, :][..., AL[:, i]] for i in range(4)], -1) for q in (pw, d1, d2)]  # (...,20,4)
    v = f[0].prod(-1)*CO; g = np.zeros(v.shape + (4,)); h = np.zeros(v.shape + (4, 4))
    for i in range(4):
        r = [k for k in range(4) if k != i]; g[..., i] = f[1][..., i]*f[0][..., r].prod(-1)*CO
        for j in range(4):
            if j == i: h[..., i, i] = f[2][..., i]*f[0][..., r].prod(-1)*CO
            else: r2 = [k for k in range(4) if k not in (i, j)]; h[..., i, j] = f[1][..., i]*f[1][..., j]*f[0][..., r2].prod(-1)*CO
    return v, g, h
# local points: 0-3 corners, 4-7 face points (opposite corner i), 8 inside point
SUB = np.array([(8, 4 + i, a, b) for i in range(4) for a, b in itertools.combinations([k for k in range(4) if k != i], 2)])
KEY = {}; LOC = np.zeros((12, 20), int)
for e, s in enumerate(SUB):
    for k, a in enumerate(AL): LOC[e, k] = KEY.setdefault(tuple(sorted(sum([[s[i]]*a[i] for i in range(4)], []))), len(KEY))
NC = len(KEY); EDG = list(itertools.combinations(range(4), 2)); OPP = [[k for k in range(4) if k not in e] for e in EDG]
_f = {}
for e, s in enumerate(SUB):
    for i in range(4): _f.setdefault(tuple(sorted(np.delete(s, i))), []).append(e)
INN = [(k, v) for k, v in _f.items() if len(v) == 2]
Q6 = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)])
def local(R):
    """R (nt,9,3): points in the cell's own coordinates (corners 0, e1, e2, e3). Returns basis (nt,28,NC) for: value, slope at corners (16), slopes at edge middles towards the two other corners (12)"""
    nt = len(R); P = R[:, SUB]; T = np.concatenate([P, np.ones(P.shape[:-1] + (1,))], -1); Gi = np.linalg.inv(T)[:, :, :3, :]   # dL/dx: (nt,12,3,4)
    rows = []
    for tri, (e, f) in INN:
        r = np.zeros((nt, 18, NC))
        for sgn, s in ((1, e), (-1, f)):
            L = np.zeros((6, 4))
            for j, p in enumerate(tri): L[:, list(SUB[s]).index(p)] = Q6[:, j]
            g = np.einsum('qbl,tdl->tqdb', bern(L)[1], Gi[:, s]).reshape(nt, 18, 20); np.add.at(r, (slice(None), slice(None), LOC[s]), sgn*g)
        rows.append(r)
    C = np.concatenate(rows, 1); F = np.zeros((nt, 28, NC))
    for v in range(4):
        s = next(i for i in range(12) if v in SUB[i]); L = np.zeros(4); L[list(SUB[s]).index(v)] = 1; b = bern(L)
        F[:, 4*v][:, LOC[s]] = b[0]; F[:, 4*v + 1:4*v + 4][:, :, LOC[s]] = np.einsum('bl,tdl->tdb', b[1], Gi[:, s])
        for d in range(3): F[:, 4*v + 1 + d, LOC[s]] = np.einsum('bl,tl->tb', b[1], Gi[:, s, d])
        F[:, 4*v, LOC[s]] = b[0]
    ref = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
    for k, (a, b_) in enumerate(EDG):
        s = next(i for i in range(12) if a in SUB[i] and b_ in SUB[i]); L = np.zeros(4); L[[list(SUB[s]).index(a), list(SUB[s]).index(b_)]] = .5; b = bern(L)[1]
        for j, o in enumerate(OPP[k]):
            d = ref[o] - (ref[a] + ref[b_])/2; F[:, 16 + 2*k + j, LOC[s]] = np.einsum('bl,tdl,d->tb', b, Gi[:, s], d)
    M = np.concatenate([C, F], 1); rhs = np.zeros((M.shape[1], 28)); rhs[-28:] = np.eye(28)
    pin = np.linalg.pinv(M, rcond=1e-13); B = np.einsum('tcr,rk->tkc', pin, rhs)
    bad = np.abs(np.einsum('trc,tkc->tkr', M, B) - rhs.T).max()
    return B, bad, C
class Mesh:
    def __init__(s, V, T, off=0., rng=None, split='in'):
        s.V, s.T = V, T; nt = len(T); X = V[T]; s.det = np.linalg.det(X[:, 1:] - X[:, :1])
        ar = np.stack([np.linalg.norm(np.cross(X[:, b] - X[:, a], X[:, c] - X[:, a]), axis=1) for a, b, c in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))], 1)
        W = ar/ar.sum(1)[:, None] if split == 'in' else np.full((nt, 4), .25); cen = np.einsum('ti,tid->td', W, X); FP = np.zeros((nt, 4, 3)); s.fmap = {}
        for t in range(nt):
            for i in range(4): s.fmap.setdefault(tuple(sorted(np.delete(T[t], i))), []).append((t, i))
        s.share = 1.
        for f, l in s.fmap.items():
            Y = V[list(f)]
            if len(l) == 1: q = Y.mean(0)
            else:
                a, b = cen[l[0][0]], cen[l[1][0]]; n = np.cross(Y[1] - Y[0], Y[2] - Y[0]); q = a + (b - a)*((Y[0] - a)@n)/((b - a)@n)
                if off: q = q + off*(rng.dirichlet([1, 1, 1])@Y - Y.mean(0))
                lam = np.linalg.lstsq(np.vstack([Y.T, np.ones(3)]), np.append(q, 1), rcond=None)[0]; s.share = min(s.share, lam.min())
            for t, i in l: FP[t, i] = q
        s.P = np.concatenate([X, FP, cen[:, None]], 1); s.J = (X[:, 1:] - X[:, :1]).transpose(0, 2, 1); Ji = np.linalg.inv(s.J)
        B, s.bad, s.C = local(np.einsum('tde,tpe->tpd', Ji, s.P - X[:, :1])); s.B = B
        E = {}; s.ed = np.array([[E.setdefault(tuple(sorted((t[a], t[b]))), len(E)) for a, b in EDG] for t in T]); s.E = np.array(list(E)); nv, ne = len(V), len(E); s.nd = 4*nv + 2*ne
        tan = V[s.E[:, 1]] - V[s.E[:, 0]]; ln = np.linalg.norm(tan, axis=1); tan = tan/ln[:, None]; a = np.eye(3)[np.abs(tan).argmin(1)]; n1 = np.cross(tan, a); n1 /= np.linalg.norm(n1, axis=1)[:, None]; n2 = np.cross(tan, n1); s.n1, s.n2 = n1, n2
        # map: true numbers -> the cell's own numbers
        Z = np.zeros((nt, 28, 28)); I = np.zeros((nt, 28), int); JT = s.J.transpose(0, 2, 1)
        for v in range(4):
            I[:, 4*v:4*v + 4] = 4*T[:, v][:, None] + np.arange(4); Z[:, 4*v, 4*v] = 1; Z[:, 4*v + 1:4*v + 4, 4*v + 1:4*v + 4] = JT
        for k, (a, b) in enumerate(EDG):
            e = s.ed[:, k]; I[:, 16 + 2*k] = 4*nv + 2*e; I[:, 17 + 2*k] = 4*nv + 2*e + 1; flip = s.E[e, 0] != T[:, a]; tt = tan[e]*np.where(flip, -1, 1)[:, None]
            for j, o in enumerate(OPP[k]):
                d = X[:, o] - (X[:, a] + X[:, b])/2; r = 16 + 2*k + j; dt = (d*tt).sum(1)
                Z[:, r, 16 + 2*k] = (d*n1[e]).sum(1); Z[:, r, 17 + 2*k] = (d*n2[e]).sum(1)
                Z[:, r, 4*a] = -1.5*dt/ln[e]; Z[:, r, 4*b] = 1.5*dt/ln[e]; Z[:, r, 4*a + 1:4*a + 4] = -.25*dt[:, None]*tt; Z[:, r, 4*b + 1:4*b + 4] = -.25*dt[:, None]*tt
        s.K = np.einsum('trk,trc->tkc', Z, B); s.I = I            # (nt, 28, NC)
        PT = np.concatenate([s.P[:, SUB], np.ones((nt, 12, 4, 1))], -1); s.Gi = np.linalg.inv(PT)[:, :, :3, :]; s.vol = np.abs(np.linalg.det(PT))/6
    def tab(s, L, cells=slice(None)):
        """at barycentric points L (nq,4) of every piece: x (nt,12,nq,3), value, slope, second slopes of the 28 functions"""
        v, g, h = bern(L); K = s.K[cells][:, :, LOC]; G = s.Gi[cells]               # K (nt,28,12,20)
        x = np.einsum('ql,teld->teqd', L, s.P[cells][:, SUB])
        va = np.einsum('qb,tkeb->teqk', v, K); gr = np.einsum('qbl,tedl,tkeb->teqkd', g, G, K, optimize=True)
        he = np.einsum('qblm,tedl,tecm,tkeb->teqkdc', h, G, G, K, optimize=True); return x, va, gr, he
    def told(s, A, dA):
        """numbers of the interpolant: A(x)->(n,3), dA(x)->(n,3,3) [i,j]=d_j A_i. returns (nd,3)"""
        o = np.zeros((s.nd, 3)); nv = len(s.V); o[:4*nv:4] = A(s.V); g = dA(s.V)
        for j in range(3): o[1 + j:4*nv:4] = g[:, :, j]
        g = dA(s.V[s.E].mean(1)); o[4*nv::2] = np.einsum('nij,nj->ni', g, s.n1); o[4*nv + 1::2] = np.einsum('nij,nj->ni', g, s.n2); return o
    def onplane(s, isb):
        """numbers that live on a told skin: isb(x)->bool on corners, edge middles with both ends told"""
        a = isb(s.V); m = isb(s.V[s.E].mean(1)) & a[s.E].all(1); return np.concatenate([np.repeat(a, 4), np.repeat(m, 2)])
EPS = np.zeros((3, 3, 3)); 
for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): EPS[i, j, k] = 1; EPS[i, k, j] = -1
def rule(deg):
    """points (barycentric) and weights (sum 1) on a tetrahedron, exact to deg: product rule"""
    n = deg//2 + 2; from numpy.polynomial.legendre import leggauss; t, w = leggauss(n); t = (t + 1)/2; w = w/2
    a, b, c = np.meshgrid(t, t, t, indexing='ij'); W = np.einsum('i,j,k->ijk', w, w, w)*(1 - a)**2*(1 - b)*6
    x, y, z = a, (1 - a)*b, (1 - a)*(1 - b)*c; return np.stack([1 - x - y - z, x, y, z], -1).reshape(-1, 4), W.ravel()
def kuhn(n, lo=0., hi=1., keep=None, jit=0., rng=None, scale=None):
    """n cubes a side, 6 tetrahedra a cube; keep(centre)->bool; jit moves the free corners by jit cells"""
    g = np.linspace(lo, hi, n + 1); V = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); id_ = lambda i, j, k: (i*(n + 1) + j)*(n + 1) + k; T = []
    for c in itertools.product(range(n), repeat=3):
        if keep is not None and not keep(lo + (np.array(c) + .5)*(hi - lo)/n): continue
        for p in itertools.permutations(range(3)):
            q = list(c); t = [id_(*q)]
            for d in p: q[d] += 1; t.append(id_(*q))
            T.append(t)
    T = np.array(T); u, T = np.unique(T, return_inverse=True); T = T.reshape(-1, 4); V = V[u]
    if jit:
        cnt = {}
        for t in T:
            for f in itertools.combinations(sorted(t), 3): cnt[f] = cnt.get(f, 0) + 1
        b = np.zeros(len(V), bool); b[[i for f, c in cnt.items() if c == 1 for i in f]] = True
        V = V + np.where(b[:, None], 0, jit*(hi - lo)/n*(2*rng.random(V.shape) - 1))
    if scale is not None: V = V*scale
    return V, T
