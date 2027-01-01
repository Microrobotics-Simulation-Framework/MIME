"""The form in 3-D for bodies with flat faces: flow = curl[ sum_b w_b (S_b + grad phi_b + T_b) + w_0 T_0 ].
Coat of a body: split tetrahedra, T nought twice on the skin, phi free in the whole coat; room: cubic splines, nought twice on the walls.
w_b = (1-h(D/c)) (1-h(D/(D+other))), w_0 = 1 - sum w_b, D = plain distance. Energy by pieces cut at every kink."""
import numpy as np, sys, json, time, itertools, resource, scipy.sparse as sp
import numba as nb
from numpy.polynomial.legendre import leggauss
from wf import WF, SUB
def graded(a, b, n, q):
    t = np.linspace(0, 1, n + 1); return a + (b - a)*np.where(t < .5, .5*(2*t)**q, 1 - .5*(2*(1 - t))**q)
def coatmesh(b, n, nd, c, q=1., qd=1., quarter=False, jit=0., rng=None, lat=None, dep=None):
    """box of half widths b, n cells an axis (3 numbers), nd layers to depth c; nodes drawn outwards. Returns points, cells, layer of each point"""
    G = [graded(-b[d], b[d], n[d], q) for d in range(3)]; idx = {}; P = []; lay = []; out = (np.array(b) + c)/np.array(b); s = np.linspace(0, 1, nd + 1)**qd
    if lat: G = [np.array([-b[d]] + [-b[d] + t for t in lat if t < b[d] - 1e-9] + [0.] + [b[d] - t for t in lat[::-1] if t < b[d] - 1e-9] + [b[d]]) for d in range(3)]; n = [len(a) - 1 for a in G]     # nodes by distance from the edge
    if dep: s = np.array([0.] + list(dep))/dep[-1]; nd = len(dep)
    def node(i, k):
        if (i, k) not in idx: x = np.array([G[d][i[d]] for d in range(3)]); idx[i, k] = len(P); P.append(x*(1 + (out - 1)*s[k])); lay.append(k)
        return idx[i, k]
    H = []
    for d in range(3):
        o = [e for e in range(3) if e != d]
        for side in (0, n[d]):
            for a in range(n[o[0]]):
                for e in range(n[o[1]]):
                    def at(x, y, k): i = [0, 0, 0]; i[d] = side; i[o[0]] = a + x; i[o[1]] = e + y; return node(tuple(i), k)
                    cen = [0, 0]; 
                    if quarter:
                        ok = True
                        for ax, j in ((o[0], a), (o[1], e)):
                            if ax < 2 and j < n[ax]//2: ok = False
                        if d < 2 and side == 0: ok = False
                        if not ok: continue
                    for k in range(nd): H.append([[[at(x, y, k + z) for z in (0, 1)] for y in (0, 1)] for x in (0, 1)])
    T = []
    for h in H:
        v = {(x, y, z): h[x][y][z] for x in (0, 1) for y in (0, 1) for z in (0, 1)}; m = min(v, key=v.get)
        for ax in range(3):                       # faces without the lowest corner, each cut through its own lowest corner
            f = [p for p in v if p[ax] != m[ax]]; w = min(f, key=lambda p: v[p]); oa = [e for e in range(3) if e != ax]; opp = tuple(1 - w[e] if e != ax else w[e] for e in range(3))
            for z in f:
                if z != w and z != opp: T.append([v[m], v[w], v[opp], v[z]])
    P = np.array(P); lay = np.array(lay); T = np.array(T)
    if jit: mv = (lay > 0) & (lay < nd) ; P = P + mv[:, None]*jit*c/nd*(2*rng.random(P.shape) - 1)*(1 if not quarter else (np.abs(P) > 1e-9))
    X = P[T]; vol = np.linalg.det(X[:, 1:] - X[:, :1]); assert abs(vol).min() > 1e-12; return P, T, lay
# ---- cutting
def cut(X, K, nrm, off):
    """tetrahedra X (n,4,3), keys K (n,m); plane nrm.x = off. Returns (X+,K+), (X-,K-)"""
    d = X @ nrm - off if nrm is not None else X[:, :, 3]; d = np.where(abs(d) < 1e-11, 0., d); hi, lo = d.max(1), d.min(1); P, N = [X[lo >= 0]], [X[(hi <= 0) & (lo < 0)]]; KP, KN = [K[lo >= 0]], [K[(hi <= 0) & (lo < 0)]]
    m = (hi > 0) & (lo < 0)
    if m.any():
        X, K, d = X[m], K[m], d[m]; o = np.argsort(-d, 1); X = np.take_along_axis(X, o[:, :, None], 1); d = np.take_along_axis(d, o, 1); npos = (d > 0).sum(1)
        pt = lambda i, j, s: X[s, i] + (d[s, i]/(d[s, i] - d[s, j]))[:, None]*(X[s, j] - X[s, i])
        pr = lambda a, b: [np.stack([a[0], a[1], a[2], b[0]], 1), np.stack([a[1], a[2], b[0], b[1]], 1), np.stack([a[2], b[0], b[1], b[2]], 1)]
        s = npos == 1
        if s.any(): a = [pt(0, j, s) for j in (1, 2, 3)]; P.append(np.stack([X[s, 0]] + a, 1)); KP.append(K[s]); N += pr(a, [X[s, 1], X[s, 2], X[s, 3]]); KN += [K[s]]*3
        s = npos == 3
        if s.any(): a = [pt(i, 3, s) for i in (0, 1, 2)]; N.append(np.stack([X[s, 3]] + a, 1)); KN.append(K[s]); P += pr(a, [X[s, 0], X[s, 1], X[s, 2]]); KP += [K[s]]*3
        s = npos == 2
        if s.any():
            a, b, c, e = pt(0, 2, s), pt(0, 3, s), pt(1, 2, s), pt(1, 3, s); P += pr([X[s, 0], a, b], [X[s, 1], c, e]); KP += [K[s]]*3; N += pr([X[s, 2], a, c], [X[s, 3], b, e]); KN += [K[s]]*3
    r = []
    for A, B in ((P, KP), (N, KN)):
        A, B = np.concatenate(A), np.concatenate(B); v = abs(np.linalg.det((A[:, 1:] - A[:, :1])[:, :, :3])); g = v > 1e-15; r.append((A[g], B[g]))
    return r
def cut4(X, K): return cut(X, K, None, 0.)
def both(r): return np.concatenate([r[0][0], r[1][0]]), np.concatenate([r[0][1], r[1][1]])
class Body:
    def __init__(s, b, cen, R, n, nd, c, q=1., qd=1., quarter=False, jit=0., bad=0., lat=None, dep=None):
        s.b, s.cen, s.R, s.c = np.array(b, float), np.array(cen, float), np.array(R, float), c; s.rad = np.linalg.norm(s.b + c); s.vol = 8*s.b.prod()
        P, T, s.lay = coatmesh(s.b, n, nd, c, q, qd, quarter, jit, np.random.default_rng(3), lat, dep); s.P0 = P; s.w = WF(P @ s.R.T + s.cen, T, bad); s.nd = nd; s.k = s.w.ndof
        E = np.sort(np.array([[t[i], t[j]] for t in s.w.T for i, j in itertools.combinations(range(4), 2)]), 1); s.E = np.unique(E, axis=0); nv = len(P)
        assert 4*nv + 2*len(s.E) == s.k
        sk = s.lay == 0; se = sk[s.E].all(1)          # an edge between skin nodes lies on the skin only if both are on one face
        on = np.stack([abs(abs(P[:, d]) - s.b[d]) < 1e-9 for d in range(3)], 1) & sk[:, None]; sg = np.sign(P); same = (on[s.E[:, 0]] & on[s.E[:, 1]] & (sg[s.E[:, 0]] == sg[s.E[:, 1]])).any(1); assert (se == (se & same)).all()
        s.skin = np.concatenate([np.repeat(sk, 4), np.repeat(se, 2)])
        s.tet = s.w.X[:, np.array(SUB)].reshape(-1, 4, 3); nt = len(T); s.key = np.stack([np.repeat(np.arange(nt), 12), np.tile(np.arange(12), nt)], 1)
    def outer(s): return s.planes(s.b + s.c)
    def kinks(s): return s.planes(s.b)
    def planes(s, half):  # outward planes of the box of half widths half
        return [(sg*s.R[:, d], half[d] + sg*(s.R[:, d] @ s.cen)) for d in range(3) for sg in (1., -1.)]
    def dist(s, x):
        q = (x - s.cen) @ s.R; m = np.abs(q) > s.b; e = q - np.clip(q, -s.b, s.b); D = np.sqrt((e**2).sum(1)); D = np.maximum(D, 1e-300); n = e/D[:, None]
        H = (np.einsum('ni,ij->nij', m*1., np.eye(3)) - n[:, :, None]*n[:, None, :])/D[:, None, None]; return D, n @ s.R.T, s.R @ H @ s.R.T
def icos(k):
    """points and facets of a ball cut in 20*4^k facets, a corner at the top"""
    z = 1/np.sqrt(5.); r = 2*z; P = [[0, 0, 1.]] + [[r*np.cos(a), r*np.sin(a), z] for a in 2*np.pi*np.arange(5)/5] + [[r*np.cos(a), r*np.sin(a), -z] for a in 2*np.pi*(np.arange(5) + .5)/5] + [[0, 0, -1.]]
    F = [(0, 1 + i, 1 + (i + 1) % 5) for i in range(5)] + [(1 + i, 6 + i, 1 + (i + 1) % 5) for i in range(5)] + [(1 + (i + 1) % 5, 6 + i, 6 + (i + 1) % 5) for i in range(5)] + [(11, 6 + (i + 1) % 5, 6 + i) for i in range(5)]; P = [np.array(p) for p in P]
    for _ in range(k):
        M = {}; G = []
        def mid(i, j):
            e = (min(i, j), max(i, j))
            if e not in M: q = P[i] + P[j]; M[e] = len(P); P.append(q/np.linalg.norm(q))
            return M[e]
        for a, b, c in F: x, y, z_ = mid(a, b), mid(b, c), mid(a, c); G += [(a, x, z_), (x, b, y), (z_, y, c), (x, y, z_)]
        F = G
    return np.array(P), np.array(F)
class Ball(Body):
    """ball of radius 1: straight cells with corners on the true skin, weights by the true distance, T free but weighted by D^2"""
    def __init__(s, cen, k, nd, c):
        s.b, s.cen, s.R, s.c = np.ones(3), np.array(cen, float), np.eye(3), c; P, F = icos(k); m = len(P); nn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); nn /= np.linalg.norm(nn, axis=1)[:, None]; dep = 1.001*(1 + c)/abs((nn*P[F[:, 0]]).sum(1)).min() - 1; L = np.linspace(0, 1, nd + 1)*dep; T = []; s.nrm = []
        for f in F:
            a, b, d = P[f]; n = np.cross(b - a, d - a); n /= np.linalg.norm(n); n = n*np.sign(n @ a); s.nrm.append((n, (1 + dep)*(n @ a) + n @ s.cen)); i, j, l = sorted(f)
            for q in range(nd): o = q*m; u = (q + 1)*m; T += [(i + o, j + o, l + o, l + u), (i + o, j + o, j + u, l + u), (i + o, i + u, j + u, l + u)]
        assert (1 + dep)*min(n @ P[f[0]] for (n, _), f in zip(s.nrm, F)) > 1 + c; Q = np.concatenate([P*(1 + t) for t in L]); s.w = WF(Q + s.cen, np.array(T)); s.P0 = Q; s.nd = nd; s.k = s.w.ndof; s.skin = np.zeros(s.k, bool)
        s.tet = s.w.X[:, np.array(SUB)].reshape(-1, 4, 3); nt = len(T); s.key = np.stack([np.repeat(np.arange(nt), 12), np.tile(np.arange(12), nt)], 1); s.rad = 1 + dep; s.vol = 4*np.pi/3
    def outer(s): return s.nrm
    def kinks(s): return []
    def dist(s, x): y = x - s.cen; r = np.linalg.norm(y, axis=1); n = y/r[:, None]; return np.maximum(r - 1, 1e-300), n, (np.eye(3) - n[:, :, None]*n[:, None])/r[:, None, None]
    def clear(s, X, K, size=.1):
        """takes the ball's inside away: pieces near the skin are halved to the size, then cut by the plane that touches the ball there"""
        A, B = [], []; PR = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
        while len(X):
            r = np.linalg.norm(X - s.cen, axis=2); l = np.linalg.norm(X[:, PR[:, 0]] - X[:, PR[:, 1]], axis=2); e = l.max(1); free = r.min(1)**2 - e**2/3 > 1; A.append(X[free]); B.append(K[free]); m = ~free & (r.max(1) > 1 + 1e-12); X, K, e, l = X[m], K[m], e[m], l[m]; fine = e < size
            if fine.any():
                Y, Z = X[fine], K[fine]; n = Y.mean(1) - s.cen; n /= np.linalg.norm(n, axis=1)[:, None]; g = np.round(n, 12); d = np.einsum('nad,nd->na', Y - s.cen, n) - 1
                W = np.concatenate([Y, d[:, :, None]], 2); (W, Z), _ = cut4(W, Z); A.append(W[:, :, :3]); B.append(Z)
            X, K, l = X[~fine], K[~fine], l[~fine]
            if len(X): j = l.argmax(1); a, b = PR[j].T; i = np.arange(len(X)); M = (X[i, a] + X[i, b])/2; Y = X.copy(); Y[i, a] = M; X[i, b] = M; X = np.concatenate([X, Y]); K = np.concatenate([K, K])
        return np.concatenate(A), np.concatenate(B)
def h_(t): t = np.clip(t, 0, 1); return t*t*(3 - 2*t), 6*t*(1 - t), np.where((t > 0) & (t < 1), 6 - 12*t, 0.)
def comp(f, t): v, g, H = t; a, b, c = f; return a, b[:, None]*g, b[:, None, None]*H + c[:, None, None]*g[:, :, None]*g[:, None, :]
def mul(p, q): (a, b, c), (d, e, f) = p, q; o = b[:, :, None]*e[:, None, :]; return a*d, a[:, None]*e + d[:, None]*b, a[:, None, None]*f + d[:, None, None]*c + o + o.transpose(0, 2, 1)
def one_minus(p): return 1 - p[0], -p[1], -p[2]
def share(p, q):
    """p/(p+q)"""
    s, g, H = p[0] + q[0], p[1] + q[1], p[2] + q[2]; t = p[0]/s; gt = (p[1] - t[:, None]*g)/s[:, None]; o = gt[:, :, None]*g[:, None, :]
    return t, gt, (p[2] - o - o.transpose(0, 2, 1) - t[:, None, None]*H)/s[:, None, None]
class Spl:
    def __init__(s, kn): 
        s.kn = np.asarray(kn, float); n = len(kn) - 1; from scipy.interpolate import BSpline
        T = np.concatenate([[kn[0]]*3, kn, [kn[-1]]*3]); s.n = n + 3; s.C = np.zeros((n, 4, 4)); u = np.array([.05, .35, .65, .95]); Vd = np.linalg.inv(np.vander(u, 4, increasing=True))
        B = BSpline(T, np.eye(s.n), 3)
        for k in range(n): h = kn[k + 1] - kn[k]; s.C[k] = Vd @ B(kn[k] + h*u)[:, k:k + 4]
    def ev(s, k, x):
        h = s.kn[k + 1] - s.kn[k]; u = (x - s.kn[k])/h; C = s.C[k]; o = 1 + 0*u
        return np.stack([o, u, u*u, u**3], 1) @ C, np.stack([0*u, o, 2*u, 3*u*u], 1) @ C/h, np.stack([0*u, 0*u, 2*o, 6*u], 1) @ C/h**2
EP = np.zeros((3, 3, 3))
for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): EP[i, j, k] = 1; EP[i, k, j] = -1
def rows(u, du, a):
    """u (n,3,m), du[n,i,j,m] = d_j u_i"""
    r = np.sqrt(2.); L = [r*du[:, 0, 0], r*du[:, 1, 1], r*du[:, 2, 2], du[:, 0, 1] + du[:, 1, 0], du[:, 0, 2] + du[:, 2, 0], du[:, 1, 2] + du[:, 2, 1]]
    if a: L += [np.sqrt(a)*u[:, i] for i in range(3)]
    return np.stack(L, 1)
def five(B):
    """rows 11,22,33 of a strain without trace -> two rows with the same square sum"""
    a, b, c = B[:, 0].copy(), B[:, 1].copy(), B[:, 2].copy(); B = B[:, 1:]; B[:, 0] = (a - b)/np.sqrt(2.); B[:, 1] = (a + b - 2*c)/np.sqrt(6.); return B
def told(w, x, cen, V, W, a):
    """curl[w (V x r/2 - r^2 W/2)], columns = loads"""
    r = x - cen; n = len(x); m = len(V); A = .5*np.stack([np.cross(v, r) for v in V], 2) - .5*(r**2).sum(1)[:, None, None]*W.T; cu = np.stack([v + np.cross(o, r) for v, o in zip(V, W)], 2)
    dA = np.zeros((n, 3, 3, m)); dc = np.zeros((n, 3, 3, m))
    for l in range(m):
        for j in range(3): e = np.eye(3)[j]; dA[:, :, j, l] = .5*np.cross(V[l], e) - r[:, j:j + 1]*W[l]; dc[:, :, j, l] = np.cross(W[l], e)
    u = np.einsum('iac,na,ncl->nil', EP, w[1], A) + w[0][:, None, None]*cu
    du = np.einsum('iac,naj,ncl->nijl', EP, w[2], A, optimize=True) + np.einsum('iac,na,ncjl->nijl', EP, w[1], dA, optimize=True) + np.einsum('nj,nil->nijl', w[1], cu) + w[0][:, None, None, None]*dc
    return rows(u, du, a)
@nb.njit(cache=True)
def scat(ip, ix, dat, ld, K):
    m = len(ld)
    for i in range(m):
        I = ld[i]
        if I < 0: continue
        s0, s1 = ip[I], ip[I + 1]
        for j in range(m):
            J = ld[j]
            if J < I: continue
            lo, hi = s0, s1 - 1
            while lo < hi:
                mid = (lo + hi)//2
                if ix[mid] < J: lo = mid + 1
                else: hi = mid
            dat[lo] += K[i, j]
@nb.njit(cache=True, fastmath=True)
def kern(B, o, w, gw, Hw, N, g, H, wt, a, phi):
    """fills B[n,r,:] from column o on: rows of three parts f e_c, f = w N, then (phi) those of grad w x grad N. Rows: (11-22)/r2, (11+22-2.33)/r6, 12, 13, 23, then sqrt(a) u"""
    n, m = N.shape; r2 = np.sqrt(2.); r6 = np.sqrt(6.); q = np.sqrt(a); sa = a > 0; T = np.zeros((3, 3))
    for i in range(n):
        W = w[i]; X, Y, Z = gw[i]; s = wt[i]; WH = Hw[i]
        for j in range(m):
            f = N[i, j]; x = g[i, j, 0]; y = g[i, j, 1]; z = g[i, j, 2]; h = H[i, j]
            xx = W*h[0, 0] + 2*X*x + f*WH[0, 0]; yy = W*h[1, 1] + 2*Y*y + f*WH[1, 1]; zz = W*h[2, 2] + 2*Z*z + f*WH[2, 2]
            xy = W*h[0, 1] + X*y + Y*x + f*WH[0, 1]; xz = W*h[0, 2] + X*z + Z*x + f*WH[0, 2]; yz = W*h[1, 2] + Y*z + Z*y + f*WH[1, 2]
            c = o + j                         # e_x: d22 = yz, d33 = -yz (times r2)
            B[i, 0, c] = -s*yz; B[i, 1, c] = s*r2*3*yz/r6; B[i, 2, c] = s*xz; B[i, 3, c] = -s*xy; B[i, 4, c] = s*(zz - yy)
            c += m                            # e_y: d11 = -xz, d33 = xz
            B[i, 0, c] = -s*xz; B[i, 1, c] = -s*r2*3*xz/r6; B[i, 2, c] = -s*yz; B[i, 3, c] = s*(xx - zz); B[i, 4, c] = s*xy
            c += m                            # e_z: d11 = xy, d22 = -xy
            B[i, 0, c] = s*2*xy; B[i, 1, c] = 0.; B[i, 2, c] = s*(yy - xx); B[i, 3, c] = s*yz; B[i, 4, c] = -s*xz
            if sa:
                u = s*q*(W*x + f*X); v = s*q*(W*y + f*Y); t = s*q*(W*z + f*Z); c = o + j
                B[i, 5, c] = 0; B[i, 6, c] = t; B[i, 7, c] = -v; B[i, 5, c + m] = -t; B[i, 6, c + m] = 0; B[i, 7, c + m] = u; B[i, 5, c + 2*m] = v; B[i, 6, c + 2*m] = -u; B[i, 7, c + 2*m] = 0
            if phi:
                c = o + 3*m + j
                for d in range(3):            # d_d (gw x g) = Hw[d] x g + gw x H[d]
                    p0, p1, p2 = WH[d, 0], WH[d, 1], WH[d, 2]; e0, e1, e2 = h[d, 0], h[d, 1], h[d, 2]
                    T[0, d] = p1*z - p2*y + Y*e2 - Z*e1; T[1, d] = p2*x - p0*z + Z*e0 - X*e2; T[2, d] = p0*y - p1*x + X*e1 - Y*e0
                B[i, 0, c] = s*(T[0, 0] - T[1, 1]); B[i, 1, c] = s*r2*(T[0, 0] + T[1, 1] - 2*T[2, 2])/r6; B[i, 2, c] = s*(T[0, 1] + T[1, 0]); B[i, 3, c] = s*(T[0, 2] + T[2, 0]); B[i, 4, c] = s*(T[1, 2] + T[2, 1])
                if sa: B[i, 5, c] = s*q*(Y*z - Z*y); B[i, 6, c] = s*q*(Z*x - X*z); B[i, 7, c] = s*q*(X*y - Y*x)
def rule(n):
    t, w = leggauss(n); t = (t + 1)/2; w = w/2; a, b, c = np.meshgrid(t, t, t, indexing='ij'); W = (np.einsum('i,j,k->ijk', w, w, w)*(1 - a)**2*(1 - b)*6).ravel()
    l = np.stack([a, (1 - a)*b, (1 - a)*(1 - b)*c], -1).reshape(-1, 3); return np.concatenate([1 - l.sum(1, keepdims=True), l], 1), W
def zcoord(x): n = len(x); g = np.zeros((n, 3)); g[:, 2] = 1; return x[:, 2], g, np.zeros((n, 3, 3))
def run(o):
    """o: g gap, bodies list, h room cell, loads; see bottom"""
    t0 = time.time(); W, H = o.get('W', 3.), o.get('H', 5.); mir = o.get('mir'); a = o.get('a', 0.); nb_ = len(o['bodies']); bod = []; scal = o.get('phi', True); plant = o.get('plant', '')
    for B in o['bodies']:
        if 'ball' in B: bod.append(Ball(B['cen'], B['ball'], B['nd'], B.get('c', .5))); continue
        R = np.array(B.get('R', np.eye(3).tolist())); n = B['n']; n = [n]*3 if np.isscalar(n) else n
        bod.append(Body(B.get('b', [1, 1, 1]), B['cen'], R, n, B['nd'], B.get('c', .5), B.get('q', 1.), B.get('qd', 1.), bool(mir), B.get('jit', 0.), .05 if plant == 'split' else 0., B.get('lat'), B.get('dep')))
    hr = o['hr']; kx = np.linspace(0 if mir else -W, W, int(round((1 if mir else 2)*W/hr)) + 1); zlo = o.get('zlo', 0.); kz = np.linspace(zlo, H, int(round((H - zlo)/hr)) + 1)
    if o.get('thin'): kz = np.unique(np.concatenate([np.array(o['thin'])[np.array(o['thin']) < kz[1] - 1e-9], kz]))
    if o.get('kx'): kx = np.array(o['kx'], float)
    if o.get('kz'): kz = np.array(o['kz'], float)
    S = [Spl(kx), Spl(kx), Spl(kz)]; kn = [kx, kx, kz]; M = [s.n for s in S]
    # numbers: bodies' T (3 parts), phi; room
    def numbers(mir):
        num = []; cnt = 0; par = lambda ax, c: (mir[ax] if c == ax else -mir[ax])                 # +1 even; potentials: part along the mirror's normal even when the flow is symmetric
        for b in bod:
            f = np.zeros((4, b.k), bool); f[:3] |= b.skin
            if not scal: f[3] = True
            elif not mir or (mir[0] <= 0 and mir[1] <= 0): f[3, 0] = True                                                                     # phi's own constant
            if plant == 'skinphi': ok = ~b.skin; f[3] |= ok
            if mir:
                nv = len(b.P0)
                for ax in (0, 1):
                    if mir[ax] == 0: continue
                    on = abs(b.P0[:, ax]) < 1e-9; eo = on[b.E].all(1)
                    for c in range(4):
                        ev = par(ax, c) == 1 if c < 3 else -mir[ax] == 1          # phi odd when A_ax even
                        for s in range(4):
                            nrm_ = s == ax + 1
                            if (ev and nrm_) or (not ev and not nrm_): f[c, 4*np.flatnonzero(on) + s] = True
                        th = b.w.P[b.E[:, 1]] - b.w.P[b.E[:, 0]]; th /= np.linalg.norm(th, axis=1)[:, None]; rf = np.eye(3)[np.argmin(np.abs(th), 1)]; n1 = np.cross(th, rf); n1 /= np.linalg.norm(n1, axis=1)[:, None]; n2 = np.cross(th, n1)
                        for s, nn in ((0, n1), (1, n2)):
                            al = abs(nn[:, ax]); assert ((al[eo] < 1e-9) | (al[eo] > 1 - 1e-9)).all(); i = np.flatnonzero(eo & ((al > .5) if ev else (al < .5))); f[c, 4*nv + 2*i + s] = True
            g = np.full(4*b.k, -1); fr = np.flatnonzero(~f.ravel()); g[fr] = cnt + np.arange(len(fr)); cnt += len(fr); num.append(g)
        nbod = cnt; I3 = np.arange(M[0]*M[1]*M[2]).reshape(M); rn = np.full((3,) + tuple(M), -1)
        for c in range(3):
            keep = np.ones(M, bool); tie = [False, False]; keep[-2:] = False; keep[:, -2:] = False; keep[:, :, -2:] = False; keep[:, :, :2] = False
            for ax in (0, 1):
                sl = [slice(None)]*3
                if not mir: sl[ax] = slice(0, 2); keep[tuple(sl)] = False
                elif mir[ax] == 0: continue
                else: sl[ax] = 0; keep[tuple(sl)] = False; tie[ax] = par(ax, c) == 1
            k = np.flatnonzero(keep.ravel()); q = np.full(keep.size, -1); q[k] = cnt + np.arange(len(k)); cnt += len(k); q = q.reshape(M)
            if tie[0]: q[0] = q[1]
            if tie[1]: q[:, 0] = q[:, 1]
            rn[c] = q
        return num, rn, cnt, nbod
    grps = o.get('grps'); num, rn, cnt, nbod = numbers((0, 0) if grps else mir)
    N = cnt; out = {'o': o, 'n': N, 'nbody': nbod}
    # ---- pieces
    def roomcut(X, K):
        for ax in range(3):
            e = np.eye(3)[ax]
            for v in kn[ax][1:-1]: X, K = both(cut(X, K, e, v))
        cn = X.mean(1); c = np.stack([np.searchsorted(kn[d], cn[:, d]) - 1 for d in range(3)], 1); return X, np.concatenate([K, c], 1)
    def minus(X, K, b):                     # part outside the coat box of b, part inside it
        outp = []
        for nrm, of in b.outer(): (Xo, Ko), (X, K) = cut(X, K, nrm, of); outp.append((Xo, Ko))
        return (np.concatenate([p[0] for p in outp]), np.concatenate([p[1] for p in outp])), (X, K)
    L = []
    for ib, b in enumerate(bod):
        X, K = b.tet, np.concatenate([b.key, -np.ones((len(b.key), 2), int)], 1)
        (X, K), _ = cut(X, K, np.array([0, 0, 1.]), zlo)
        if mir: pass
        for b2 in bod:
            for nrm, of in b2.kinks(): X, K = both(cut(X, K, nrm, of))           # kinks of the distance
        for jb, b2 in enumerate(bod):
            if jb == ib: continue
            (Xo, Ko), (Xi, Ki) = minus(X, K, b2)
            if jb > ib:                     # shared region: cut by the other's cells; counted once
                _, (Xs, Ks_) = (lambda r: (None, r))((Xi, Ki)); lo, hi = Xi.min(1), Xi.max(1); acc = []
                for s2 in range(len(b2.tet)):
                    Y = b2.tet[s2]; m = ((lo < Y.max(0) - 1e-10) & (hi > Y.min(0) + 1e-10)).all(1)
                    if not m.any(): continue
                    Z, Kz = Xi[m], Ki[m]
                    for f in range(4):
                        p, q, r = Y[[i for i in range(4) if i != f]]; nn = np.cross(q - p, r - p); nn = nn/np.linalg.norm(nn); nn = nn if (Y[f] - p) @ nn > 0 else -nn; (Z, Kz), _ = cut(Z, Kz, nn, nn @ p)
                        if not len(Z): break
                    if len(Z): Kz = Kz.copy(); Kz[:, 2:4] = b2.key[s2]; acc.append((Z, Kz))
                X, K = np.concatenate([Xo] + [p[0] for p in acc]), np.concatenate([Ko] + [p[1] for p in acc])
            else: X, K = Xo, Ko
        for b2 in bod:
            if isinstance(b2, Ball): X, K = b2.clear(X, K)
        if ib == 1: K = K[:, [2, 3, 0, 1]]
        L.append(roomcut(X, K))
    C = np.array(list(itertools.product(*[range(len(k) - 1) for k in kn]))); lo = np.stack([kn[d][C[:, d]] for d in range(3)], 1); hi = np.stack([kn[d][C[:, d] + 1] for d in range(3)], 1)
    touch = np.zeros(len(C), bool)
    for b in bod:
        r = b.rad; touch |= (np.linalg.norm(np.clip(b.cen, lo, hi) - b.cen, axis=1) < r)
    Ct = C[touch]; X = []; 
    for pm in itertools.permutations(range(3)):
        v = [lo[touch]]; 
        for d in pm: y = v[-1].copy(); y[:, d] = hi[touch][:, d]; v.append(y)
        X.append(np.stack(v, 1))
    X = np.concatenate(X); K = np.concatenate([-np.ones((6*len(Ct), 4), int), np.tile(Ct, (6, 1))], 1)
    for b in bod: (X, K), _ = minus(X, K, b)
    L.append((X, K)); X = np.concatenate([p[0] for p in L]); K = np.concatenate([p[1] for p in L]); vol = abs(np.linalg.det(X[:, 1:] - X[:, :1]))/6
    out['pieces'] = len(X); tot = vol.sum() + np.prod(hi - lo, 1)[~touch].sum(); full = np.prod([k[-1] - k[0] for k in kn]) - sum(b.vol for b in bod)/(4 if mir else 1); out['volerr'] = float(tot/full - 1)
    nc = [len(k) - 1 for k in kn]; cell = (K[:, 4]*nc[1] + K[:, 5])*nc[2] + K[:, 6]; nt = [len(b.w.T) + 1 for b in bod] + [1]; code = ((K[:, 0] + 1)*nt[1] + K[:, 2] + 1)*np.prod(nc) + cell
    od = np.argsort(code, kind='stable'); X, K, vol, code = X[od], K[od], vol[od], code[od]; st = np.flatnonzero(np.r_[True, np.diff(code) > 0]); en = np.r_[st[1:], len(code)]; out['groups'] = len(st); out['t_cut'] = round(time.time() - t0, 1)
    # ---- local numbers of each group, pattern
    def rnum(c): return rn[:, c[0]:c[0] + 4, c[1]:c[1] + 4, c[2]:c[2] + 4].reshape(3, 64).ravel()
    def lnum(k):
        r = []
        if k[0] >= 0: d = bod[0].w.dof[k[0]]; r.append(np.concatenate([num[0][c*bod[0].k + d] for c in range(4)]))
        if k[2] >= 0: d = bod[1].w.dof[k[2]]; r.append(np.concatenate([num[1][c*bod[1].k + d] for c in range(4)]))
        r.append(rnum(k[4:])); return np.concatenate(r)
    grp = [(K[s], s, e) for s, e in zip(st, en)]; free = C[~touch]; ln = [lnum(k) for k, _, _ in grp] + [rnum(c) for c in free]
    ri = np.repeat(np.arange(len(ln)), [len(q) for q in ln]); ci = np.concatenate(ln); ok = ci >= 0; G = sp.csr_matrix((np.ones(ok.sum(), np.float32), (ri[ok], ci[ok])), (len(ln), N)); pat = sp.triu(G.T @ G, format='csr'); pat.sort_indices(); ip, ix = pat.indptr.astype(np.int64), pat.indices; dat = np.zeros(len(ix)); del pat; out['nnz'] = len(ix)
    Ld = o['loads']; V = [np.array([l[ib][:3] for l in Ld], float) for ib in range(nb_)]; Om = [np.array([l[ib][3:] for l in Ld], float) for ib in range(nb_)]; nl = len(Ld); F = np.zeros((N, nl)); E0 = np.zeros((nl, nl))
    def splines(c, x):
        v = [S[d].ev(c[d], x[:, d]) for d in range(3)]; n = len(x); p = lambda i, j, k: np.einsum('ni,nj,nk->nijk', v[0][i], v[1][j], v[2][k]).reshape(n, 64)
        g = np.stack([p(1, 0, 0), p(0, 1, 0), p(0, 0, 1)], 2); H_ = np.empty((n, 64, 3, 3)); H_[:, :, 0, 0] = p(2, 0, 0); H_[:, :, 1, 1] = p(0, 2, 0); H_[:, :, 2, 2] = p(0, 0, 2)
        H_[:, :, 0, 1] = H_[:, :, 1, 0] = p(1, 1, 0); H_[:, :, 0, 2] = H_[:, :, 2, 0] = p(1, 0, 1); H_[:, :, 1, 2] = H_[:, :, 2, 1] = p(0, 1, 1); return p(0, 0, 0), g, H_
    def weights(x, k):
        D = [b.dist(x) for b in bod]; w = []
        for ib in range(nb_):
            if k[2*ib] < 0: w.append(None); continue
            f = one_minus(comp(h_(D[ib][0]/bod[ib].c), (None, D[ib][1]/bod[ib].c, D[ib][2]/bod[ib].c))); ot = zcoord(x)
            if plant != 'nofloor' and not (nb_ == 2): s = share(D[ib], ot); f = mul(f, one_minus(comp(h_(s[0]), s)))
            if nb_ == 2: s = share(D[ib], D[1 - ib]); f = mul(f, one_minus(comp(h_(s[0]), s)))
            w.append(f)
        w0 = (np.ones(len(x)), np.zeros((len(x), 3)), np.zeros((len(x), 3, 3)))
        for f in w:
            if f is not None: w0 = tuple(p - q for p, q in zip(w0, f))
        return w, w0
    # points a side for each piece: many where the piece is long against the local film thickness
    qs = o.get('qs', [3, 4, 6, 8]); th = o.get('qth', [.25, .5, 1.]); rl = {q: rule(q) for q in set(qs) | {o.get('qroom', 4)}}; ta = time.time(); rat = np.zeros(len(X)); V4 = X.reshape(-1, 3); far = np.full(len(V4), 9.)
    DD = [b.dist(V4)[0] for b in bod]; far = DD[0] + (DD[1] if nb_ == 2 else V4[:, 2]); ed = np.max([np.linalg.norm(X[:, i] - X[:, j], axis=1) for i, j in itertools.combinations(range(4), 2)], 0); rat = ed/np.maximum(far.reshape(-1, 4).min(1), 1e-12)
    Q = np.array(qs)[np.searchsorted(th, rat)]; alone = (K[:, 0] < 0) & (K[:, 2] < 0); Q[alone] = o.get('qroom', 4); out['points'] = int((Q.astype(float)**3).sum())
    od = np.lexsort((Q, np.repeat(np.arange(len(st)), en - st))); X, K, vol, Q = X[od], K[od], vol[od], Q[od]
    def part(gis, dat, F, E0):
      for gi in gis:
        k, s, e = grp[gi]
        Kl = None; roomonly = k[0] < 0 and k[2] < 0; 
        cutq = [s + i for i in np.flatnonzero(np.r_[True, np.diff(Q[s:e]) != 0])] + [e]
        for s1, e1, q_ in [(i, min(i + max(1, 2400//Q[l]**3), h), Q[l]) for l, h in zip(cutq[:-1], cutq[1:]) for i in range(l, h, max(1, 2400//Q[l]**3))]:
            lam, wl = rl[q_]; x = np.einsum('qa,nad->nqd', lam, X[s1:e1]).reshape(-1, 3); wt = np.sqrt((vol[s1:e1, None]*wl).ravel()); w, w0 = weights(x, k); Bt = 0; npt = len(x); B = np.empty((npt, 8 if a else 5, sum(112 for f in w if f is not None) + 192)); oc = 0
            for ib in range(nb_):
                if w[ib] is None: continue
                t = np.full(npt, k[2*ib]); u = np.repeat(K[s1:e1, 2*ib + 1], len(wl)); N_, g, H_ = bod[ib].w.eval(t, u, x); kern(B, oc, *w[ib], N_, g, H_, wt, a, True)
                if isinstance(bod[ib], Ball):
                    D = bod[ib].dist(x); D = tuple(q_/bod[ib].c for q_ in D); kern(B, oc, *mul(w[ib], comp((D[0]**2, 2*D[0], 2 + 0*D[0]), D)), N_, g, H_, wt, a, False)
                oc += 112; Bt = Bt + told(w[ib], x, bod[ib].cen, V[ib], Om[ib], a)
            kern(B, oc, *w0, *splines(k[4:], x), wt, a, False); B = B.reshape(-1, B.shape[2]); Kl = (0 if Kl is None else Kl) + B.T @ B
            if not roomonly: Bt = (five(Bt)*wt[:, None, None]).reshape(-1, nl); q = ln[gi]; z = q >= 0; np.add.at(F, q[z], (B.T @ Bt)[z]); E0 += Bt.T @ Bt
        scat(ip, ix, dat, ln[gi], Kl)
    def energy(gis, xg):
      R = np.zeros(4)
      for gi in gis:
        k, s, e = grp[gi]
        Kl = None; roomonly = k[0] < 0 and k[2] < 0; 
        cutq = [s + i for i in np.flatnonzero(np.r_[True, np.diff(Q[s:e]) != 0])] + [e]
        for s1, e1, q_ in [(i, min(i + max(1, 2400//Q[l]**3), h), Q[l]) for l, h in zip(cutq[:-1], cutq[1:]) for i in range(l, h, max(1, 2400//Q[l]**3))]:
            lam, wl = rl[q_]; x = np.einsum('qa,nad->nqd', lam, X[s1:e1]).reshape(-1, 3); wt = np.sqrt((vol[s1:e1, None]*wl).ravel()); w, w0 = weights(x, k); Bt = 0; npt = len(x); B = np.empty((npt, 8 if a else 5, sum(112 for f in w if f is not None) + 192)); oc = 0
            for ib in range(nb_):
                if w[ib] is None: continue
                t = np.full(npt, k[2*ib]); u = np.repeat(K[s1:e1, 2*ib + 1], len(wl)); N_, g, H_ = bod[ib].w.eval(t, u, x); kern(B, oc, *w[ib], N_, g, H_, wt, a, True)
                if isinstance(bod[ib], Ball):
                    D = bod[ib].dist(x); D = tuple(q_/bod[ib].c for q_ in D); kern(B, oc, *mul(w[ib], comp((D[0]**2, 2*D[0], 2 + 0*D[0]), D)), N_, g, H_, wt, a, False)
                oc += 112; Bt = Bt + told(w[ib], x, bod[ib].cen, V[ib], Om[ib], a)
            kern(B, oc, *w0, *splines(k[4:], x), wt, a, False); y = np.where(ln[gi] >= 0, xg[ln[gi]], 0.); st_ = B @ y
            if not roomonly: st_ = st_ + (five(Bt)*wt[:, None, None])[:, :, 0]
            en_ = (st_**2).sum(1); hz = x[:, 2] - zlo; dd = far_(x); inn = (np.abs(x[:, :2]) < bod[0].b[0]).all(1); lowz = hz < o['g']; r_ = np.where(inn & lowz, 0, np.where(lowz, 1, np.where(dd < .3, 2, 3))); R += np.bincount(r_, en_, 4)
      return R
    far_ = lambda x: bod[0].dist(x)[0]
    np_ = o.get('procs', 1); wgt = np.array([(e - s)*(1 if k[0] >= 0 or k[2] >= 0 else .5) for k, s, e in grp])
    if np_ == 1: part(range(len(grp)), dat, F, E0)
    else:
        import os, mmap; gs = np.array_split(np.random.default_rng(0).permutation(len(grp)), np_); mem = []; pid = []
        for i in range(np_):
            sz = len(dat) + F.size + E0.size; mm = mmap.mmap(-1, 8*sz); mem.append(np.frombuffer(mm)); p = os.fork()
            if p == 0:
                rc = 1
                try: m = mem[-1]; part(gs[i], m[:len(dat)], m[len(dat):len(dat) + F.size].reshape(F.shape), m[len(dat) + F.size:].reshape(E0.shape)); rc = 0
                except BaseException: import traceback; traceback.print_exc()
                os._exit(rc)
            pid.append(p)
        bad = [os.waitpid(p, 0)[1] for p in pid]
        if any(bad): raise RuntimeError('a part of the sums failed')
        for m in mem: dat += m[:len(dat)]; F += m[len(dat):len(dat) + F.size].reshape(F.shape); E0 += m[len(dat) + F.size:].reshape(E0.shape)
        del mem
    t, w = leggauss(4); t = (t + 1)/2; w = w/2; lt = np.array(list(itertools.product(t, t, t))); wt3 = np.array([i*j*k for i in w for j in w for k in w]); memo = {}
    for m, c in enumerate(free):
        l, h = np.array([kn[d][c[d]] for d in range(3)]), np.array([kn[d][c[d] + 1] for d in range(3)]); x = l + lt*(h - l); B = np.empty((64, 8 if a else 5, 192)); kern(B, 0, np.ones(64), np.zeros((64, 3)), np.zeros((64, 3, 3)), *splines(c, x), np.sqrt(wt3*np.prod(h - l)), a, False); B = B.reshape(-1, 192); scat(ip, ix, dat, ln[len(grp) + m], B.T @ B)
    out['t_sum'] = round(time.time() - ta, 1); ta = time.time()
    # ---- solve
    A = sp.csr_matrix((dat, ix, ip), (N, N)); del dat, ix, ip
    if not grps: finish(o, out, A, F, E0)
    else:
        out['by'] = {}
        for nm, (mr, cols) in grps.items():     # the same sums, each symmetry's own numbers
            n2, r2, c2, b2 = numbers(mr); old = np.concatenate([q for q in num] + [rn.ravel()]); new = np.concatenate([q for q in n2] + [r2.ravel()]); k = (old >= 0) & (new >= 0); mp = np.full(N, -1); mp[old[k]] = new[k]; i = np.flatnonzero(mp >= 0)
            Z = sp.csr_matrix((np.ones(len(i)), (i, mp[i])), (N, c2)); Az = (Z.T @ sp.triu(A, 1, format='csr') @ Z).tocsr(); Az = sp.triu(Az, format='csr') + sp.tril(Az, format='csr').T.tocsr() + Z.T @ sp.diags(A.diagonal()) @ Z; Az = Az.tocsr(); r = {'n': c2}; xs = finish(o, r, Az, Z.T @ F[:, cols], E0[np.ix_(cols, cols)]); out['by'][nm] = r
            if o.get('where') and nm == 'z': R = energy(range(len(grp)), Z @ xs[:, 0]); out['where'] = (4*np.append(R, E0[0, 0] + 0 - 0)).tolist()
    out['sec'] = round(time.time() - t0, 1); out['gib'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2); return out
def finish(o, out, A, F, E0):
    import pypardiso; N, nl = F.shape; ta = time.time(); dg = A.diagonal(); hold = o.get('hold', 1e-12); z = dg <= 0; out['zero'] = int(z.sum())
    sc = 1/np.sqrt(np.where(z, 1, dg)); Dg = sp.diags(sc); A = (Dg @ A @ Dg).tocsr(); A = (A + sp.diags(hold + z*1.)).tocsr(); A.sort_indices(); f = sc[:, None]*F
    ps = pypardiso.PyPardisoSolver(mtype=2); ps.factorize(A); x = ps.solve(A, -f).reshape(N, nl); full = lambda y: A @ y + A.T @ y - (1 + hold + z*1.)[:, None]*y
    r = -f - full(x); x = x + ps.solve(A, r).reshape(N, nl); E = E0 + x.T @ f + f.T @ x + x.T @ full(x); out['E'] = ((E + E.T)/2).tolist(); pass
    y = np.random.default_rng(0).normal(size=(N, 1)); v = y.copy()
    for _ in range(12): y = y/np.linalg.norm(y); y = ps.solve(A, y).reshape(N, 1); v = v/np.linalg.norm(v); v = full(v)
    lmax, lmin = float(np.linalg.norm(v)), 1/float(np.linalg.norm(y)); out['k'] = lmax/lmin; out['kload'] = [float(lmax*(x[:, i]**2).sum()/E[i, i]) for i in range(nl)]; out['resid'] = float(abs(r).max()/abs(f).max())
    if o.get('orders'):
        p = np.random.default_rng(1).permutation(N); Fu = (A + sp.triu(A, 1).T).tocsr(); Ap = sp.triu(Fu[p][:, p], format='csr'); Ap.sort_indices(); ps.free_memory(everything=True); ps = pypardiso.PyPardisoSolver(mtype=2); ps.factorize(Ap); xp = ps.solve(Ap, -f[p]).reshape(N, nl); E2 = E0 + xp.T @ f[p]; E1 = E0 + x.T @ f; out['orders'] = float(abs(np.diag(E2)/np.diag(E1) - 1).max())
    ps.free_memory(everything=True); out['t_solve'] = round(time.time() - ta, 1); return sc[:, None]*x
UN = dict(x=0, y=1, z=2, rx=3, ry=4, rz=5)
def load(*l):
    """names as 'z' or [[coef,name],..] per body"""
    r = []
    for s in l:
        v = [0.]*6
        for c, m in ([[1, s]] if isinstance(s, str) else s): v[UN[m]] += c
        r.append(v)
    return r
MG = {'z': (1, 1), 'x,ry': (-1, 1), 'rz': (-1, -1)}
def cube(g, n, nd, hr, grp='z,x,ry,rz', **k):
    """one box straight over the floor, a quarter, all symmetries from one set of sums. Full body's forces"""
    b = k.pop('b', [1, 1, 1]); bo = {m: k.pop(m) for m in ('q_', 'qd', 'c', 'jit', 'lat', 'dep') if m in k}; L = grp.split(',')
    if 'q_' in bo: bo['q'] = bo.pop('q_')
    gr = {m: (v, [L.index(l) for l in m.split(',')]) for m, v in MG.items() if m.split(',')[0] in L}
    return gather(run(dict(bodies=[dict(b=b, cen=[0, 0, g + b[2]], n=n, nd=nd, **bo)], hr=hr, loads=[load(s) for s in L], mir=(1, 1), grps=gr, g=g, **k)), 4)
def gather(r, fac):
    r['F'] = {}; r['k'] = max(q['k'] for q in r['by'].values()); r['kload'] = [max(max(q['kload']) for q in r['by'].values())]; r['orders'] = [q.get('orders') for q in r['by'].values()]; r['E'] = 0
    for m, q in r['by'].items():
        for i, l in enumerate(m.split(',')): r['F'][l] = fac*q['E'][i][i]
        if len(q['E']) > 1: r['F']['x_ry'] = fac*q['E'][0][1]
    return r
ALL = ['x', 'y', 'z', 'rx', 'ry', 'rz']
def posed(pose, g, n, nd, hr, **k):
    """turned cube, all six motions, no mirrors"""
    from poses import R, cen
    bo = {m: k.pop(m) for m in ('q_', 'qd', 'c', 'jit', 'lat', 'dep') if m in k}
    if 'q_' in bo: bo['q'] = bo.pop('q_')
    r = run(dict(bodies=[dict(cen=cen(pose, g), R=(np.eye(3) if pose == 's' else R(pose)).tolist(), n=n, nd=nd, **bo)], hr=hr, loads=[load(s) for s in ALL], g=g, pose=pose, **k)); r['M'] = np.round(r['E'], 5).tolist(); return r
def pair(g, n, nd, hr, **k):
    """two cubes, faces at gap g, in a room twice as high; opposite (z: towards, x: sliding apart) or joint (rz, ry) motions. Half the energy: one body's force"""
    bo = {m: k.pop(m) for m in ('q_', 'qd', 'c', 'lat', 'dep') if m in k}
    if 'q_' in bo: bo['q'] = bo.pop('q_')
    z = g/2 + 1; L = [('z', 'z', -1), ('x', 'x', -1), ('ry', 'ry', 1), ('rz', 'rz', 1), ('rzo', 'rz', -1)]; gr = {'z': ((1, 1), [0]), 'x,ry': ((-1, 1), [1, 2]), 'rz,rzo': ((-1, -1), [3, 4])}
    return gather(run(dict(bodies=[dict(cen=[0, 0, z], n=n, nd=nd, **bo), dict(cen=[0, 0, -z], n=n, nd=nd, **bo)], hr=hr, loads=[load(l, [[sg, l]]) for _, l, sg in L], mir=(1, 1), grps=gr, g=g, zlo=-5., **k)), 2)
def corner(g, n, nd, hr, k, **q):
    """cube, corner down, over a fixed ball (gap g at the corner); the cube's six motions"""
    from poses import R; c = q.pop('c', .5); z = g/2 + np.sqrt(3.); bb = q.pop('cb', .5)
    r = run(dict(bodies=[dict(cen=[0, 0, z], R=R('c').tolist(), n=n, nd=nd, c=c, lat=q.pop('lat', None), dep=q.pop('dep', None)), dict(ball=k, cen=[0, 0, -1 - g/2], nd=q.pop('ndb', nd), c=bb)], hr=hr, loads=[load(s, [[0, 'x']]) for s in ALL], g=g, zlo=-5., **q)); r['M'] = np.round(r['E'], 5).tolist(); return r
def ballwall(g, nd, hr, k, **q):
    r = run(dict(bodies=[dict(ball=k, cen=[0, 0, 1 + g], nd=nd, c=q.pop('cb', .5))], hr=hr, loads=[load(s) for s in ALL], g=g, **q)); r['M'] = np.round(r['E'], 5).tolist(); return r
def show(r):
    o = r['o']; q = {k: v for k, v in r.items() if k not in ('o', 'E', 'by')}; q['o'] = {k: v for k, v in o.items() if k not in ('loads', 'grps')}; print(json.dumps(q, default=float), flush=True)
if __name__ == '__main__':
    for s in sys.argv[1:]: k = json.loads(s); f = dict(cube=cube, posed=posed, pair=pair, corner=corner, ball=ballwall)[k.pop('do', 'cube')]; show(f(**k))
