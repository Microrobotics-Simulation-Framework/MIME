"""table.py: the one table (cubics on triangles split in three, slope continuous) and the grids it is laid on.
A grid is data: corners, triangles, amounts. Order of a triangle's 12 amounts: value, slope x, slope y at its three corners, then the slope across the side opposite each corner."""
import numpy as np
from math import factorial
from numba import njit

cr = lambda a, b: a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
# ---- sums on a triangle: Gauss points exact to degree 10 (24 points, polished here to the last digit), and a product rule of any degree
_Z = [0.00817378, 0.023274, 0.05549519, 0.43440091, 0.0453773, 0.37636492, 0.03052929, 0.14261701, 0.82194767, 0.04641976, 0.14315715, 0.22675892, 0.03519447, 0.61365953, 0.35819562]
def _orbit(z):
    P, W = [], []
    for w, a in np.reshape(z[:6], (3, 2)): P += [(a, a), (a, 1-2*a), (1-2*a, a)]; W += [w]*3
    for w, a, b in np.reshape(z[6:], (3, 3)): c = 1-a-b; P += [(a, b), (b, a), (a, c), (c, a), (b, c), (c, b)]; W += [w]*6
    return np.array(P), np.array(W)
def gauss10():
    def res(z):
        P, W = _orbit(z); l = np.c_[P, 1-P.sum(1)]
        return np.array([(W*l[:, 0]**i*l[:, 1]**j*l[:, 2]**(10-i-j)).sum()*factorial(12)/(2.*factorial(i)*factorial(j)*factorial(10-i-j))-1 for i in range(11) for j in range(i+1) if 0 <= 10-i-j <= j])
    z = np.array(_Z)
    for _ in range(6):
        J = np.array([(res(z+1e-6*e)-res(z-1e-6*e))/2e-6 for e in np.eye(len(z))]).T; z = z-np.linalg.lstsq(J, res(z), rcond=None)[0]
    assert abs(res(z)).max() < 1e-12
    P, W = _orbit(z); return P, W/W.sum()
def product(n):                                     # n x n points, exact to degree 2 n - 2
    x, w = np.polynomial.legendre.leggauss(n); x, w = (x+1)/2, w/2; a, b = np.meshgrid(x, x, indexing='ij'); P = np.c_[a.ravel(), (b*(1-a)).ravel()]; W = (w[:, None]*w*(1-a)).ravel(); return P, W/W.sum()

# ---- the table on one triangle: 10 coefficients (of the products of l) for each of the 12 amounts, in each of the three small triangles
MONO = np.array([(0, 0, 0), (1, 1, 1), (2, 2, 2), (0, 0, 1), (0, 0, 2), (0, 1, 1), (1, 1, 2), (0, 2, 2), (1, 2, 2), (0, 1, 2)])
_MULT = np.array([1, 1, 1, 3, 3, 3, 3, 3, 3, 6.])
@njit(cache=True)
def hct(X, sgn, C, L, mult=_MULT):
    """X (3,2) corners (real or complex), sgn (3,): +1 if the stored side slope points along rot(next corner - this) else -1. Fills C (3,10,12), L (3,4,2): l_a = (1 if a = 0) + L[i,a] . (x - L[i,3]), L[i,3] the middle."""
    m = (X[0]+X[1]+X[2])/3
    near = np.zeros((3, 3, 12), X.dtype); toC = np.zeros((3, 12), X.dtype); side = np.zeros((3, 12), X.dtype); inner = np.zeros((3, 12), X.dtype)
    for j in range(3):                              # near[j,k]: the coefficient beside corner j towards corner k; near[j,j]: at j; toC[j]: towards the middle
        for k in range(3):
            near[j, k, 3*j] = 1; near[j, k, 3*j+1] = (X[k, 0]-X[j, 0])/3; near[j, k, 3*j+2] = (X[k, 1]-X[j, 1])/3
        toC[j, 3*j] = 1; toC[j, 3*j+1] = (m[0]-X[j, 0])/3; toC[j, 3*j+2] = (m[1]-X[j, 1])/3
    for i in range(3):
        p, q = (i+1) % 3, (i+2) % 3; tx, ty = X[q, 0]-X[p, 0], X[q, 1]-X[p, 1]; ln = np.sqrt(tx*tx+ty*ty); tx /= ln; ty /= ln; nx, ny = -ty*sgn[i], tx*sgn[i]
        vx, vy = m[0]-(X[p, 0]+X[q, 0])/2, m[1]-(X[p, 1]+X[q, 1])/2; vn, vt = vx*nx+vy*ny, vx*tx+vy*ty
        D = np.zeros(12, X.dtype); D[9+i] = vn; D[3*q] += 1.5*vt/ln; D[3*p] -= 1.5*vt/ln
        for c in (p, q): D[3*c+1] -= vt*tx/4; D[3*c+2] -= vt*ty/4
        side[i] = 2*(D/3-(toC[p]+toC[q])/4+(near[p, p]+3*near[p, q]+3*near[q, p]+near[q, q])/8)
    for j in range(3): inner[j] = (toC[j]+side[(j+1) % 3]+side[(j+2) % 3])/3
    mid = (inner[0]+inner[1]+inner[2])/3
    for i in range(3):
        p, q = (i+1) % 3, (i+2) % 3
        for k, v in enumerate((mid, near[p, p], near[q, q], inner[p], inner[q], toC[p], near[p, q], toC[q], near[q, p], side[i])): C[i, k] = v*mult[k]
        A, B, E = m, X[p], X[q]; det = (B[0]-A[0])*(E[1]-A[1])-(E[0]-A[0])*(B[1]-A[1])
        for a, (U, V) in enumerate(((B, E), (E, A), (A, B))): L[i, a, 0] = (U[1]-V[1])/det; L[i, a, 1] = (V[0]-U[0])/det
        L[i, 3] = m
@njit(cache=True)
def tables(X, T, sgn):
    C = np.zeros((3*len(T), 10, 12), X.dtype); L = np.zeros((3*len(T), 4, 2), X.dtype)
    for t in range(len(T)): hct(X[T[t]], sgn[t], C[3*t:3*t+3], L[3*t:3*t+3])
    return C, L

class Grid:
    """corners X (n,2), triangles T (m,3) anticlockwise. dof (m,12): numbers of the amounts; side slopes are stored along the normal of the side from its lower to its higher corner number."""
    def __init__(s, X, T):
        s.X = np.array(X, float); T = np.array(T); a, b, c = (s.X[T[:, i]] for i in range(3)); T[cr(b-a, c-a) < 0] = T[cr(b-a, c-a) < 0][:, [0, 2, 1]]; s.T = T; n = len(s.X)
        E = np.stack([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]], 1); s.sgn = np.where(E[:, :, 0] < E[:, :, 1], 1., -1.); E = np.sort(E, 2)
        s.E, inv, cnt = np.unique(E.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True); s.side = inv.reshape(-1, 3); s.open = np.flatnonzero(cnt == 1)
        s.n = 3*n+len(s.E); s.dof = np.concatenate([np.stack([3*T[:, i]+k for i in range(3) for k in range(3)], 1), 3*n+s.side], 1); s.C, s.L = tables(s.X, T, s.sgn)
        t = s.X[s.E[:, 1]]-s.X[s.E[:, 0]]; s.nrm = np.c_[-t[:, 1], t[:, 0]]/np.hypot(*t.T)[:, None]
    def small(s, X=None):                           # the small triangles (3 m, 3, 2)
        P = (s.X if X is None else X)[s.T]; m = P.mean(1); return np.stack([np.stack([m, P[:, (i+1) % 3], P[:, (i+2) % 3]], 1) for i in range(3)], 1).reshape(-1, 3, 2)
    def sample(s, f, g):                            # amounts of a function known by value f(X) and slope g(X): mid-side slopes are the mean of the two corners'
        v, d = f, g; a = np.zeros(s.n); n = len(s.X); a[0:3*n:3], a[1:3*n:3], a[2:3*n:3] = v, d[:, 0], d[:, 1]; a[3*n:] = ((d[s.E[:, 0]]+d[s.E[:, 1]])/2*s.nrm).sum(1); return a
    def angle(s):
        P = s.X[s.T]; o = []
        for i in range(3): u, v = P[:, (i+1) % 3]-P[:, i], P[:, (i+2) % 3]-P[:, i]; o.append(np.degrees(np.arccos((u*v).sum(1)/np.hypot(*u.T)/np.hypot(*v.T))))
        return np.min(o)

# ---- two makers of grids, one law of size
def lines(W, s_w, g, H):                            # from both walls inwards at s_w, growing by 1 + g to H, then even cells
    a = [0.]; s = s_w
    while s < H*(1-1e-9): a.append(a[-1]+s); s *= 1+g
    m = W-2*a[-1]; k = max(1, int(np.ceil(m/H-1e-9))); return np.r_[a[:-1], np.linspace(a[-1], W-a[-1], k+1), W-np.array(a[:-1])[::-1]]
def lattice(x, y):
    nx, ny = len(x)-1, len(y)-1; X = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2); N = lambda i, j: i*(ny+1)+j; T = []
    for i in range(nx):
        for j in range(ny): a, b, c, d = N(i, j), N(i+1, j), N(i+1, j+1), N(i, j+1); T += [(a, b, c), (a, c, d)] if (i+j) % 2 else [(a, b, d), (b, c, d)]
    return Grid(X, T)
def plain_distance(X, P):                           # distance to the closed outline P and its slope
    d = np.full(len(X), np.inf); g = np.zeros_like(X)
    for a, b in zip(P, np.roll(P, -1, 0)): t = np.clip((X-a)@(b-a)/((b-a)@(b-a)), 0, 1)[:, None]; v = X-a-t*(b-a); r = np.hypot(*v.T); k = r < d; d[k] = r[k]; g[k] = v[k]/np.maximum(r[k], 1e-300)[:, None]
    return d, g
def offset(P, L, s):                                # the convex outline P moved out by L, corners rounded, points about s apart
    o = []; n = len(P)
    for i in range(n):
        a, b, c = P[i-1], P[i], P[(i+1) % n]; u, v = b-a, c-b; t0, t1 = np.arctan2(-u[0], u[1]), np.arctan2(-v[0], v[1]); dt = (t1-t0) % (2*np.pi); k = max(1, int(np.ceil(L*dt/s))); th = t0+dt*np.arange(k+1)/k; arc = b+L*np.c_[np.cos(th), np.sin(th)]
        o.append(arc); e = arc[-1]; f = e+v; k = max(1, int(np.ceil(np.hypot(*v)/s))); o.append((e+(f-e)*(np.arange(1, k)/k)[:, None]))
    return np.concatenate(o)
def layout(P, L, s_c, g, s_max, inside=False, sharp=None):
    """a straight grid round the convex outline P (anticlockwise), coat depth L; with the inside if asked. Triangle sides about min(s_max, s_c + g x distance to the nearest sharp corner)."""
    import triangle
    P = np.array(P, float); sharp = P if sharp is None else sharp; R = offset(P, L, s_max); n, m = len(P), len(R)
    seg = [(i, (i+1) % n) for i in range(n)]+[(n+i, n+(i+1) % m) for i in range(m)]; d = dict(vertices=np.r_[P, R], segments=seg, segment_markers=[1]*n+[2]*m); f = 'pq28'
    if not inside: d['holes'] = [P.mean(0)]
    else: d['regions'] = [[*P.mean(0), 1, 0], [*(R[0]*.5+P[np.argmin(np.hypot(*(P-R[0]).T))]*.5), 2, 0]]; f += 'A'
    t = triangle.triangulate(d, f)
    for _ in range(40):
        V = t['vertices'][t['triangles']]; mid = V.mean(1); ar = abs(cr(V[:, 1]-V[:, 0], V[:, 2]-V[:, 0]))/2; r = np.min([np.hypot(*(mid-c).T) for c in sharp], 0) if len(sharp) else np.full(len(mid), 9e9); s = np.minimum(s_max, s_c+g*r); big = .6*s*s
        if (ar <= big*(1+1e-9)).all(): break
        t['triangle_max_area'] = big[:, None]; t.pop('neighbors', None); t = triangle.triangulate({k: v for k, v in t.items() if k != 'holes'} | ({} if inside else {'holes': [P.mean(0)]}), 'rpq28a'+('A' if inside else ''))
    G = Grid(t['vertices'], t['triangles']); assert G.angle() > 20, 'grid: an angle under 20 degrees'
    e = G.X[G.E].mean(1); near = lambda Q, x: plain_distance(x, Q)[0] < 1e-9
    G.skin_side = np.flatnonzero(near(P, e) & near(P, G.X[G.E[:, 0]]) & near(P, G.X[G.E[:, 1]])); G.rim_side = np.setdiff1d(G.open, G.skin_side); G.skin = np.unique(G.E[G.skin_side]); G.rim = np.unique(G.E[G.rim_side])
    G.loop, G.rim_loop = loop(G.E[G.skin_side]), loop(G.E[G.rim_side]); G.loop, G.rim_loop = (l if cr(G.X[l], np.roll(G.X[l], -1, 0)).sum() > 0 else l[::-1] for l in (G.loop, G.rim_loop))
    G.hull = R; G.inside = _in(P, G.X[G.T].mean(1)) if inside else np.zeros(len(G.T), bool); return G
def loop(E):                                        # the sides E of one closed line, in order
    to = {}; [to.setdefault(a, []).append(b) or to.setdefault(b, []).append(a) for a, b in E.tolist()]; o = [int(E[0, 0]), int(E[0, 1])]
    while True:
        n = [k for k in to[o[-1]] if k != o[-2]][0]
        if n == o[0]: return np.array(o)
        o.append(n)
def _in(P, x): o = np.ones(len(x), bool); [o.__iand__(cr(b-a, x-a) > 0) for a, b in zip(P, np.roll(P, -1, 0))]; return o
def rings(R, n, s_n, g, s_max, L):                  # n corners on the circle, rings along the normals; straight cells cut in two, alternating
    a = [s_n]
    while sum(a) < L*(1-1e-12): a.append(min(a[-1]*(1+g), s_max))
    if len(a) > 1 and sum(a)-L > a[-1]/2: a.pop()
    a = np.array(a); cap = a >= s_max*(1-1e-12)
    if not cap.any(): cap[-1] = True
    a[cap] += (L-a.sum())/cap.sum(); d = np.r_[0, np.cumsum(a)]; m = len(d); th = 2*np.pi*np.arange(n)/n; X = ((R+d)[:, None, None]*np.stack([np.cos(th), np.sin(th)], 1)[None]).reshape(-1, 2); T = []
    for i in range(m-1):
        for j in range(n): p, q, r, s = i*n+j, (i+1)*n+j, (i+1)*n+(j+1) % n, i*n+(j+1) % n; T += [(p, q, r), (p, r, s)] if (i+j) % 2 else [(p, q, s), (q, r, s)]
    G = Grid(X, T); lev = G.E//n; G.skin, G.rim = np.arange(n), np.arange(n)+(m-1)*n; G.skin_side, G.rim_side = np.flatnonzero((lev == 0).all(1)), np.flatnonzero((lev == m-1).all(1)); G.hull = X[(m-1)*n:]; G.inside = np.zeros(len(T), bool); return G
def filled(G, R, s_max):                            # rings and, inside their first corners, triangles growing from the skin's cells to s_max
    import triangle
    n = len(G.skin); P = G.X[:n]; c = 2*np.pi*R/n; t = triangle.triangulate(dict(vertices=P, segments=[(i, (i+1) % n) for i in range(n)]), 'pq28YY')
    for _ in range(40):
        V = t['vertices'][t['triangles']]; ar = abs(cr(V[:, 1]-V[:, 0], V[:, 2]-V[:, 0]))/2; big = .6*np.minimum(s_max, c+.6*(R-np.hypot(*V.mean(1).T)))**2
        if (ar <= big*(1+1e-9)).all(): break
        t['triangle_max_area'] = big[:, None]; t.pop('neighbors', None); t = triangle.triangulate(t, 'rpq28YYa')
    v = t['vertices']; assert np.allclose(v[:n], P); m = len(G.X); no = np.r_[np.arange(n), m+np.arange(len(v)-n)]; F = Grid(np.r_[G.X, v[n:]], np.r_[G.T, no[t['triangles']]]); lev = np.r_[np.arange(m)//n, np.full(len(v)-n, -1)][F.E]; top = m//n-1; ring = np.isin(F.E, np.arange(n)).all(1)&((abs(F.E[:, 0]-F.E[:, 1]) == 1)|(abs(F.E[:, 0]-F.E[:, 1]) == n-1))
    F.skin, F.rim, F.skin_side, F.rim_side, F.hull = G.skin, G.rim, np.flatnonzero(ring), np.flatnonzero((lev == top).all(1)), G.hull; F.inside = np.arange(len(F.T)) >= len(G.T); F.loop, F.rim_loop = np.arange(n), m-n+np.arange(n); return F
