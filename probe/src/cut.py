"""cut.py: the common cut of the grids' small triangles, exact on straight sides. A piece = a convex polygon and, for every body, the number of its small triangle there (-1: none)."""
import numpy as np
from numba import njit
MV = 20
@njit(cache=True)
def _half(P, n, a, b, side, O):                     # keep the part of the convex polygon P on the left (side 1) or right (-1) of the line a -> b
    dx, dy = b[0]-a[0], b[1]-a[1]; k = 0; q = n-1; sq = side*(dx*(P[q, 1]-a[1])-dy*(P[q, 0]-a[0]))
    for p in range(n):
        sp = side*(dx*(P[p, 1]-a[1])-dy*(P[p, 0]-a[0]))
        if (sp > 0 and sq < 0) or (sp < 0 and sq > 0): z = sq/(sq-sp); O[k, 0] = P[q, 0]+z*(P[p, 0]-P[q, 0]); O[k, 1] = P[q, 1]+z*(P[p, 1]-P[q, 1]); k += 1
        if sp >= 0: O[k, 0] = P[p, 0]; O[k, 1] = P[p, 1]; k += 1
        q = p; sq = sp
    return k
@njit(cache=True)
def _area(P, n):
    s = 0.
    for i in range(1, n-1): s += (P[i, 0]-P[0, 0])*(P[i+1, 1]-P[0, 1])-(P[i+1, 0]-P[0, 0])*(P[i, 1]-P[0, 1])
    return s/2
@njit(cache=True)
def _bins(S, lo, h, nx, ny):
    n = len(S); cnt = np.zeros(nx*ny+1, np.int64); B = np.empty((n, 4), np.int64)
    for k in range(n):
        for a in range(2): B[k, a] = max(0, int((S[k, :, a].min()-lo[a])/h)); B[k, a+2] = min((nx, ny)[a]-1, int((S[k, :, a].max()-lo[a])/h))
        for i in range(B[k, 0], B[k, 2]+1):
            for j in range(B[k, 1], B[k, 3]+1): cnt[i*ny+j+1] += 1
    ptr = np.cumsum(cnt); idx = np.empty(ptr[-1], np.int64); pos = ptr.copy()
    for k in range(n):
        for i in range(B[k, 0], B[k, 2]+1):
            for j in range(B[k, 1], B[k, 3]+1): idx[pos[i*ny+j]] = k; pos[i*ny+j] += 1
    return ptr, idx, B
@njit(cache=True)
def _cut(P, N, G, col, S, first, live, hull, h, tiny):
    """cut every piece by the small triangles S of body `col` (live 1: in the water; 2: between the coat's rim and its hull, still the others' water; 0: matter); the rest outside the convex hull stays; what lies under dead triangles goes."""
    lo = np.array([hull[:, 0].min(), hull[:, 1].min()]); hi = np.array([hull[:, 0].max(), hull[:, 1].max()]); nx, ny = int((hi[0]-lo[0])/h)+1, int((hi[1]-lo[1])/h)+1; ptr, idx, B = _bins(S, lo, h, nx, ny)
    cap = 2*len(P)+8*len(S)+1000; Q = np.empty((cap, MV, 2)); M = np.empty(cap, np.int64); H = np.empty((cap, G.shape[1]), np.int64); k = 0; A, C = np.empty((MV+4, 2)), np.empty((MV+4, 2)); nh = len(hull)
    for p in range(len(P)):
        n = N[p]; x0, x1, y0, y1 = P[p, :n, 0].min(), P[p, :n, 0].max(), P[p, :n, 1].min(), P[p, :n, 1].max()
        if k+400 > cap: Q2 = np.empty((2*cap, MV, 2)); Q2[:k] = Q[:k]; Q = Q2; M2 = np.empty(2*cap, np.int64); M2[:k] = M[:k]; M = M2; H2 = np.empty((2*cap, G.shape[1]), np.int64); H2[:k] = H[:k]; H = H2; cap *= 2
        apart = x1 <= lo[0] or x0 >= hi[0] or y1 <= lo[1] or y0 >= hi[1]
        if not apart:                               # wholly outside one side of the hull?
            for e in range(nh):
                a, b = hull[e], hull[(e+1) % nh]; out = True
                for q in range(n):
                    if (b[0]-a[0])*(P[p, q, 1]-a[1])-(b[1]-a[1])*(P[p, q, 0]-a[0]) > 1e-14: out = False; break
                if out: apart = True; break
        if apart: Q[k, :n] = P[p, :n]; M[k] = n; H[k] = G[p]; k += 1; continue
        A[:n] = P[p, :n]; m = n; k0 = k             # outside: peel the hull's sides off one by one
        for e in range(nh):
            a, b = hull[e], hull[(e+1) % nh]; cutq = False
            for q in range(m):
                if (b[0]-a[0])*(A[q, 1]-a[1])-(b[1]-a[1])*(A[q, 0]-a[0]) < -1e-14: cutq = True; break
            if not cutq: continue
            c = _half(A, m, a, b, -1., C)
            if c > 2 and _area(C, c) > tiny: Q[k, :c] = C[:c]; M[k] = c; H[k] = G[p]; k += 1
            c = _half(A, m, a, b, 1., C); A[:c] = C[:c]; m = c
            if m < 3 or _area(A, m) <= tiny: m = 0; break
        if m == 0:
            continue
        i0, i1, j0, j1 = max(0, int((x0-lo[0])/h)), min(nx-1, int((x1-lo[0])/h)), max(0, int((y0-lo[1])/h)), min(ny-1, int((y1-lo[1])/h))
        for i in range(i0, i1+1):
            for j in range(j0, j1+1):
                for z in range(ptr[i*ny+j], ptr[i*ny+j+1]):
                    s = idx[z]
                    if not live[s] or i != max(i0, B[s, 0]) or j != max(j0, B[s, 1]): continue
                    A[:n] = P[p, :n]; m = n
                    for e in range(3):
                        c = _half(A, m, S[s, e], S[s, (e+1) % 3], 1., C); A[:c] = C[:c]; m = c
                        if m < 3: break
                    if m > 2 and _area(A, m) > tiny:
                        if k+1 >= cap: Q2 = np.empty((2*cap, MV, 2)); Q2[:k] = Q[:k]; Q = Q2; M2 = np.empty(2*cap, np.int64); M2[:k] = M[:k]; M = M2; H2 = np.empty((2*cap, G.shape[1]), np.int64); H2[:k] = H[:k]; H = H2; cap *= 2
                        Q[k, :m] = A[:m]; M[k] = m; H[k] = G[p]
                        if live[s] == 1: H[k, col] = first+s
                        k += 1
    return Q[:k].copy(), M[:k].copy(), H[:k].copy()
def apron(R):                                       # the convex hull of a coat's rim, and triangles filling what lies between
    from scipy.spatial import ConvexHull
    h = np.sort(ConvexHull(R).vertices); o = []; n = len(R)
    for a, b in zip(h, np.roll(h, -1)):
        k = [i % n for i in range(a, b+1 if b > a else b+n+1)][::-1]            # a pocket, turned to run anticlockwise
        while len(k) > 2:
            for j in range(len(k)):
                p, q, r = R[k[j-1]], R[k[j]], R[k[(j+1) % len(k)]]; c = lambda u, v, w: (v[0]-u[0])*(w[1]-u[1])-(v[1]-u[1])*(w[0]-u[0])
                if abs(c(p, q, r)) < 1e-13: k.pop(j); break
                if c(p, q, r) < 0: continue
                if any(c(p, q, R[z]) >= 0 and c(q, r, R[z]) >= 0 and c(r, p, R[z]) >= 0 for z in k if z not in (k[j-1], k[j], k[(j+1) % len(k)])): continue
                o.append([p, q, r]); k.pop(j); break
            else: raise SystemExit('STOP apron: a coat rim crosses itself')
    return R[h], np.array(o).reshape(-1, 3, 2)
def cut(room, bodies, nb, tiny=1e-15):
    """room: its small triangles (k,3,2); bodies: list of (small triangles, first number, live, hull). -> polygons, corner counts, tags."""
    P = np.zeros((len(room), MV, 2)); P[:, :3] = room; N = np.full(len(room), 3); G = np.full((len(room), nb), -1); G[:, 0] = np.arange(len(room))
    for c, (S, first, live, hull) in enumerate(bodies, 1): P, N, G = _cut(P, N, G, c, S, first, live, hull, .06, tiny)
    return P, N, G
def fan(P, N):                                      # polygons to triangles -> (k,3,2), number of the polygon
    T, K = [], []
    for n in range(3, N.max()+1):
        q = np.flatnonzero(N == n)
        for i in range(1, n-1): T.append(P[q][:, [0, i, i+1]]); K.append(q)
    T, K = np.concatenate(T), np.concatenate(K); u, v = T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]; k = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0] > 1e-16; return T[k], K[k]
def _nearest(T, m):                                 # least distance from m (one, or one a triangle) to the triangles' outlines
    d = np.full(len(T), np.inf)
    for i in range(3): a, e = T[:, i]-m, T[:, (i+1) % 3]-T[:, i]; z = np.clip(-(a*e).sum(1)/(e*e).sum(1), 0, 1); d = np.minimum(d, np.hypot(*(a+z[:, None]*e).T))
    return d
def reaches(T, m, R): return _nearest(T, m) < R*(1-1e-14)
@njit(cache=True)
def _strips(T, mm, RR, gx, gw):
    n = len(gx); cap = 16*len(T); X = np.empty((cap*n*n, 2)); W = np.empty(cap*n*n); O = np.empty(cap*n*n, np.int64); k = 0; pn, an = np.empty(3), np.empty(3)
    for t in range(len(T)):
        P = T[t]-mm[t]; m = mm[t]; R = RR[t]; c = P[0]+P[1]+P[2]; ref = np.arctan2(c[1], c[0]); cr_, sr = np.cos(ref), np.sin(ref); A = np.empty(9); na = 0; ph = np.empty(3)
        for i in range(3): ph[i] = np.arctan2(cr_*P[i, 1]-sr*P[i, 0], cr_*P[i, 0]+sr*P[i, 1]); A[na] = ph[i]; na += 1
        for i in range(3):
            j = (i+1) % 3; ex, ey = P[j, 0]-P[i, 0], P[j, 1]-P[i, 1]; l = np.sqrt(ex*ex+ey*ey); nx, ny = ey/l, -ex/l; p = P[i, 0]*nx+P[i, 1]*ny
            if p < 0: p, nx, ny = -p, -nx, -ny
            pn[i] = p; an[i] = np.arctan2(cr_*ny-sr*nx, cr_*nx+sr*ny); lo, hi = min(ph[i], ph[j]), max(ph[i], ph[j])
            if p < R:
                z = np.arccos(p/R)
                for a in (an[i]-z, an[i]+z):
                    a = (a+np.pi) % (2*np.pi)-np.pi
                    if a > lo and a < hi: A[na] = a; na += 1
        A = np.sort(A[:na])
        for q in range(na-1):
            a0, a1 = A[q], A[q+1]
            if a1-a0 < 1e-13: continue
            am = (a0+a1)/2; r0, r1, i0, i1 = 1e99, -1., -1, -1
            for i in range(3):
                j = (i+1) % 3; lo, hi = min(ph[i], ph[j]), max(ph[i], ph[j])
                if am > lo and am < hi:
                    r = pn[i]/np.cos(am-an[i])
                    if r < r0: r0 = r; i0 = i
                    if r > r1: r1 = r; i1 = i
            if r1 <= R or i0 == i1: continue
            for u in range(n):
                a = a0+(a1-a0)*gx[u]; lo = R if r0 < R else pn[i0]/np.cos(a-an[i0]); hi = pn[i1]/np.cos(a-an[i1]); d = hi-lo; ca, sa = np.cos(a), np.sin(a); ca, sa = cr_*ca-sr*sa, sr*ca+cr_*sa
                if d < -1e-13: raise ValueError('strip: negative width')
                if d < 1e-15: continue
                for v in range(n): r = lo+d*gx[v]; X[k, 0] = m[0]+r*ca; X[k, 1] = m[1]+r*sa; W[k] = gw[u]*gw[v]*(a1-a0)*d*r; O[k] = t; k += 1
    return X[:k].copy(), W[:k].copy(), O[:k].copy()
def strips(T, m, R, n): x, w = np.polynomial.legendre.leggauss(n); return _strips(T, np.array(m, float), np.array(R, float), (x+1)/2, w/2)
def fans(T, n):                                     # along rays from corner 0 of each triangle, the rays even (Gauss) along the far side: area exact
    x, w = np.polynomial.legendre.leggauss(n); x, w = (x+1)/2, w/2; a = T[:, :1]; P = T[:, 1, None]+x[None, :, None]*(T[:, 2]-T[:, 1])[:, None]; X = a[:, None]+x[None, None, :, None]*(P-a)[:, :, None]; u, v = T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]
    return X.reshape(-1, 2), (abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0])[:, None, None]*w[None, :, None]*(w*x)[None, None]).ravel(), np.repeat(np.arange(len(T)), n*n)
class Halvings(SystemExit): pass
def refine(T, K, act, ways, corners, theta, tenth, held=()):
    """halve (longest side) the triangles where two or more bodies act until width <= theta x (D_b + D_c), least over corners, middle and pairs; at a skin corner: until width <= tenth x the other body's D there; and until none reaches two true curves. act (len(T), nb): who acts. held: for every body the middle and radius each triangle K holds (0: none)."""
    film = act.sum(1) > 1; out = [(T[~film], K[~film])]; T, K, act = T[film], K[film], act[film]; nb = act.shape[1]
    for level in range(60):
        k = ~np.logical_or.reduce([np.hypot(*np.moveaxis(T-m[K][:, None], 2, 0)).max(1) <= R[K] for m, R in held]); T, K, act = T[k], K[k], act[k]     # wholly inside the true curve it holds: not water
        if not len(T): break
        E = np.roll(T, -1, 1)-T; ln = np.hypot(E[..., 0], E[..., 1]); w = ln.max(1); X = np.concatenate([T, T.mean(1, keepdims=True)], 1); D = np.full((len(T), 4, nb), np.inf)
        for b in range(nb): q = act[:, b]; D[q, :, b] = ways[b](X[q].reshape(-1, 2)).reshape(-1, 4); m, R = held[b]; D[(np.hypot(*np.moveaxis(X-m[K][:, None], 2, 0)) <= R[K][:, None])&q[:, None], b] = 0
        for b in range(nb):
            for c in corners[b]: q = (np.hypot(*(np.moveaxis(X, 2, 0)-c[:, None, None])) < 1e-12)&act[:, b, None]; D[q, b] = np.inf; D[q] *= tenth/theta     # at b's own corner D_b is nought and the other's alone counts
        srt = np.sort(D, 2); lim = np.where(np.isinf(srt[..., 1]), srt[..., 0], srt[..., 0]+srt[..., 1]).min(1)*theta; ok = (w <= lim)&(sum((((R[K] > 0)&reaches(T, m[K], R[K])).astype(int) for m, R in held), np.zeros(len(T), int)) < 2); out.append((T[ok], K[ok])); T, K, act, i = T[~ok], K[~ok], act[~ok], ln[~ok].argmax(1)
        r = np.arange(len(T)); a, b, c = T[r, i], T[r, (i+1) % 3], T[r, (i+2) % 3]; m = (a+b)/2; T = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)]); K = np.r_[K, K]; act = np.r_[act, act]
    else: raise Halvings('STOP refine: 60 halvings did not reach the width asked for (a corner on another skin?)')
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
