"""Judge of seat R7SIN: r7se2's elements (tri.fem: quadratic speed exactly without divergence, so its power can only be too low), own triangle sizes: every slot, fin and gap has at least k triangles across, found by looking straight out and straight in from each place of each outline."""
import numpy as np, triangle, tri
from scipy.spatial import cKDTree
def widths(polys, room, m=.02):
    """-> places on the outlines, least way straight across water or body from there"""
    X, N = [], []
    for P in polys:
        for a, b in zip(P, np.roll(P, -1, 0)):
            L = np.hypot(*(b-a)); k = max(1, int(np.ceil(L/m))); t = (np.arange(k)+.5)/k; X.append(a+(b-a)*t[:, None]); N.append(np.tile([(b-a)[1]/L, -(b-a)[0]/L], (k, 1)))
    X, N = np.concatenate(X), np.concatenate(N); box = np.array([[0, 0], [room[0], 0], room, [0, room[1]]], float); S = np.concatenate([np.stack([P, np.roll(P, -1, 0)], 1) for P in [*polys, box]]); w = np.full(len(X), 9.); a, e = S[:, 0], S[:, 1]-S[:, 0]
    for d in (N, -N):
        for i in range(0, len(X), 2000):
            r = a[None]-X[i:i+2000, None]; q = d[i:i+2000, None]; D = q[..., 0]*e[:, 1]-q[..., 1]*e[:, 0]
            with np.errstate(all='ignore'): t = (r[..., 0]*e[:, 1]-r[..., 1]*e[:, 0])/D; u = (r[..., 0]*q[..., 1]-r[..., 1]*q[..., 0])/D
            t = np.where((abs(D) > 1e-12) & (u >= -1e-9) & (u <= 1+1e-9) & (t > 1e-7), t, 9.); w[i:i+2000] = np.minimum(w[i:i+2000], t.min(1))
    return X, w
def mesh(polys, room, k=3., f=1., layer=None, most=.22, corner=.004):
    n = 4; V = [np.array([[0, 0], [room[0], 0], [room[0], room[1]], [0, room[1]]], float)]; S = [np.array([[0, 1], [1, 2], [2, 3], [3, 0]])]
    for P in polys: m = len(P); V.append(P); S.append(np.stack([np.arange(m), (np.arange(m)+1) % m], 1)+n); n += m
    X, w = widths(polys, room); kc = cKDTree(np.concatenate([tri.corners(P) for P in polys]+[np.full((1, 2), -50.)])); o = np.unique((w/k*200).astype(int)); G = []        # w/k + .25 way, least over the places; places sorted in classes of w
    for c in np.unique(np.round(np.log2(np.maximum(w, .002))*2)): m = np.round(np.log2(np.maximum(w, .002))*2) == c; G.append((w[m].min(), cKDTree(X[m])))
    def size(x):
        h = np.minimum(most, corner+.25*kc.query(x)[0])
        for w_, t in G: h = np.minimum(h, w_/k+.25*t.query(x)[0])
        if layer: h = np.minimum(h, .8*layer+.3*np.min([tri.segdist(x, P) for P in polys], 0))
        return h*f
    T = triangle.triangulate(dict(vertices=np.concatenate(V), segments=np.concatenate(S)), 'pqQ')
    for _ in range(30):
        c = T['vertices'][T['triangles']]; mid = c.mean(1); a = .5*abs((c[:, 1, 0]-c[:, 0, 0])*(c[:, 2, 1]-c[:, 0, 1])-(c[:, 1, 1]-c[:, 0, 1])*(c[:, 2, 0]-c[:, 0, 0])); amax = .56*size(mid)**2
        if (a <= amax*1.05).all(): break
        T['triangle_max_area'] = np.where(a <= amax*1.05, a*2, np.maximum(amax, a/9)).reshape(-1, 1); T = triangle.triangulate({q: T[q] for q in ('vertices', 'triangles', 'segments', 'triangle_max_area')}, 'rpqaQ')
    X, t = T['vertices'], T['triangles']; mid = X[t].mean(1); lab = np.full(len(t), -1)
    for i, P in enumerate(polys): lab[tri.inpoly(mid, P)] = i
    return X, t, lab
def judge(polys, mus, loads, room, rho=0., f=1.):
    """-> power matrix, that of a coarser mesh, triangles"""
    P = []; ly = rho**-.5 if rho else None
    for k, g in ((2., 1.4*f), (4., f)): M = mesh(polys, room, k, g, ly); P.append(tri.fem(M, mus, loads, rho=rho)[0])
    return P[1], P[0], len(M[1])
