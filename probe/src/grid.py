"""grid.py: the one table (R2: cubics on triangles split in three) and the one maker of grids. Grids are data: corners and triangles.
Amounts at a corner: value, slope x, slope y; at a side: slope across it at its middle (its direction: from the lower corner number to the higher, turned left)."""
import numpy as np

# ten cubics on a small triangle (a, b, z), by powers of its three shares
POW = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3], [2, 1, 0], [1, 2, 0], [0, 2, 1], [0, 1, 2], [1, 0, 2], [2, 0, 1], [1, 1, 1]])
SIDES = np.array([[0, 1], [1, 2], [2, 0]])
MULT = np.array([1., 1, 1, 3, 3, 3, 3, 3, 3, 6])
def slopes(l):                                                   # slopes of the ten cubics in the three shares, at shares l: (points, 10, 3)
    o = np.zeros((len(l), 10, 3))
    for i in range(3): e = POW.copy(); e[:, i] = np.maximum(e[:, i]-1, 0); o[:, :, i] = MULT*POW[:, i]*np.prod(l[:, None]**e, 2)
    return o

def table(P, E):
    """P (n,3,2) corners, E (n,3,2) unit direction 'across' of each side -> C (n,3,10,12): the cubics' weights in each small triangle from the 12 amounts."""
    n = len(P); C = np.zeros((n, 3, 10, 12)); Z = P.mean(1); one = np.arange(12)
    val = np.zeros((n, 3, 12)); val[:, range(3), [0, 3, 6]] = 1
    toz = np.zeros((n, 3, 12)); tob = {}
    for i in range(3):
        toz[:, i] = val[:, i]; toz[:, i, 3*i+1:3*i+3] += (Z-P[:, i])/3
        for j in range(3):
            if j != i: tob[i, j] = val[:, i].copy(); tob[i, j][:, 3*i+1:3*i+3] += (P[:, j]-P[:, i])/3
    mid = np.zeros((n, 3, 12))
    for k, (i, j) in enumerate(SIDES):                          # slope across the side at its middle fixes the inner weight
        A = np.stack([P[:, i], P[:, j], Z], 2); A = np.concatenate([A, np.ones((n, 1, 3))], 1)
        a = np.linalg.solve(A, np.concatenate([E[:, k], np.zeros((n, 1))], 1)[..., None])[..., 0][:, :, None]
        s = a[:, 0]*(val[:, i]+2*tob[i, j]+tob[j, i])+a[:, 1]*(tob[i, j]+2*tob[j, i]+val[:, j])+a[:, 2]*(toz[:, i]+toz[:, j])
        t = -s*.75; t[:, 9+k] += 1; mid[:, k] = t/(1.5*a[:, 2])
    ring = np.stack([(mid[:, 0]+mid[:, 2]+toz[:, 0])/3, (mid[:, 1]+mid[:, 0]+toz[:, 1])/3, (mid[:, 2]+mid[:, 1]+toz[:, 2])/3], 1); cen = ring.mean(1)
    for k, (i, j) in enumerate(SIDES):
        for r, v in enumerate((val[:, i], val[:, j], cen, tob[i, j], tob[j, i], toz[:, j], ring[:, j], ring[:, i], toz[:, i], mid[:, k])): C[:, k, r] = v
    return C

class Grid:
    """corners X, triangles T (turned left); skin: corners whose value and slopes, and sides whose slope, are nought (True); fade amounts."""
    def __init__(s, X, T, tag=None):
        X = np.asarray(X, float); T = np.asarray(T, int); a = X[T[:, 1]]-X[T[:, 0]]; b = X[T[:, 2]]-X[T[:, 0]]; f = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0] < 0; T = T.copy(); T[f] = T[f][:, [0, 2, 1]]
        tag = np.zeros(len(T), int) if tag is None else tag; o = np.argsort(tag, kind='stable'); T, tag = T[o], tag[o]; s.X, s.T, s.tag = X, T, tag      # coat first, inside last
        e = np.sort(T[:, SIDES].reshape(-1, 2), 1); s.E, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True); s.TE = inv.reshape(-1, 3); s.edge = cnt == 1
        s.loc = np.concatenate([np.stack([3*T[:, i]+k for i in range(3) for k in range(3)], 1), 3*len(X)+s.TE], 1); s.n = 3*len(X)+len(s.E)
    def across(s, X): d = X[s.E[:, 1]]-X[s.E[:, 0]]; return np.stack([-d[:, 1], d[:, 0]], 1)/np.hypot(*d.T)[:, None]
    def cubics(s, X=None): X = s.X if X is None else X; return table(X[s.T], s.across(X)[s.TE]).reshape(-1, 10, 12)
    def small(s, X=None): X = s.X if X is None else X; P = X[s.T]; Z = P.mean(1); return np.stack([np.stack([P[:, i], P[:, j], Z], 1) for i, j in SIDES], 1).reshape(-1, 3, 2)
    def amounts(s, v, g, X=None): return np.concatenate([np.concatenate([v[:, None], g], 1).ravel(), (s.across(s.X if X is None else X)*(g[s.E[:, 0]]+g[s.E[:, 1]])/2).sum(1)])

h3 = lambda t: t*t*(3-2*t)
def fade(g, d, gd, L, B):
    """R11: value and slopes of 1 - h((d - (L - B)) / B) at the corners; nought at the rim by decree. d, gd: plain distance to the skin and its slope."""
    t = np.clip((d-(L-B))/B, 0, 1); v = 1-h3(t); v[t >= 1-1e-12] = 0; return g.amounts(v, -(6*t*(1-t)/B)[:, None]*gd)

def even(s, m, L):                                               # m cells from 0 to L, the first s, each next one thicker by one factor
    if s*m >= L: return np.linspace(0, L, m+1)
    a, b = 1.+1e-9, 50.
    for _ in range(200): c = (a+b)/2; a, b = (c, b) if s*(c**m-1)/(c-1) < L else (a, c)
    return np.append(s*(a**np.arange(m)-1)/(a-1), L)
def lattice(nx, ny): # cells cut in two, the cut's direction like a chessboard
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij'); i, j = i.ravel(), j.ravel(); a, b, c, d = (i*(ny+1)+j, (i+1)*(ny+1)+j, (i+1)*(ny+1)+j+1, i*(ny+1)+j+1); k = (i+j) % 2 == 0
    return np.concatenate([np.stack([a[k], b[k], c[k]], 1), np.stack([a[k], c[k], d[k]], 1), np.stack([a[~k], b[~k], d[~k]], 1), np.stack([b[~k], c[~k], d[~k]], 1)])

def room(W, Hh, H):                                              # even cells
    x, y = (np.linspace(0, A, max(int(round(A/H)), 1)+1) for A in (W, Hh)); return Grid(np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2), lattice(len(x)-1, len(y)-1))

def inside(X, on, s, m):
    """the grid inside a closed skin through the corners X[on] (turned left, seen whole from the middle 0): the skin drawn in to rings, m of them to the middle where that is nearest, the first s deep, by the one growth; a corner nearer to the last kept one than the ring is deep is dropped. -> all corners, triangles"""
    Y = X[on]; Z = np.roll(Y, -1, 0); cr = Y[:, 0]*Z[:, 1]-Y[:, 1]*Z[:, 0]; R = (cr/np.hypot(*(Z-Y).T)).min()
    if R <= 0: raise ValueError('the skin is not seen whole from the middle')
    d = even(s, m, R); N = len(X); new = []; T = []; k0 = np.arange(len(Y)); o = np.asarray(on)
    for i in range(1, m):
        P = (1-d[i]/R)*Y[k0]; h = d[i]-d[i-1]; keep = [0]
        for j in range(1, len(P)):
            if np.hypot(*(P[j]-P[keep[-1]])) >= h: keep.append(j)
        if len(keep) > 3 and np.hypot(*(P[keep[-1]]-P[0])) < h: keep.pop()
        if len(keep) < 5: break
        q = N+np.arange(len(keep)); N += len(q); new.append(P[keep]); ends = np.append(keep, len(P))
        for c in range(len(q)):                                  # the corners between two kept ones: half go to the one, half to the other
            r = o[np.arange(ends[c], ends[c+1]+1) % len(o)]; z = len(r)//2; u, v = q[c], q[(c+1) % len(q)]; T += [(r[e], r[e+1], u if e < z else v) for e in range(len(r)-1)]+[(r[z], v, u)]
        o, k0 = q, k0[keep]
    return np.concatenate([X, *new, np.zeros((1, 2))]), np.array(T+[(o[e], o[(e+1) % len(o)], N) for e in range(len(o))])
def columns(b, u, d, filled=0):
    """corners b + d u (feet b, directions u, turned left); columns that start at one foot share it: their first cell is one triangle. filled: matter that bends has rings of that many cells inside as well"""
    n, m = len(b), len(d); key = np.round(b, 11)+0.; w, i0, no = np.unique(key, axis=0, return_index=True, return_inverse=True); no = no.ravel(); n0 = len(w); X = np.concatenate([b[i0]]+[b+x*u for x in d[1:]])
    i, j = [z.ravel() for z in np.meshgrid(np.arange(m-1), np.arange(n), indexing='ij')]; N = lambda i, j: np.where(i == 0, no[j % n], n0+(i-1)*n+j % n); p, q, r, s = N(i, j), N(i+1, j), N(i+1, j+1), N(i, j+1); one = p == s; c = (i+j) % 2 == 1; A = ~one & c; B = ~one & ~c
    T = np.concatenate([np.stack([p, q, r], 1)[one | A], np.stack([p, r, s], 1)[A], np.stack([p, q, s], 1)[B], np.stack([q, r, s], 1)[B]])
    if not filled: return Grid(X, T)
    ring = no[np.r_[True, no[1:] != no[:-1]]]; ring = ring[:-1] if ring[0] == ring[-1] else ring; X, T2 = inside(X, ring, d[1], filled)
    return Grid(X, np.concatenate([T, T2]), np.r_[np.zeros(len(T), int), np.ones(len(T2), int)])
