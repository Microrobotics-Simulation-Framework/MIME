"""grid.py: the one table (R2: cubics on triangles split in three) and the makers of grids (R4 to R6). Grids are data: corners and triangles.
Amounts at a corner: value, slope x, slope y; at a side: slope across it at its middle (its direction: from the lower corner number to the higher, turned left)."""
import numpy as np
from scipy.spatial import Delaunay

# ten cubics on a small triangle (a, b, z), by powers of its three shares
POW = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3], [2, 1, 0], [1, 2, 0], [0, 2, 1], [0, 1, 2], [1, 0, 2], [2, 0, 1], [1, 1, 1]])
SIDES = np.array([[0, 1], [1, 2], [2, 0]])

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
    def table(s, X=None): X = s.X if X is None else X; return table(X[s.T], s.across(X)[s.TE])
    def small(s, X=None): X = s.X if X is None else X; P = X[s.T]; Z = P.mean(1); return np.stack([np.stack([P[:, i], P[:, j], Z], 1) for i, j in SIDES], 1).reshape(-1, 3, 2)
    def amounts(s, v, g, X=None): return np.concatenate([np.concatenate([v[:, None], g], 1).ravel(), (s.across(s.X if X is None else X)*(g[s.E[:, 0]]+g[s.E[:, 1]])/2).sum(1)])
    def angles(s): P = s.X[s.T]; o = []; [o.append(np.degrees(np.arccos(np.clip(((P[:, j]-P[:, i])*(P[:, k]-P[:, i])).sum(1)/np.hypot(*(P[:, j]-P[:, i]).T)/np.hypot(*(P[:, k]-P[:, i]).T), -1, 1)))) for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))]; return np.min(o)

h3 = lambda t: t*t*(3-2*t)
def fade(g, d, gd, L, B):
    """R11: value and slopes of 1 - h((d - (L - B)) / B) at the corners; nought at the rim by decree. d, gd: plain distance to the skin and its slope."""
    t = np.clip((d-(L-B))/B, 0, 1); v = 1-h3(t); v[t >= 1-1e-12] = 0; return g.amounts(v, -(6*t*(1-t)/B)[:, None]*gd)

def even(s, m, L):                                               # m cells from 0 to L, the first s, each next one thicker by one factor
    if s*m >= L: return np.linspace(0, L, m+1)
    a, b = 1.+1e-9, 50.
    for _ in range(200): c = (a+b)/2; a, b = (c, b) if s*(c**m-1)/(c-1) < L else (a, c)
    return np.append(s*(a**np.arange(m)-1)/(a-1), L)
def layers(first, g, cap, L, even=None):
    x = [0.]; c = first
    while x[-1] < L-1e-12 and (even is None or c < even): x.append(x[-1]+c); c = min(c*(1+g), cap)
    if even is None: n = len(x)-1; r = L-x[-2]; q = x[-1]-x[-2]; x[-1] = L; (r < .5*q and n > 1) and x.pop(-2)
    return np.array(x)

def lattice(nx, ny): # cells cut in two, the cut's direction like a chessboard
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij'); i, j = i.ravel(), j.ravel(); a, b, c, d = (i*(ny+1)+j, (i+1)*(ny+1)+j, (i+1)*(ny+1)+j+1, i*(ny+1)+j+1); k = (i+j) % 2 == 0
    return np.concatenate([np.stack([a[k], b[k], c[k]], 1), np.stack([a[k], c[k], d[k]], 1), np.stack([a[~k], b[~k], d[~k]], 1), np.stack([b[~k], c[~k], d[~k]], 1)])

def room(W, Hh, H, sw, g):
    def line(A): e = layers(sw, g, 9e9, A/2, H); m = A-2*e[-1]; n = max(int(round(m/H)), 1); return np.concatenate([e[:-1], e[-1]+m*np.arange(n)/n, (A-e)[::-1]])
    x, y = line(W), line(Hh); X = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2); return Grid(X, lattice(len(x)-1, len(y)-1))

def rings(R, n, sn, g, smax, L):
    """round body: rings of straight cells, corners on circles; the skin's corners on the true skin."""
    d = layers(sn, g, smax, L); a = 2*np.pi*np.arange(n)/n; X = np.concatenate([(R+z)*np.stack([np.cos(a), np.sin(a)], 1) for z in d]); T = lattice(n, len(d)-1); m = len(d)
    k = lambda v: (v//m) % n+n*(v % m); return Grid(X, k(T))

def columns(b, u, d):
    """corners b + d u (feet b, directions u, turned left); columns that start at one foot share it: their first cell is one triangle"""
    n, m = len(b), len(d); key = np.round(b, 11)+0.; w, i0, no = np.unique(key, axis=0, return_index=True, return_inverse=True); no = no.ravel(); n0 = len(w); X = np.concatenate([b[i0]]+[b+x*u for x in d[1:]])
    i, j = [z.ravel() for z in np.meshgrid(np.arange(m-1), np.arange(n), indexing='ij')]; N = lambda i, j: np.where(i == 0, no[j % n], n0+(i-1)*n+j % n); p, q, r, s = N(i, j), N(i+1, j), N(i+1, j+1), N(i, j+1); one = p == s; c = (i+j) % 2 == 1; A = ~one & c; B = ~one & ~c
    return Grid(X, np.concatenate([np.stack([p, q, r], 1)[one | A], np.stack([p, r, s], 1)[A], np.stack([p, q, s], 1)[B], np.stack([q, r, s], 1)[B]]))

def _side(p, q, size):                                       # corners along a straight side, spaced by the size law
    L = np.hypot(*(q-p)); s = np.linspace(0, L, 4001); f = 1/size(p+(q-p)*s[:, None]/L); c = np.concatenate([[0], np.cumsum((f[1:]+f[:-1])/2*np.diff(s))]); n = max(int(np.ceil(c[-1]-1e-9)), 1); return p+(q-p)*(np.interp(np.arange(n+1)*c[-1]/n, c, s)/L)[:, None]

def box(w, h, sc, g, smax, L, inside=False):
    """the best of a few tries by its least angle (more when none reaches 20 degrees); under 20 degrees stops the run."""
    best = None
    first = (.6, .66, .54, .72, .5, .63, .57, .69)
    for i, k in enumerate(first+tuple(.48+.013*i for i in range(60))):
        if i > 7 and best[0] >= 20: break                                   # more tries, a little finer, only where the first eight don't reach 20 degrees
        q = 1. if i < 8 else 1-.02*(i%6); G = _box(w, h, sc*q, g, smax*q, L, inside, k if i < 8 else .48+(k-.48)%.3); a = G.angles()
        if best is None or a > best[0]: best = (a, G)
        if a > 24: break
    if best[0] < 20: raise RuntimeError('grid: least angle %.1f under 20 degrees' % best[0])
    return best[1]

def _box(w, h, sc, g, smax, L, inside, k0):
    """straight grid round a box, a quarter made and mirrored. The size law min(smax, sc + g x distance to the corner) bounds the sides (their mean is .88 of it). Relaxed corners (springs), then Delaunay."""
    c = np.array([w/2, h/2]); size = lambda X: .88*np.minimum(smax, sc+g*np.hypot(*(X-c).T)); f_in = lambda X: (X[:, 0] < c[0]) & (X[:, 1] < c[1]); d_out = lambda X: np.hypot(*np.maximum(X-c, 0).T)
    na = max(int(np.ceil(np.pi/2*L/smax/.88)), 2); a = np.linspace(0, np.pi/2, na+1); arc = c+L*np.stack([np.cos(a), np.sin(a)], 1)
    O = np.zeros(2); S = [_side(np.array([w/2, 0]), c, size), _side(c, np.array([0, h/2]), size), _side(np.array([w/2, 0]), np.array([w/2+L, 0]), size), _side(np.array([0, h/2]), np.array([0, h/2+L]), size), _side(np.array([w/2+L, 0]), arc[0], size), arc, _side(arc[-1], np.array([0, h/2+L]), size)]
    if inside: S += [_side(O, np.array([w/2, 0]), size), _side(O, np.array([0, h/2]), size)]
    F = np.concatenate(S); F = F[np.unique(np.round(F, 9), axis=0, return_index=True)[1]]; nf = len(F)
    near = lambda X, k=k0-.05: np.array([np.min(np.hypot(*(F-x).T)) for x in X]) > k*size(X)
    dom = lambda X: (X[:, 0] > 0) & (X[:, 1] > 0) & (d_out(X) < L) & (inside | ~f_in(X))
    P = []; s = .88*smax                     # hexagon points at halving sizes, kept by the size law
    lev = 0; lo, hi = np.zeros(2), c+L
    while s > .44*sc:
        x = np.arange(lo[0]-s, hi[0]+s, s); y = np.arange(lo[1]-s, hi[1]+s, s*np.sqrt(3)/2); X = np.stack(np.meshgrid(x, y, indexing='ij'), -1); X[:, 1::2, 0] += s/2; X = X.reshape(-1, 2); X = X[dom(X)]; z = size(X)
        X = X[(z <= s*1.0001) & (z > s/1.25)] if lev else X[z > s/1.25]; P.append(X); s /= 1.25; lev += 1; r = (s*1.25/.88-sc)/g+3*s; lo, hi = np.maximum(c-r, 0), np.minimum(c+r, c+L)
    P = np.concatenate(P); P = P[near(P)]
    keep = []; z = size(P); order = np.argsort(z); Q = np.zeros((0, 2))
    for i in order:                                                      # no two closer than .6 of the size asked
        if len(Q) == 0 or np.min(np.hypot(*(Q-P[i]).T)) > k0*z[i]: Q = np.vstack([Q, P[i]])
    X = np.concatenate([F, Q])
    def tri(X):
        T = Delaunay(X).simplices; m = X[T].mean(1); T = T[(d_out(m) < L) & (inside | ~f_in(m)) & (m > 0).all(1)]; p = X[T]; a = abs((p[:, 1, 0]-p[:, 0, 0])*(p[:, 2, 1]-p[:, 0, 1])-(p[:, 1, 1]-p[:, 0, 1])*(p[:, 2, 0]-p[:, 0, 0])); return T[a > 1e-9*size(p.mean(1))**2]
    for it in range(160):
        T = tri(X) if it % 4 == 0 else T; e = np.unique(np.sort(T[:, SIDES].reshape(-1, 2), 1), axis=0); d = X[e[:, 0]]-X[e[:, 1]]; l = np.hypot(*d.T); m = size((X[e[:, 0]]+X[e[:, 1]])/2); l0 = m*1.12
        fo = np.maximum(l0-l, 0)/l; D = np.zeros_like(X); np.add.at(D, e[:, 0], fo[:, None]*d); np.add.at(D, e[:, 1], -fo[:, None]*d); D[:nf] = 0; X2 = X+.2*D; bad = ~dom(X2); bad[:nf] = False; X2[bad] = X[bad]; X = X2
        if it in (60, 100, 130):                                         # drop crowded free corners
            k = np.ones(len(X), bool); q = l < .62*m; k[np.unique(np.where(e[q][:, 1] >= nf, e[q][:, 1], e[q][:, 0])[e[q].max(1) >= nf])] = False; k[:nf] = True; X = X[k]; T = tri(X)
            e = np.unique(np.sort(T[:, SIDES].reshape(-1, 2), 1), axis=0)
    T = tri(X); tag = f_in(X[T].mean(1)).astype(int)
    Y = [X*np.array(m) for m in ((1, 1), (-1, 1), (-1, -1), (1, -1))]; A = np.concatenate(Y); TT = np.concatenate([T+i*len(X) for i in range(4)]); u, idx, inv = np.unique(np.round(A, 10)+0., axis=0, return_index=True, return_inverse=True)
    G = Grid(A[idx], inv.ravel()[TT], np.tile(tag, 4)); return G
