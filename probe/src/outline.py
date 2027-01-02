"""outline.py: a skin is a closed list of pieces, turned left (inside on the left): rows (ax, ay, bx, by, v, corner): from a to b, v = half the angle the piece turns through (0: straight), corner = 1 if the direction jumps at a.
A full circle is two half arcs. Nothing here asks what kind of body it is. All about the body's own middle."""
import numpy as np
def rows(P): return np.array(P, float).reshape(-1, 6)
def mark(S, tol=1e-6):                                          # where the direction jumps
    S = S.copy(); n = len(S); t = lambda s, e: (lambda a: np.array([np.cos(a), np.sin(a)]))(np.arctan2(s[3]-s[1], s[2]-s[0])+e*s[4])
    for i in range(n): u, w = t(S[i-1], 1), t(S[i], -1); S[i, 5] = float(abs(u[0]*w[1]-u[1]*w[0]) > tol or u@w < 0)
    return S
def geom(s):                                                     # middle of the chord, half chord, along, outward, radius (inf), centre
    a, b = s[:2], s[2:4]; d = b-a; h = np.hypot(*d)/2; T = d/(2*h); N = np.array([T[1], -T[0]]); m = (a+b)/2; R = h/np.sin(s[4]) if s[4] else np.inf; return m, h, T, N, R, (m-N*R*np.cos(s[4]) if s[4] else None)
def at(s, u):                                                    # points at shares u of the piece, and the outward directions there
    u = np.asarray(u, float); m, h, T, N, R, c = geom(s)
    if not s[4]: return s[:2]+u[:, None]*(s[2:4]-s[:2]), np.tile(N, (len(u), 1))
    a = np.arctan2(N[1], N[0])+(2*u-1)*s[4]; n = np.stack([np.cos(a), np.sin(a)], 1); X = c+R*n; X[u == 0] = s[:2]; X[u == 1] = s[2:4]; return X, n
def length(s): m, h, T, N, R, c = geom(s); return 2*h if not s[4] else 2*R*s[4]
def moments(S, k=40):                                            # area, middle, second moment about the middle (Green; Gauss along every piece)
    x, w = np.polynomial.legendre.leggauss(k); u, w = (x+1)/2, w/2; A = 0; C = np.zeros(2); J = 0
    for s in S: X, n = at(s, u); q = w*length(s); r = (X*n).sum(1); A += (q*r).sum()/2; C += (q*r)@X/3; J += (q*r*(X**2).sum(1)).sum()/4
    C /= A; return A, C, J-A*(C@C)
def centred(P): S = rows(P); A, C, J = moments(S); S[:, :2] -= C; S[:, 2:4] -= C; return mark(S)
def circle(R): return rows([[R, 0, -R, 0, np.pi/2, 0], [-R, 0, R, 0, np.pi/2, 0]])
def poly(P, c=1): P = np.asarray(P, float); return rows([[*P[i], *P[(i+1) % len(P)], 0, c] for i in range(len(P))])
def shape(b):
    """a body of a scene file -> its pieces"""
    if 'R' in b: return circle(b['R'])
    if 'box' in b: w, h = b['box']; return poly(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*np.array([w, h])/2)
    k = b['shape']; p = np.pi
    if k == 'half': R = b['r']; return centred([[R, 0, -R, 0, p/2, 0], [-R, 0, R, 0, 0, 0]])                                     # flat side down
    if k == 'bullet': r, l = b['r'], b['l']; return centred([[-l, -r, 0, -r, 0, 0], [0, -r, 0, r, p/2, 0], [0, r, -l, r, 0, 0], [-l, r, -l, -r, 0, 0]])   # round front to the right, sharp tail
    if k == 'rbox':                                              # corners rounded by r
        w, h = np.array(b['wh'])/2; r = b['r']; x, y = w-r, h-r; return centred([[-x, -h, x, -h, 0, 0], [x, -h, w, -y, p/4, 0], [w, -y, w, y, 0, 0], [w, y, x, h, p/4, 0], [x, h, -x, h, 0, 0], [-x, h, -w, y, p/4, 0], [-w, y, -w, -y, 0, 0], [-w, -y, -x, -h, p/4, 0]])
    if k == 'slice': w = b['w']/2; R = b['r']; e = lambda a: [R*np.cos(a), R*np.sin(a)]; return centred([[0, 0, *e(p/2-w), 0, 0], [*e(p/2-w), *e(p/2+w), w, 0], [*e(p/2+w), 0, 0, 0, 0]])  # tip down
    if k == 'rows': return mark(rows(b['rows']))
    raise ValueError(k)
def dist(S, X):
    """plain distance to the skin (negative inside) and its slope, for points X"""
    X = np.atleast_2d(np.asarray(X, float)); d = np.full(len(X), np.inf); g = np.zeros_like(X); near = np.full(len(X), np.inf)
    for s in S:
        m, h, T, N, R, c = geom(s); r = X-s[:2]; l = np.hypot(*r.T); k = l < near; near[k] = l[k]; d[k] = l[k]; g[k] = r[k]/np.maximum(l[k], 1e-300)[:, None]    # the piece's first end
        if not s[4]: x = r@T; z = r@N; ok = (x >= 0) & (x <= 2*h); e = abs(z); n = np.tile(N, (len(X), 1))
        else: q = X-c; l = np.hypot(*q.T); n = q/np.maximum(l, 1e-300)[:, None]; a = np.arctan2(q@T, q@N); ok = abs(a) <= abs(s[4])+1e-14; z = (l-abs(R))*np.sign(s[4]); n = n*np.sign(s[4]); e = abs(z)
        k = ok & (e <= near*(1+1e-14)); near[k] = e[k]; d[k] = z[k]; g[k] = n[k]
    i = inside(S, X); d = np.where(i, -abs(d), abs(d)); return d, g
def inside(S, X):
    X = np.atleast_2d(X); A = S[:, :2]; B = S[:, 2:4]; n = np.zeros(len(X), int)
    for a, b in zip(A, B): c = (a[1] > X[:, 1]) != (b[1] > X[:, 1]); xx = a[0]+(X[:, 1]-a[1])/(b[1]-a[1] if b[1] != a[1] else 1.)*(b[0]-a[0]); n += c & (X[:, 0] < xx)
    o = n % 2 == 1
    for s in S:
        if s[4]: m, h, T, N, R, c = geom(s); cap = (np.hypot(*(X-c).T) < abs(R)) & (((X-m)@N)*np.sign(s[4]) > 0); o = np.where(cap, s[4] > 0, o)
    return o
def moved(S, q): c, z = np.cos(q[2]), np.sin(q[2]); A = np.array([[c, -z], [z, c]]); S = S.copy(); S[:, :2] = S[:, :2]@A.T+q[:2]; S[:, 2:4] = S[:, 2:4]@A.T+q[:2]; return S
def wall(S, W, H):                                               # distances to the four walls, exact
    o = [S[:, 0].min(), W-S[:, 0].max(), S[:, 1].min(), H-S[:, 1].max()]
    for s in S:
        if s[4] > 0:
            m, h, T, N, R, c = geom(s)
            for k, (e, v) in enumerate((((-1, 0), c[0]-R), ((1, 0), W-c[0]-R), ((0, -1), c[1]-R), ((0, 1), H-c[1]-R))):
                if abs(np.arctan2(np.dot(e, T), np.dot(e, N))) <= s[4]: o[k] = min(o[k], v)
    return o
def between(S, Q):
    """least distance of two skins; negative: they cross"""
    d = min(dist(Q, S[:, :2])[0].min(), dist(S, Q[:, :2])[0].min())
    for A, B in ((S, Q), (Q, S)):
        for s in A:
            if s[4] <= 0: continue
            m, h, T, N, R, c = geom(s); e, g = dist(B, c[None]); g = g[0]
            if e[0] > 0 and abs(np.arctan2(-g@T, -g@N)) <= s[4]: d = min(d, e[0]-R)
            elif e[0] <= 0: d = min(d, e[0])
    return d
def width(S):                                                    # the least width over all directions
    X = np.concatenate([at(s, np.linspace(0, 1, 33))[0] for s in S]); a = np.linspace(0, np.pi, 721); return np.ptp(X@np.stack([np.cos(a), np.sin(a)]), 0).min()
def columns(S, n, sc, g, smax, na=30., half=0):
    """feet and directions of the grid's columns: along every piece by one size law; at a corner a fan of rays at most na degrees apart"""
    C = S[S[:, 5] > 0, :2]; b, u = [], []; arcs = [s for s in S if s[4]]
    for i, s in enumerate(S):
        if s[5]:
            n0 = at(S[i-1], [1.])[1][0]; n1 = at(s, [0.])[1][0]; w = np.arctan2(n0[0]*n1[1]-n0[1]*n1[0], n0@n1); k = max(int(np.ceil(np.degrees(w)/na-1e-9)), 1); a = np.arctan2(n0[1], n0[0])+w*np.arange(k)/k
            for z in a: b.append(s[:2]); u.append([np.cos(z), np.sin(z)])
        t = np.linspace(0, 1, 8001); t = (1-np.cos(np.pi*t))/2; X = at(s, t)[0]; z = np.full(len(t), float(smax))
        for c in C: z = np.minimum(z, sc+g*np.hypot(*(X-c).T))
        for a in arcs: m, h, T, N, R, c = geom(a); q = X-c; on = abs(np.arctan2(q@T, q@N)) <= abs(a[4])+1e-9; e = np.where(on, abs(np.hypot(*q.T)-abs(R)), np.minimum(np.hypot(*(X-a[:2]).T), np.hypot(*(X-a[2:4]).T))); z = np.minimum(z, 2*np.pi*abs(R)/n/.88+g*e)
        if half and not s[4]:                                     # so many cells from each end to the middle, one factor: the first is sc at a sharp joint, the neighbour's cell at a smooth one
            import grid as gr; h = length(s)/2; nx = S[(i+1) % len(S)]; e = [sc if c else min(2*np.pi*abs(geom(p)[4])/n, h) if p[4] else h/half for c, p in ((s[5], S[i-1]), (nx[5], nx))]; A, B = (gr.even(x, half, h) for x in e); x = np.concatenate([A, 2*h-B[-2:0:-1]])/(2*h); X, N = at(s, x); b += list(X); u += list(N); continue
        f = .88*z; l = length(s)*t; I = np.concatenate([[0], np.cumsum((1/f[1:]+1/f[:-1])/2*np.diff(l))]); k = max(int(np.ceil(I[-1]-1e-6)), 1); x = np.interp(np.arange(k)*I[-1]/k, I, t); x[0] = 0; X, N = at(s, x); b += list(X); u += list(N)
    return np.array(b), np.array(u, float)
