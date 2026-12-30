"""Two grids over each other in the plane: exact cut points, function tables, inf-sup constant of the velocity-pressure pair.
Room: square cells on [-W,W]^2. Body grid: polar ring round a disc, or a straight lattice round a sharp box, moved and turned."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
W = 2.5

def gl(n):
    x, w = np.polynomial.legendre.leggauss(n); return .5*(x+1), .5*w

def q2(t):
    """quadratics in Bernstein's form: the same space as the usual nodes, but functions cut to a thin strip stay independent"""
    return (np.stack([(1-t)**2, 2*t*(1-t), t*t], -1), np.stack([2*t-2, 2-4*t, 2*t], -1))

def coefs(G):
    """coefficients from values at the nodes (vertices and middles), both directions"""
    for _ in (0, 1): G = G.copy(); G[1::2] = 2*G[1::2]-.5*(G[:-1:2]+G[2::2]); G = G.T
    return G

class Grid:
    """tensor grid of quadratic functions; lines in its own coordinates; J gives d(own)/d(space) at points"""
    def __init__(s, gx, gy, per=False):
        s.gx, s.gy, s.per = gx, gy, per; s.nx, s.ny = len(gx)-1, len(gy)-1
        s.mx = 2*s.nx if per else 2*s.nx+1; s.my = 2*s.ny+1; s.n = s.mx*s.my
        s.X = np.stack([gx[:-1], .5*(gx[:-1]+gx[1:])], 1).ravel(); s.X = s.X if per else np.append(s.X, gx[-1])
        s.Y = np.append(np.stack([gy[:-1], .5*(gy[:-1]+gy[1:])], 1).ravel(), gy[-1])
    def cell(s, p, q):
        return (np.clip(np.searchsorted(s.gx, p, 'right')-1, 0, s.nx-1), np.clip(np.searchsorted(s.gy, q, 'right')-1, 0, s.ny-1))
    def table(s, p, q, J, i, j, on):
        """value and space slopes as sparse (points, nodes); rows with on=False are empty"""
        hx = s.gx[i+1]-s.gx[i]; hy = s.gy[j+1]-s.gy[j]
        a, da = q2((p-s.gx[i])/hx); b, db = q2((q-s.gy[j])/hy); da = da/hx[:, None]; db = db/hy[:, None]
        ix = (2*i[:, None]+np.arange(3)) % s.mx if s.per else 2*i[:, None]+np.arange(3)
        iy = 2*j[:, None]+np.arange(3)
        col = (ix[:, :, None]*s.my+iy[:, None, :]).reshape(len(p), 9)
        v = (a[:, :, None]*b[:, None, :]).reshape(-1, 9); dp = (da[:, :, None]*b[:, None, :]).reshape(-1, 9)
        dq = (a[:, :, None]*db[:, None, :]).reshape(-1, 9)
        gx = dp*J[0][:, None]+dq*J[2][:, None]; gy = dp*J[1][:, None]+dq*J[3][:, None]
        r = np.repeat(np.arange(len(p))[:, None], 9, 1)[on].ravel(); c = col[on].ravel()
        f = lambda z: sp.csr_matrix((z[on].ravel(), (r, c)), shape=(len(p), s.n))
        return f(v), f(gx), f(gy)

def bilin(g, p, q, i, j, use):
    """continuous bilinear functions of the grid g at points of its cells (i, j); rows with use=False are empty"""
    a = (p-g.gx[i])/(g.gx[i+1]-g.gx[i]); b = (q-g.gy[j])/(g.gy[j+1]-g.gy[j]); mx = g.nx if g.per else g.nx+1; my = g.ny+1
    v = np.stack([(1-a)*(1-b), (1-a)*b, a*(1-b), a*b], 1); i1 = (i+1) % mx if g.per else i+1
    c = np.stack([i*my+j, i*my+j+1, i1*my+j, i1*my+j+1], 1); r = np.repeat(np.arange(len(p))[:, None], 4, 1)
    return sp.csr_matrix((v[use].ravel(), (r[use].ravel(), c[use].ravel())), shape=(len(p), mx*my))

def live(P, w):
    return P[:, np.asarray(P.multiply(P).T @ w) > 1e-22]

def smooth(t):
    t = np.clip(t, 0, 1); return t*t*(3-2*t), 6*t*(1-t)

# ---------------------------------------------------------------- pieces
def clip(P, a, b, c):
    """part of convex polygon P with a x + b y <= c"""
    d = P[:, 0]*a+P[:, 1]*b-c; out = []
    for k in range(len(P)):
        m = (k+1) % len(P)
        if d[k] <= 0: out.append(P[k])
        if (d[k] < 0 < d[m]) or (d[m] < 0 < d[k]): out.append(P[k]+(P[m]-P[k])*d[k]/(d[k]-d[m]))
    return np.array(out) if len(out) > 2 else None

def polypts(P, n):
    """collapsed Gauss points on a fan of triangles"""
    u, wu = gl(n); U, V = np.meshgrid(u, u, indexing='ij'); w0 = np.outer(wu*u, wu).ravel(); U = U.ravel(); V = V.ravel()
    X, Wt = [], []
    for k in range(1, len(P)-1):
        e1, e2 = P[k]-P[0], P[k+1]-P[0]; det = e1[0]*e2[1]-e1[1]*e2[0]
        if det <= 0: continue
        X.append(P[0]+np.outer(U*(1-V), e1)+np.outer(U*V, e2)); Wt.append(w0*det)
    return (np.concatenate(X), np.concatenate(Wt)) if X else (np.zeros((0, 2)), np.zeros(0))

def rect(x0, x1, y0, y1): return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)

class Disc:
    kind = 'disc'; R = 1.
    def __init__(s, H, nl, pose, dep_band, inner=(), nt=None):               # inner: extra radial lines in the first cell, in cells
        s.D = nl*H; s.pose = pose; s.H = H; s.band = dep_band*H
        s.nt = nt or int(round(2*np.pi*(s.R+s.D/2)/H))
        s.g = Grid(np.linspace(0, 2*np.pi, s.nt+1), s.R+H*np.sort(np.append(np.arange(nl+1), inner)), per=True)
    def own(s, x, y):
        dx, dy = x-s.pose[0], y-s.pose[1]; r = np.hypot(dx, dy); th = np.mod(np.arctan2(dy, dx)-s.pose[2], 2*np.pi)
        J = (-dy/r**2, dx/r**2, dx/r, dy/r); return th, r, J          # d(th,r)/d(x,y)
    def chi(s, x, y):
        dx, dy = x-s.pose[0], y-s.pose[1]; r = np.hypot(dx, dy)
        c, dc = smooth((r-(s.R+s.D-s.band))/s.band); return c, dc/s.band*dx/r, dc/s.band*dy/r
    def dist(s, x, y): return np.hypot(x-s.pose[0], y-s.pose[1])-s.R
    def fixed(s):                                                     # nodes on the surface, nodes on the rim
        k = np.arange(s.g.n) % s.g.my; return k == 0, k == s.g.my-1
    def points(s, gr, n):
        x0, y0, th0 = s.pose; rim = s.R+s.D; L = gr.gx; radii = s.g.gy; P, T, V = [], [], []
        crit = [np.mod(s.g.gx+th0, 2*np.pi)]
        for r in radii:
            for (o, f) in ((x0, 0), (y0, 1)):
                c = (L-o)/r; c = c[abs(c) < 1]; a = np.arccos(c)
                crit += [a, -a] if f == 0 else [np.pi/2-a, np.pi/2+a]
        VX, VY = np.meshgrid(L-x0, L-y0); rr = np.hypot(VX, VY); k = (rr > s.R) & (rr < rim)
        crit.append(np.arctan2(VY[k], VX[k])); crit.append(np.arange(4)*np.pi/2)
        c = np.unique(np.mod(np.concatenate(crit), 2*np.pi)); c = np.append(c, c[0]+2*np.pi)
        g, w = gl(n)
        for a, b in zip(c[:-1], c[1:]):
            if b-a < 1e-13: continue
            t = a+(b-a)*g; ct, st = np.cos(t), np.sin(t)
            with np.errstate(divide='ignore'):
                B = np.concatenate([np.repeat(radii[:, None], n, 1), (L-x0)[:, None]/ct, (L-y0)[:, None]/st])
            mid = B[:, n//2]; B = B[(mid > s.R-1e-14) & (mid < rim+1e-14)]; B = np.sort(np.clip(B, s.R, rim), 0)
            lo, hi = B[:-1], B[1:]; h = hi-lo; keep = h.max(1) > 1e-14; lo, h = lo[keep], h[keep]
            r = lo[:, :, None]+h[:, :, None]*g; ww = (b-a)*w[None, :, None]*h[:, :, None]*w*r
            P.append((x0+r*ct[None, :, None]).ravel()); T.append((y0+r*st[None, :, None]).ravel()); V.append(ww.ravel())
        ins = (np.concatenate(P), np.concatenate(T), np.concatenate(V))
        # outside the rim: slices in the room's cells
        P, T, V = [], [], []; G = gl(6)
        for i in range(gr.nx):
            for j in range(gr.ny):
                X = L[i:i+2]-x0; Y = L[j:j+2]-y0
                far = np.hypot(*[np.abs(z).max() for z in (X, Y)]); near = np.hypot(*[0 if z[0]*z[1] < 0 else np.abs(z).min() for z in (X, Y)])
                if far <= rim: continue
                sw = abs(Y.mean()) < abs(X.mean()); A, C = (Y, X) if sw else (X, Y)     # slice over A, C runs away from the disc
                sg = 1 if C.mean() > 0 else -1; C = np.sort(sg*C); br = list(A)
                if near < rim:
                    for z in C:
                        if 0 < z < rim: q = np.sqrt(rim**2-z*z); br += [q, -q]
                    br += [z for z in (rim, -rim)]
                br = np.unique([z for z in br if A[0] <= z <= A[1]]); m = 6 if near >= rim else n
                gg, wg = gl(m)
                for a, b in zip(br[:-1], br[1:]):
                    t = a+(b-a)*gg; lo = np.full(m, C[0])
                    if near < rim: lo = np.clip(np.sqrt(np.maximum(rim**2-t*t, 0)), C[0], C[1])
                    h = C[1]-lo
                    if h.max() < 1e-14: continue
                    c = sg*(lo[:, None]+h[:, None]*gg); tt = np.repeat(t[:, None], m, 1); ww = (b-a)*wg[:, None]*h[:, None]*wg
                    xx, yy = (c, tt) if sw else (tt, c); P.append(xx.ravel()+x0); T.append(yy.ravel()+y0); V.append(ww.ravel())
        return ins, (np.concatenate(P), np.concatenate(T), np.concatenate(V))

class Box:
    kind = 'box'; a, b = .75, .5
    def __init__(s, H, nl, pose, dep_band, inner=(), nt=None):               # inner: extra lines on both sides of every face, in cells
        s.D = nl*H; s.pose = pose; s.H = H; s.band = dep_band*H; s.c, s.sn = np.cos(pose[2]), np.sin(pose[2])
        na, nb = int(round(2*s.a/H)), int(round(2*s.b/H))
        f = lambda a, m: np.sort(np.concatenate([-a-s.D+2*(a+s.D)*np.arange(m+2*nl+1)/(m+2*nl)]+[[e*(a+c*z*H) for e in (-1, 1) for c in (-1, 1)] for z in inner]))
        s.g = Grid(f(s.a, na), f(s.b, nb))
    def own(s, x, y):
        dx, dy = x-s.pose[0], y-s.pose[1]; o = np.ones_like(x)
        return s.c*dx+s.sn*dy, -s.sn*dx+s.c*dy, (s.c*o, s.sn*o, -s.sn*o, s.c*o)
    def space(s, p, q): return s.pose[0]+s.c*p-s.sn*q, s.pose[1]+s.sn*p+s.c*q
    def chi(s, x, y):
        p, q, J = s.own(x, y); e = s.D-s.band
        c1, d1 = smooth((abs(p)-s.a-e)/s.band); c2, d2 = smooth((abs(q)-s.b-e)/s.band)
        dp = d1*np.sign(p)/s.band*(1-c2); dq = d2*np.sign(q)/s.band*(1-c1)
        return 1-(1-c1)*(1-c2), dp*J[0]+dq*J[2], dp*J[1]+dq*J[3]
    def dist(s, x, y):
        p, q, _ = s.own(x, y); return np.hypot(np.maximum(abs(p)-s.a, 0), np.maximum(abs(q)-s.b, 0))
    def fixed(s):
        X, Y = np.meshgrid(s.g.X, s.g.Y, indexing='ij'); t = 1e-9
        return ((abs(X) <= s.a+t) & (abs(Y) <= s.b+t)).ravel(), ((abs(X) >= s.a+s.D-t) | (abs(Y) >= s.b+s.D-t)).ravel()
    def quads(s):
        g = s.g
        for i in range(g.nx):
            for j in range(g.ny):
                if abs(g.gx[i]+g.gx[i+1])/2 < s.a and abs(g.gy[j]+g.gy[j+1])/2 < s.b: continue
                R = rect(g.gx[i], g.gx[i+1], g.gy[j], g.gy[j+1]); yield np.stack(s.space(R[:, 0], R[:, 1]), 1)
    def outer(s):
        A, B = s.a+s.D, s.b+s.D; p = np.array([-A, A, A, -A]); q = np.array([-B, -B, B, B]); return np.stack(s.space(p, q), 1)
    def points(s, gr, n): return polypoints(s, gr, n)

def polypoints(s, gr, n):
    """exact pieces: body cells (convex, counterclockwise) cut by the room's lines; room cells less the outer polygon"""
    L = gr.gx; H = L[1]-L[0]; X, V = [], []
    for P in s.quads():
        i0, j0 = np.floor((P.min(0)+W)/H).astype(int); i1, j1 = np.floor((P.max(0)+W)/H).astype(int)
        for k in range(max(i0, 0), min(i1, gr.nx-1)+1):
            A = clip(P, -1, 0, -L[k]); A = clip(A, 1, 0, L[k+1]) if A is not None else None
            if A is None: continue
            for l in range(max(j0, 0), min(j1, gr.ny-1)+1):
                B = clip(A, 0, -1, -L[l]); B = clip(B, 0, 1, L[l+1]) if B is not None else None
                if B is not None: q = polypts(B, n); X.append(q[0]); V.append(q[1])
    ins = np.concatenate(X); wi = np.concatenate(V); X, V = [], []; O = s.outer(); E = np.roll(O, -1, 0)-O
    hp = [(e[1], -e[0], e[1]*o[0]-e[0]*o[1]) for e, o in zip(E, O)]                  # inside: u x + v y <= z
    gg, wg = gl(4); GX, GY = np.meshgrid(gg, gg, indexing='ij'); W2 = np.outer(wg, wg).ravel()
    for i in range(gr.nx):
        for j in range(gr.ny):
            P = rect(L[i], L[i+1], L[j], L[j+1]); sd = np.array([P[:, 0]*u+P[:, 1]*v-z for u, v, z in hp])
            if (sd <= 0).all(): continue
            if (sd >= 0).all(1).any():
                X.append(np.stack([L[i]+H*GX.ravel(), L[j]+H*GY.ravel()], 1)); V.append(W2*H*H); continue
            rest = P                                                               # peel the outer half planes off
            for u, v, z in hp:
                out = clip(rest, -u, -v, -z)
                if out is not None: t = polypts(out, 6); X.append(t[0]); V.append(t[1])
                rest = clip(rest, u, v, z)
                if rest is None: break
    X = np.concatenate(X); return (ins[:, 0], ins[:, 1], wi), (X[:, 0], X[:, 1], np.concatenate(V))

class Tri:
    """a triangle with corners of 40, 60 and 80 degrees; its grid is (place along the outline, outline blown up from the centre):
    a continuous map whose slope jumps on the three rays through the corners"""
    kind = 'tri'; rc = .75
    a_ = np.deg2rad([0, 120, 280]); V0 = np.stack([np.cos(a_), np.sin(a_)], 1); V0 = V0-V0.mean(0)
    def __init__(s, H, nl, pose, dep_band, inner=(), nt=None):
        s.D = nl*H/s.rc; s.pose = pose; s.H = H; s.band = dep_band*H/s.rc; s.c, s.sn = np.cos(pose[2]), np.sin(pose[2])
        ln = np.linalg.norm(np.roll(s.V0, -1, 0)-s.V0, axis=1); m = np.ceil(ln*(1+s.D/2)/H).astype(int)
        gx = np.concatenate([k+np.sort(np.concatenate([np.arange(q)/q, [z/q for z in inner], [1-z/q for z in inner]])) for k, q in enumerate(m)]+[[3.]])
        s.g = Grid(gx, 1+H/s.rc*np.sort(np.append(np.arange(nl+1), inner)), per=True); s.Mi = [np.linalg.inv(np.stack([s.V0[k], s.V0[(k+1) % 3]], 1)) for k in range(3)]
    def own(s, x, y):
        dx, dy = x-s.pose[0], y-s.pose[1]; X = np.stack([s.c*dx+s.sn*dy, -s.sn*dx+s.c*dy]); q = np.zeros((3, 2)+X.shape[1:])
        for k in range(3): q[k] = np.tensordot(s.Mi[k], X, 1)
        k = np.argmax(q.min(1), 0); m = np.arange(len(k)); al, be = q[k, 0, m], q[k, 1, m]; r = np.maximum(al+be, 1e-12); M = np.array(s.Mi)[k]
        rx, ry = M[:, 0, 0]+M[:, 1, 0], M[:, 0, 1]+M[:, 1, 1]; tx, ty = (M[:, 1, 0]*r-be*rx)/r**2, (M[:, 1, 1]*r-be*ry)/r**2
        tr = lambda a, b: (a*s.c-b*s.sn, a*s.sn+b*s.c); (tx, ty), (rx, ry) = tr(tx, ty), tr(rx, ry)
        return k+be/r, r, (tx, ty, rx, ry)
    def space(s, t, r):
        k = np.minimum(np.floor(t).astype(int), 2); f = (t-k)[:, None]; P = r[:, None]*((1-f)*s.V0[k]+f*s.V0[(k+1) % 3])
        return s.pose[0]+s.c*P[:, 0]-s.sn*P[:, 1], s.pose[1]+s.sn*P[:, 0]+s.c*P[:, 1]
    def chi(s, x, y):
        t, r, J = s.own(x, y); c, d = smooth((r-(1+s.D-s.band))/s.band); return c, d/s.band*J[2], d/s.band*J[3]
    def dist(s, x, y): return s.own(np.atleast_1d(x).ravel(), np.atleast_1d(y).ravel())[1].reshape(np.shape(x))-1
    fixed = Disc.fixed
    def quads(s):
        g = s.g
        for i in range(g.nx):
            t = np.array([g.gx[i], g.gx[i+1]]); k = int(np.floor(g.gx[i]+1e-12)); f = t-k; E = (1-f)[:, None]*s.V0[k]+f[:, None]*s.V0[(k+1) % 3]
            for j in range(g.ny):
                P = np.array([g.gy[j]*E[0], g.gy[j+1]*E[0], g.gy[j+1]*E[1], g.gy[j]*E[1]])
                yield np.stack([s.pose[0]+s.c*P[:, 0]-s.sn*P[:, 1], s.pose[1]+s.sn*P[:, 0]+s.c*P[:, 1]], 1)
    def outer(s):
        P = (1+s.D)*s.V0; return np.stack([s.pose[0]+s.c*P[:, 0]-s.sn*P[:, 1], s.pose[1]+s.sn*P[:, 0]+s.c*P[:, 1]], 1)
    def points(s, gr, n): return polypoints(s, gr, n)

# ---------------------------------------------------------------- spaces
def scale(M, c): return sp.diags(c) @ M

def wholepoints(b, gr, m):
    g, w = gl(m); f = lambda L: ((L[:-1, None]+np.diff(L)[:, None]*g).ravel(), (np.diff(L)[:, None]*w).ravel())
    (p, wp), (q, wq), (X, wx) = f(b.g.gx), f(b.g.gy), f(gr.gx); P, Q = [z.ravel() for z in np.meshgrid(p, q, indexing='ij')]; wb = np.outer(wp, wq).ravel()
    if b.kind == 'disc': x, y = b.pose[0]+Q*np.cos(P+b.pose[2]), b.pose[1]+Q*np.sin(P+b.pose[2]); wb = wb*Q
    else: k = (abs(P) > b.a) | (abs(Q) > b.b); P, Q, wb = P[k], Q[k], wb[k]; x, y = b.space(P, Q)
    wb = wb*(1-b.chi(x, y)[0]); xr, yr = [z.ravel() for z in np.meshgrid(X, X, indexing='ij')]; wr = np.outer(wx, wx).ravel(); r = b.dist(xr, yr)
    if b.kind == 'disc': on = (r > 0) & (r < b.D); far = r >= b.D
    else: p, q, _ = b.own(xr, yr); inn = (abs(p) < b.a+b.D) & (abs(q) < b.b+b.D); on = inn & (r > 0); far = ~inn
    wr = wr*np.where(far, 1., np.where(on, b.chi(xr, yr)[0], 0.)); k = wr > 0
    return np.r_[x, xr[k]], np.r_[y, yr[k]], np.r_[wb, wr[k]], np.r_[np.ones(len(x), bool), on[k]]

class Scene:
    """tables at the points for the room (R) and the body's grid (L)"""
    def __init__(s, body, H, n=8, whole=0):                                 # whole = m: no cuts, m x m points in whole cells of each grid, shared by the fade
        m = int(round(2*W/H)); s.gr = Grid(-W+2*W*np.arange(m+1)/m, -W+2*W*np.arange(m+1)/m); s.b = body; s.H = H
        if whole: s.x, s.y, s.w, s.on = wholepoints(body, s.gr, whole)
        else:
            i, o = body.points(s.gr, n); s.x, s.y, s.w = [np.concatenate(z) for z in zip(i, o)]; s.on = np.arange(len(s.x)) < len(i[0])
        one = np.ones_like(s.x); zero = 0*one
        s.ci = s.gr.cell(s.x, s.y); s.TR = s.gr.table(s.x, s.y, (one, zero, zero, one), *s.ci, np.ones(len(s.x), bool))
        p, q, J = body.own(s.x, s.y); s.cb = body.g.cell(p, q); s.TL = body.g.table(p, q, J, *s.cb, s.on)
        s.pq = (p, q)
        c = body.chi(s.x, s.y); s.c = [np.where(s.on, z, d) for z, d in zip(c, (1., 0., 0.))]
        X, Y = np.meshgrid(s.gr.X, s.gr.Y, indexing='ij'); s.wall = ((abs(X) > W-1e-9) | (abs(Y) > W-1e-9)).ravel()
    def fade(s, T, up):
        c, cx, cy = s.c if up else (1-s.c[0], -s.c[1], -s.c[2])
        return scale(T[0], c), scale(T[1], c)+scale(T[0], cx), scale(T[2], c)+scale(T[0], cy)
    def room_on(s, doff):
        """cells and nodes of the room whose support lies deeper than doff (ADD); distance from cell corners and edge samples"""
        L = s.gr.gx; t = np.linspace(0, 1, 9); n = s.gr.nx; ok = np.ones((n, n), bool)
        for a in t:
            for b in t:
                if 0 < a < 1 and 0 < b < 1: continue
                X, Y = np.meshgrid(L[:-1]+a*s.H, L[:-1]+b*s.H, indexing='ij'); ok &= s.b.dist(X, Y) > doff
        nod = np.ones((2*n+1, 2*n+1), bool); bad = np.argwhere(~ok)
        for i, j in bad: nod[2*i:2*i+3, 2*j:2*j+3] = False
        return ok, nod.ravel()

def dpress(s, weight, cells, ncell, xy, keep=None):
    """linear functions a cell times a weight at the points, made orthonormal a cell (parts of a cell count as the cell)"""
    use = (weight > 0) if keep is None else keep
    id_ = np.where(use, cells, -1); ord_ = np.argsort(id_, kind='stable'); ids = id_[ord_]; st = np.searchsorted(ids, np.arange(ncell+1))
    R, C, V = [], [], []; nc = 0
    for k in range(ncell):
        r = ord_[st[k]:st[k+1]]
        if len(r) == 0: continue
        w = np.sqrt(s.w[r])*weight[r]; u = xy[r]; m = (w*w).sum()
        if m <= 1e-22: continue
        c = (w[:, None]**2*u).sum(0)/m; u = u-c; F = np.column_stack([np.ones(len(r)), u/np.maximum(abs(u).max(0), 1e-300)])
        Q, S, Vt = np.linalg.svd(w[:, None]*F, full_matrices=False)
        g = S > 1e-9*S[0]; val = (F @ Vt.T[:, g]/S[g])*weight[r][:, None]
        for z in range(g.sum()): R.append(r); C.append(np.full(len(r), nc)); V.append(val[:, z]); nc += 1
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(len(s.x), nc))

def build(s, form):
    """returns scalar velocity tables [val, dx, dy], pressure table(s) and a list of blocks (pressure table, velocity columns it tests)"""
    b = s.b; surf, rim = b.fixed(); nr = s.gr.n; one = np.ones_like(s.x); xy = np.column_stack([s.x, s.y])
    cr = s.ci[0]*s.gr.ny+s.ci[1]; ncr = s.gr.nx*s.gr.ny; cl = s.cb[0]*b.g.ny+s.cb[1]; ncl = b.g.nx*b.g.ny; inn = s.on
    kind, pr = form.split('-')
    if kind == 'FADE':
        R, L = s.fade(s.TR, True), s.fade(s.TL, False); keepL = ~surf; nodR = np.ones(nr, bool)
        roomlive = s.c[0] > 0
    elif kind == 'ADD':
        ok, nodR = s.room_on(s.H); R, L = s.TR, s.TL; keepL = ~(surf | rim); roomlive = ok.ravel()[cr]
    m2 = np.asarray(R[1].multiply(R[1]).T @ s.w+R[2].multiply(R[2]).T @ s.w); keepR = ~s.wall & nodR & (m2 > 1e-26)
    m2 = np.asarray(L[1].multiply(L[1]).T @ s.w+L[2].multiply(L[2]).T @ s.w); keepL = keepL & (m2 > 1e-26)
    T = [sp.hstack([r[:, keepR], l[:, keepL]]).tocsr() for r, l in zip(R, L)]; kR = keepR.sum()
    if pr == 'fade': P = [dpress(s, s.c[0], cr, ncr, xy), dpress(s, (1-s.c[0])*inn, cl, ncl, xy)]
    elif pr == 'sum': P = [dpress(s, one, cr, ncr, xy, roomlive), dpress(s, one, cl, ncl, xy, inn)]
    elif pr == 'own':
        if kind == 'FADE': e = b.dist(s.x, s.y); body = inn & (s.c[0] < .5) if b.kind == 'disc' else inn & (s.c[0] < .5)
        else: body = inn
        P = [dpress(s, one, cr, ncr, xy, ~body), dpress(s, one, cl, ncl, xy, body)]
    elif pr == 'each': P = [dpress(s, one, cr, ncr, xy, roomlive), dpress(s, one, cl, ncl, xy, inn)]
    elif pr in ('th', 'thf'):                                                       # continuous bilinear on each grid, faded (FADE) or whole cells (ADD)
        P = [bilin(s.gr, s.x, s.y, *s.ci, roomlive if pr == 'th' else s.c[0] > 0), bilin(b.g, *s.pq, *s.cb, inn)]
        if kind == 'FADE' or pr == 'thf': P = [scale(P[0], s.c[0]), scale(P[1], 1-s.c[0])]
        P = [live(p.tocsr(), s.w) for p in P]
    elif pr == 'equal':                                                    # planted fault: continuous quadratic pressure, faded like the velocity
        P = [s.fade(s.TR, True)[0], s.fade(s.TL, False)[0]]
        P = [p[:, np.asarray(p.multiply(p).T @ s.w) > 1e-22] for p in P]
    return T, P, kR

def infsup(s, T, P, kR=None, each=False, k=6, vec=False, eps=1e-11, kap=0.):
    w = sp.diags(s.w); A = (T[1].T @ w @ T[1]+T[2].T @ w @ T[2]+kap*(T[0].T @ w @ T[0])).tocsr(); d = 1/np.sqrt(A.diagonal()); Dg = sp.diags(d)
    A = Dg @ A @ Dg+1e-13*sp.eye(len(d)); n = len(d)
    Q = sp.hstack(P).tocsr(); M = (Q.T @ w @ Q).tocsr(); dq = sp.diags(1/np.sqrt(M.diagonal())); M = dq @ M @ dq; m = M.shape[0]
    Bx, By = [(dq @ Q.T @ w @ t @ Dg).tocsr() for t in T[1:]]
    if each:                                                               # each grid keeps volume with its own pressure: no cross terms
        mr = P[0].shape[1]; a = np.arange(m) < mr; c = np.arange(n) < kR
        f = lambda B: (sp.diags(a*1.) @ B @ sp.diags(c*1.)+sp.diags(~a*1.) @ B @ sp.diags(~c*1.)).tocsr()
        Bx, By = f(Bx), f(By); f = lambda G, z: sp.diags(z*1.) @ G @ sp.diags(z*1.)+sp.diags(~z*1.) @ G @ sp.diags(~z*1.); M = f(M, a)
        A = f(A, c)                                                        # norm: the two parts apart
    M = (M+eps*sp.eye(m)).tocsc(); sig = .02
    K = sp.bmat([[A, None, Bx.T], [None, A, By.T], [Bx, By, -(sig*M+eps*sp.eye(m))]]).tocsc()
    lu = sla.splu(K, permc_spec='COLAMD', diag_pivot_thresh=.1)
    def op(b): z = np.zeros(2*n+m); z[2*n:] = -b; q = lu.solve(z); q += lu.solve(z-K @ q); return q[2*n:]
    lam, V = sla.eigsh(M, k=k, M=M, sigma=-sig, which='LM', OPinv=sla.LinearOperator((m, m), matvec=op, dtype=float), v0=np.random.default_rng(0).standard_normal(m))
    o = np.argsort(lam); lam = lam[o]; b = np.sqrt(np.maximum(lam, 0))
    return (b, (Q @ (dq @ V[:, o]), 2*n, m)) if vec else (b, (2*n, m))

def single(H, equal=False, th=False, thin=None):
    """one grid alone on a square: the known pair; thin = d: the middle row of cells is d H thick; or a list: the lines across"""
    class S: pass
    s = S(); m = int(round(2/H)); L = np.linspace(-1, 1, m+1); L2 = L if thin is None else np.asarray(thin, float) if np.ndim(thin) else np.sort(np.append(L, thin*H)); g = Grid(L, L2); t, wt = gl(4)
    f = lambda L: ((L[:-1, None]+np.diff(L)[:, None]*t).ravel(), (np.diff(L)[:, None]*wt).ravel()); (x, wx), (y, wy) = f(L), f(L2)
    X, Y = np.meshgrid(x, y, indexing='ij'); s.w = np.outer(wx, wy).ravel(); s.x, s.y = X.ravel(), Y.ravel()
    c = g.cell(s.x, s.y); o = np.ones_like(s.x); T = g.table(s.x, s.y, (o, 0*o, 0*o, o), *c, o > 0)
    A, B = np.meshgrid(g.X, g.Y, indexing='ij'); k = ((abs(A) < 1-1e-9) & (abs(B) < 1-1e-9)).ravel()
    P = [T[0]] if equal else [bilin(g, s.x, s.y, *c, o > 0)] if th else [dpress(s, o, c[0]*g.ny+c[1], m*g.ny, np.column_stack([s.x, s.y]))]
    return infsup(s, [z[:, k] for z in T], P)
