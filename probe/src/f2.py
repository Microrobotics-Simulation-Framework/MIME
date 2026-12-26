"""R5ATR plane rig: wall lift + weighted Q2 lattice velocity + one volume row a lattice corner. Room 9 x 6, one convex body over the floor, steady, viscosity 1.
Laws (see PRED.md card 1): A as written by the author, A1 linear cut, S saturating shares, H shares by 1/distance; suffix 0 = no lift.
solve(body, h, law) -> 3 x 3 work matrix (speeds x, y, spin about the body's centre)"""
import sys, json, math, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
LX, LY = 9., 6.; SLOPE = 1.


class J:
    """value, gradient (x, y), second derivatives (xx, xy, yy) at points"""
    __slots__ = ('v', 'g', 'H')
    def __init__(s, v, g, H): s.v, s.g, s.H = v, g, H
    def f(s, a, b, c): x, y = s.g; return J(a, (b*x, b*y), (b*s.H[0]+c*x*x, b*s.H[1]+c*x*y, b*s.H[2]+c*y*y))
    def __add__(s, o):
        if not isinstance(o, J): return J(s.v+o, s.g, s.H)
        return J(s.v+o.v, tuple(a+b for a, b in zip(s.g, o.g)), tuple(a+b for a, b in zip(s.H, o.H)))
    __radd__ = __add__
    def __mul__(s, o):
        if not isinstance(o, J): return J(s.v*o, tuple(a*o for a in s.g), tuple(a*o for a in s.H))
        (x, y), (p, q) = s.g, o.g
        return J(s.v*o.v, (s.v*p+o.v*x, s.v*q+o.v*y), (s.v*o.H[0]+2*x*p+o.v*s.H[0], s.v*o.H[1]+x*q+y*p+o.v*s.H[1], s.v*o.H[2]+2*y*q+o.v*s.H[2]))
    __rmul__ = __mul__
    def __neg__(s): return s*(-1.)
    def __sub__(s, o): return s+(-o if isinstance(o, J) else -o)
    def __rsub__(s, o): return (-s)+o
    def inv(s): i = 1/s.v; return s.f(i, -i*i, 2*i**3)


def smooth(t): a = np.clip(t.v, 0, 1); i = (t.v > 0) & (t.v < 1); return t.f(a*a*(3-2*a), i*6*a*(1-a), i*(6-12*a))
def lin(t): i = t.v < 1; a = np.where(i, t.v, 1.); return t.f(2*a-a*a, i*2*(1-a), -2.*i)                         # 2t - t^2, then 1


class Body:
    """convex: disc (r > 0, no corners), or polygon rounded by r"""
    def __init__(s, c, poly=None, r=0.): s.c = np.array(c, float); s.r = r; s.P = None if poly is None else np.array(poly, float)+s.c
    def dist(s, x, y):
        if s.P is None:
            X, Y = x-s.c[0], y-s.c[1]; q = np.hypot(X, Y); n = (X/q, Y/q); return J(q-s.r, n, (n[1]**2/q, -n[0]*n[1]/q, n[0]**2/q))
        P = s.P; best = np.full(x.shape, np.inf); fx = np.zeros_like(x); fy = np.zeros_like(x); ver = np.zeros(x.shape, bool); nx = np.zeros_like(x); ny = np.zeros_like(x)
        for a, b in zip(P, np.roll(P, -1, 0)):
            e = b-a; L2 = e@e; t = ((x-a[0])*e[0]+(y-a[1])*e[1])/L2; tc = np.clip(t, 0, 1); qx, qy = x-a[0]-tc*e[0], y-a[1]-tc*e[1]; d = np.hypot(qx, qy); m = d < best
            best = np.where(m, d, best); nx = np.where(m, qx, nx); ny = np.where(m, qy, ny); ver = np.where(m, (t < 0) | (t > 1), ver)
        d = np.maximum(best, 1e-300); n = (nx/d, ny/d); k = ver/d; return J(d-s.r, n, (k*n[1]**2, -k*n[0]*n[1], k*n[0]**2))
    def xr(s): return (s.c[0]-s.r, s.c[0]+s.r) if s.P is None else (s.P[:, 0].min()-s.r, s.P[:, 0].max()+s.r)
    def breaks(s): a, b = s.xr(); return [a, b] if s.P is None else sorted({a, b, *s.P[:, 0].tolist()})
    def yr(s, x):
        """lowest and highest point of the body on the line x (x inside xr)"""
        if s.P is None: q = np.sqrt(np.maximum(s.r**2-(x-s.c[0])**2, 0)); return s.c[1]-q, s.c[1]+q
        lo, hi = np.full(x.shape, np.inf), np.full(x.shape, -np.inf)
        for a, b in zip(s.P, np.roll(s.P, -1, 0)):
            if abs(a[0]-b[0]) > 1e-12: t = (x-a[0])/(b[0]-a[0]); ok = (t >= 0) & (t <= 1); y = a[1]+t*(b[1]-a[1]); e = s.r*math.hypot(*(b-a))/abs(b[0]-a[0])
            else: continue
            # side moved out by r, valid over its own shifted span
            n = np.array([b[1]-a[1], a[0]-b[0]]); n = n/np.hypot(*n); xa, xb = a[0]+s.r*n[0], b[0]+s.r*n[0]; t = (x-xa)/(xb-xa); ok = (t >= 0) & (t <= 1); y = a[1]+s.r*n[1]+t*(b[1]-a[1]); lo = np.where(ok, np.minimum(lo, y), lo); hi = np.where(ok, np.maximum(hi, y), hi)
        if s.r > 0:
            for a in s.P: q = s.r**2-(x-a[0])**2; ok = q >= 0; q = np.sqrt(np.maximum(q, 0)); lo = np.where(ok, np.minimum(lo, a[1]-q), lo); hi = np.where(ok, np.maximum(hi, a[1]+q), hi)
        return lo, hi


def disc(gap): return Body((4.3, 1+gap), None, 1.)
def box(gap, t=0., r=0., a=1.2, b=.8):
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); Q = np.array([[-a+r, -b+r], [a-r, -b+r], [a-r, b-r], [-a+r, b-r]])@R.T; return Body((4.3, gap+r-Q[:, 1].min()), Q, r)


def curl(p): return [[p.g[1], (p.H[1], p.H[2])], [-p.g[0], (-p.H[0], -p.H[1])]]                                   # components: value, gradient
def times(w, u): return [[w.v*a, (w.v*b[0]+w.g[0]*a, w.v*b[1]+w.g[1]*a)] for a, b in u]
def plus(u, v): return [[a+c, (b[0]+d[0], b[1]+d[1])] for (a, b), (c, d) in zip(u, v)]


def fields(B, x, y, h, law, fit, G=1.):
    """four lift columns (three motions, the level) and the lattice's factor"""
    o = np.zeros_like(x); one = o+1; X = J(x, (one, o), (o, o, o)); Y = J(y, (o, one), (o, o, o)); db = B.dist(x, y); d0 = Y; walls = [Y] if fit and law[0] != 'H' else [Y, LY-Y, X, LX-X]
    D = d0+db; e = d0*D.inv(); nolift = law.endswith('0'); L = law.rstrip('0'); m = J(one, (o, o), (o, o, o)) if nolift else smooth(D*(1/(G*h))-1.)
    h01 = e*e*(3-2*e); k = 2*(e*e*(1-e))*db; cx, cy = B.c; xx, yy = X-cx, Y-cy; Psi = [yy, -xx, (xx*xx+yy*yy)*(-.5)]; dn = [J(one, (o, o), (o, o, o)), J(o, (o, o), (o, o, o)), -yy]
    ps = [P*h01+k*q*SLOPE for P, q in zip(Psi, dn)]+[h01]; rig = [[[one, (o, o)], [o, (o, o)]], [[o, (o, o)], [one, (o, o)]], [[-yy.v, (o, -one)], [xx.v, (one, o)]]]
    if L in ('P', 'Pc'): return [times(J(one, (o, o), (o, o, o))*0.3, curl(p*Y*Y)) for p in (yy, xx*yy, yy*yy, xx)], J(one, (o, o), (o, o, o))
    if L in ('A', 'A1'):
        c = smooth if L == 'A' else lin; q = c(db*(1/(2*h))); T = 1-m*q; chi = m*q
        for w in walls: chi = chi*c(w*(1/(2*h)))
        return [times(T, curl(p)) for p in ps], chi
    if L == 'H': a = [d.inv() for d in [db]+walls]; S = a[0]
    else:
        def sh(d): i = d.v < 2*h; t = np.where(i, d.v/(2*h), 1.); f = i*(1-t)**2/t; return d.f(f, i*(1-1/t**2)/(2*h), i*2/t**3/(2*h)**2)
        a = [sh(d) for d in [db]+walls]; S = 1+a[0]
    for w in a[1:]: S = S+w
    chi = S.inv(); sb = a[0]*chi; T = 1-m; ms = m*sb; out = [plus(times(T, curl(p)), times(ms, r)) for p, r in zip(ps[:3], rig)]+[times(T, curl(ps[3]))]
    return out, chi*m


g01 = lambda n: (lambda a: ((a[0]+1)/2, a[1]/2))(np.polynomial.legendre.leggauss(n))


def points(B, x0, x1, y0, y1, near, n, sub):
    """points of the cell outside the body: strips in x between breaks, whole intervals in y above and below the body"""
    s, w = g01(n)
    if not near: return np.repeat(x0+(x1-x0)*s, n), np.tile(y0+(y1-y0)*s, n), np.outer(w, w).ravel()*(x1-x0)*(y1-y0)
    a, b = B.xr(); br = [x0]+[z for z in B.breaks() if x0+1e-12 < z < x1-1e-12]+[x1]; xs = []; wx = []; ss = np.concatenate([(k+s)/sub for k in range(sub)]); ws = np.tile(w/sub, sub)
    for p, q in zip(br[:-1], br[1:]):
        if B.r > 0: xs.append(p+(q-p)*ss**2*(3-2*ss)); wx.append((q-p)*ws*6*ss*(1-ss))
        else: xs.append(p+(q-p)*ss); wx.append((q-p)*ws)
    xs = np.concatenate(xs); wx = np.concatenate(wx); ins = (xs > a) & (xs < b); lo = np.full(xs.shape, y1); hi = np.full(xs.shape, y1)
    if ins.any(): l, u = B.yr(xs[ins]); lo[ins] = l; hi[ins] = u
    ox, oy, ow = [], [], []
    for A, C in ((np.full(xs.shape, y0), np.clip(lo, y0, y1)), (np.clip(hi, y0, y1), np.full(xs.shape, y1))):
        L = C-A; k = L > 1e-14
        if k.any(): ox.append(np.repeat(xs[k], len(ss))); oy.append((A[k][:, None]+L[k][:, None]*ss).ravel()); ow.append((wx[k][:, None]*L[k][:, None]*ws).ravel())
    return (np.concatenate(ox), np.concatenate(oy), np.concatenate(ow)) if ox else (np.zeros(0),)*3


def assemble(B, h, law, fit=True, off=(.37, .21), n=6, sub=2, G=1.):
    ox, oy = (0., 0.) if fit else (off[0]*h-h, off[1]*h-h); nx, ny = round(LX/h)+(0 if fit else 1), round(LY/h)+(0 if fit else 1); NX = 2*nx+1; nl = 2*NX*(2*ny+1); N = nl+4; M = (nx+1)*(ny+1)
    I, Jc, V, RI, RJ, RV = [], [], [], [], [], []; q1 = lambda t: np.stack([1-t, t], 1); q2 = lambda t: np.stack([2*(t-.5)*(t-1), -4*t*(t-1), 2*t*(t-.5)], 1); dq = lambda t: np.stack([4*t-3, -8*t+4, 4*t-1], 1)/h
    Q = [[], [], [], []]; npt = 0
    def flush():
        nonlocal npt
        if not Q[0]: return
        x = np.concatenate(Q[0]); y = np.concatenate(Q[1]); w = np.concatenate(Q[2]); lf, chi = fields(B, x, y, h, law, fit, G); at = 0
        for i, j, m in Q[3]:
            s = slice(at, at+m); at += m; t = (x[s]-ox-i*h)/h; r = (y[s]-oy-j*h)/h; a, b, da, db = q2(t), q2(r), dq(t), dq(r); f = (a[:, :, None]*b[:, None, :]).reshape(m, 9); c = chi.v[s][:, None]
            fx = c*(da[:, :, None]*b[:, None, :]).reshape(m, 9)+chi.g[0][s][:, None]*f; fy = c*(a[:, :, None]*db[:, None, :]).reshape(m, 9)+chi.g[1][s][:, None]*f; z = np.zeros_like(fx)
            ux = np.concatenate([fx, z]+[l[0][1][0][s][:, None] for l in lf], 1); uy = np.concatenate([fy, z]+[l[0][1][1][s][:, None] for l in lf], 1); vx = np.concatenate([z, fx]+[l[1][1][0][s][:, None] for l in lf], 1); vy = np.concatenate([z, fy]+[l[1][1][1][s][:, None] for l in lf], 1)
            W = w[s][:, None]; E = 2*(ux.T@(W*ux))+2*(vy.T@(W*vy))+((uy+vx).T@(W*(uy+vx))); nd = ((2*i+np.arange(3))[:, None]+NX*(2*j+np.arange(3))[None, :]).ravel(); ix = np.r_[2*nd, 2*nd+1, nl+np.arange(4)]
            I.append(np.repeat(ix, 22)); Jc.append(np.tile(ix, 22)); V.append(E.ravel()); hat = (q1(t)[:, :, None]*q1(r)[:, None, :]).reshape(m, 4); R = hat.T@(W*(ux+vy)); rr = ((i+np.arange(2))[:, None]+(nx+1)*(j+np.arange(2))[None, :]).ravel(); RI.append(np.repeat(rr, 22)); RJ.append(np.tile(ix, 4)); RV.append(R.ravel())
        for q in Q: q.clear()
        npt = 0
    a, b = B.xr(); reach = 2.*h*max(G, 1.)
    for i in range(nx):
        for j in range(ny):
            x0, x1 = max(ox+i*h, 0.), min(ox+(i+1)*h, LX); y0, y1 = max(oy+j*h, 0.), min(oy+(j+1)*h, LY)
            if x1-x0 < 1e-12 or y1-y0 < 1e-12: continue
            X, Y = np.meshgrid(np.linspace(x0, x1, 5), np.linspace(y0, y1, 5)); d = B.dist(X.ravel(), Y.ravel()).v.min() if B.P is None else 0
            if B.P is not None: ex = max(a-x1, x0-b, 0); lo = B.P[:, 1].min()-B.r; hi = B.P[:, 1].max()+B.r; d = max(ex, lo-y1, y0-hi)
            nr = d < reach; p = points(B, x0, x1, y0, y1, nr, n if nr else 5, sub)
            if len(p[0]):
                for q, z in zip(Q, p): q.append(z)
                Q[3].append((i, j, len(p[0]))); npt += len(p[0])
            if npt > 60000: flush()
    flush(); f = np.concatenate; K = sp.csr_matrix((f(V), (f(I), f(Jc))), (N, N)); Bm = sp.csr_matrix((f(RV), (f(RI), f(RJ))), (M, N)); node = np.arange(NX*(2*ny+1)); ii, jj = node % NX, node//NX
    keep = np.ones(len(node), bool)
    if fit and law[0] != 'H': keep = (ii > 0) & (ii < 2*nx) & (jj < 2*ny) & ((jj > 0) | (fit != 2))
    return K, Bm, np.flatnonzero(np.repeat(keep, 2)), dict(nx=nx, ny=ny, NX=NX, nl=nl)


def reduce(K, Bm, lat, nl, nolift):
    """scaled saddle system: free = lattice functions alive + level; data = three motions"""
    d = K.diagonal(); fr = lat[d[lat] > 1e-14*d[lat].max()]; fr = fr if nolift or d[nl+3] < 1e-14*d[lat].max() else np.r_[fr, nl+3]; s = 1/np.sqrt(d[fr]); Dg = sp.diags(s); A = Dg@K[fr][:, fr]@Dg; mo = nl+np.arange(3); F = Dg@K[fr][:, mo].toarray(); C = Bm[:, fr]@Dg; g = Bm[:, mo].toarray()
    nr = np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); k = nr > 1e-9*nr.max(); un = np.abs(g[~k]).max() if (~k).any() else 0.; Dr = sp.diags(1/nr[k]); return A.tocsc(), (Dr@C[k]).tocsc(), F, Dr@g[k], K[mo][:, mo].toarray(), fr, k, float(un)


def solve(B, h, law, **kw):
    t0 = time.time(); K, Bm, lat, inf = assemble(B, h, law, **kw); A, C, F, g, K0, fr, k, un = reduce(K, Bm, lat, inf['nl'], law.endswith('0')); n, m = A.shape[0], C.shape[0]; t1 = time.time()
    S = sp.bmat([[A+1e-13*sp.eye(n), C.T], [C, -1e-11*sp.eye(m)]], format='csc'); lu = sl.splu(S, permc_spec='COLAMD', diag_pivot_thresh=.1); rh = -np.r_[F, g]; X = lu.solve(rh)
    for _ in range(3): X = X+lu.solve(rh-S@X)
    y = X[:n]; R = K0+y.T@F+F.T@y+y.T@(A@y); return R, dict(dof=n, rows=m, unpaid=un, rowres=float(np.abs(C@y+g).max()), big=float(np.abs(y).max()), t=(round(t1-t0, 1), round(time.time()-t1, 1)))


def score(R, Rr):
    w = np.linalg.eigvals(np.linalg.solve(Rr, R)-np.eye(3)).real; return 100*float(w[np.argmax(abs(w))]), [100*float(R[i, i]/Rr[i, i]-1) for i in range(3)]


SH = dict(disc=lambda g: disc(g), level=lambda g: box(g), tilt=lambda g: box(g, .1))
if __name__ == '__main__':
    out, shape, gap, hs, laws = sys.argv[1], sys.argv[2], float(sys.argv[3]), [eval(z) for z in sys.argv[4].split(',')], sys.argv[5].split(','); kw = dict(z.split('=') for z in sys.argv[6:]); ref = json.load(open('ref_%s.json' % shape)); Rr = np.array(ref['%g' % gap]['R']); res = []
    o = dict(fit=int(kw.get('fit', 0)), n=int(kw.get('n', 6)), sub=int(kw.get('sub', 2)), G=float(kw.get('G', 1)))
    for h in hs:
        for law in laws:
            R, i = solve(SH[shape](gap), h, law, **o); w, e = score(R, Rr); res.append(dict(shape=shape, gap=gap, h=h, law=law, worst=w, slide=e[0], push=e[1], spin=e[2], R=R.tolist(), **o, **i)); print('%-5s gap %g h %.4f g/h %4.2f %-3s worst %8.2f slide %8.2f push %8.2f spin %8.2f' % (shape, gap, h, gap/h, law, w, *e), i, flush=True); json.dump(res, open(out, 'w'))
