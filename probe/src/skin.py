"""R7ASK: own small code for the 'skin' form in the plane, slow flow and one dense step.
psi = W L + (1-P(eta_b)) (told motion + c) + extras; W = P(eta_b) prod P(eta_wall); eta = d/(d+D), 1/D^2 = 3/4 int cos^2/r^3 over what is in front + 1/(cap-d)^2.
Points: a fine fitted triangulation (points are NOT what is tested); second derivatives by jets."""
import math, numpy as np
import mref, mscene as ms
class J:
    """value, first and second derivatives in x, y"""
    __slots__ = ('a',); __array_priority__ = 100
    def __init__(s, a): s.a = a
    def __add__(s, o): 
        if isinstance(o, J): return J(s.a+o.a)
        b = s.a.copy(); b[0] = b[0]+o; return J(b)
    __radd__ = __add__
    def __neg__(s): return J(-s.a)
    def __sub__(s, o): return s+(-o)
    def __rsub__(s, o): return (-s)+o
    def __mul__(s, o):
        if not isinstance(o, J): return J(s.a*o)
        p, q = s.a, o.a; return J(np.stack([p[0]*q[0], p[1]*q[0]+p[0]*q[1], p[2]*q[0]+p[0]*q[2], p[3]*q[0]+2*p[1]*q[1]+p[0]*q[3], p[4]*q[0]+p[1]*q[2]+p[2]*q[1]+p[0]*q[4], p[5]*q[0]+2*p[2]*q[2]+p[0]*q[5]]))
    __rmul__ = __mul__
    def f(s, f0, f1, f2): p = s.a; return J(np.stack([f0, f1*p[1], f1*p[2], f1*p[3]+f2*p[1]**2, f1*p[4]+f2*p[1]*p[2], f1*p[5]+f2*p[2]**2]))
    def pw(s, k): v = s.a[0]; return s.f(v**k, k*v**(k-1), k*(k-1)*v**(k-2))
    def __truediv__(s, o): return s*o.pw(-1) if isinstance(o, J) else J(s.a/o)
    def exp(s): e = np.exp(s.a[0]); return s.f(e, e, e)
def xy(X):
    n = len(X); z, o = np.zeros(n), np.ones(n); return J(np.stack([X[:, 0], o, z, z, z, z])), J(np.stack([X[:, 1], z, o, z, z, z]))
def const(v, n): a = np.zeros((6, n)); a[0] = v; return J(a)
def where(m, p, q): return J(np.where(m, p.a, q.a))
def P3(e): return 3*e*e-2*e*e*e
def dist(X, Q):
    """exact distance to a convex polygon from outside, fans at corners: d, unit direction n, s (constant in a fan), fan flag"""
    x, y = xy(X); m = len(Q); L = np.hypot(*(np.roll(Q, -1, 0)-Q).T); at = np.r_[0, np.cumsum(L)]; best = np.full(len(X), 1e99); d = nx = ny = s = None; fan = np.zeros(len(X), bool)
    def put(k, dd, a, b, ss, fl):
        nonlocal d, nx, ny, s
        if d is None: d, nx, ny, s = dd, a, b, ss
        else: d, nx, ny, s = where(k, dd, d), where(k, a, nx), where(k, b, ny), where(k, ss, s)
        fan[k] = fl
    for i in range(m):
        A, B = Q[i], Q[(i+1) % m]; t = (B-A)/L[i]; n = np.array([t[1], -t[0]]); u = (X-A)@t; v = (X-A)@n; k = (u >= 0) & (u <= L[i]) & (v >= -1e-12) & (v < best); best[k] = v[k]
        put(k, (x-A[0])*n[0]+(y-A[1])*n[1], const(n[0], len(X)), const(n[1], len(X)), (x-A[0])*t[0]+(y-A[1])*t[1]+at[i], False)
    for i in range(m):
        A = Q[i]; r = np.hypot(*(X-A).T); k = r < best-1e-13; best[k] = r[k]; dx, dy = x-A[0], y-A[1]; rr = (dx*dx+dy*dy+1e-300).pw(.5); put(k, rr, dx/rr, dy/rr, const(at[i], len(X)), True)
    return d, nx, ny, s, fan
def front(x, y, nx, ny, segs, face=0):
    """3/4 int (n.r)^2 / r^5 over the segments, forward half only. face=1: only segments whose own outward normal looks back at the point (a cure, not in the design)"""
    tot = const(0., x.a.shape[1])
    for A, B in segs:
        L = math.hypot(*(B-A)); t = (B-A)/L; v = np.array([t[1], -t[0]]); q = (A[0]-x)*v[0]+(A[1]-y)*v[1]; t0 = (A[0]-x)*t[0]+(A[1]-y)*t[1]; t1 = t0+L; a = nx*v[0]+ny*v[1]; b = nx*t[0]+ny*t[1]
        if face: keep = q.a[0] < 0                                    # outward normal points towards the point
        q0 = q.a[0]; tiny = abs(q0) < 1e-9; qq = q+np.where(tiny, 1e-9, 0.); g = a.a[0]*q0; bb = b.a[0]; flat = abs(bb) < 1e-12; tc = (-1.*(a*qq))/where(flat, const(1., len(q0)), b)
        f0, f1 = g+bb*t0.a[0], g+bb*t1.a[0]; lo = where((f0 < 0) & (f1 > 0) & ~flat, tc, t0); hi = where((f0 > 0) & (f1 < 0) & ~flat, tc, t1); on = (f0 > 0) | (f1 > 0)
        def F(t_):                                                    # the parts 1/q^2 that cancel are taken out by hand
            z = np.sign(t_.a[0])+(t_.a[0] == 0); u_ = t_*z; r2 = qq*qq+t_*t_; r = r2.pw(.5); si = u_/r; o = 1.+si; return z*((-1/3.)*(a*a*qq*qq*(2.+si)/(o*o*r2*r2)+b*b*(o+si*si)/(o*r2)))-(2/3.)*(a*b*qq)/(r2*r), z
        (h1, z1), (l1, z0) = F(hi), F(lo); S = h1-l1+((2.*(a*a)+b*b)/(3.*qq*qq))*(z1-z0)
        on &= S.a[0] > 0; on = on & keep if face else on; tot = tot+J(np.where(on, S.a, 0.))
    return .75*tot
def eta(d, fr, cap=1.):
    out = d.a[0] >= cap*(1-1e-9); dd = where(out, const(.5*cap, len(out)), d); D = (fr+(cap-dd).pw(-2)).pw(-.5); H = dd+D; e = dd/H; return where(out, const(1., len(out)), e), where(out, const(cap, len(out)), H)
def b2(z):
    """quadratic spline on [0,3]"""
    v = z.a[0]; a = .5*z*z; b = .75-(z-1.5)*(z-1.5); c = .5*(3.-z)*(3.-z); o = const(0., len(v)); return where((v >= 0) & (v < 1), a, where((v >= 1) & (v < 2), b, where((v >= 2) & (v < 3), c, o)))
class Pts:
    def __init__(s, sc, q, rat=None):
        P, T, tag = mref.mesh(sc, q); T = T[tag == 0]; e = P[T]; A = abs((e[:, 1, 0]-e[:, 0, 0])*(e[:, 2, 1]-e[:, 0, 1])-(e[:, 2, 0]-e[:, 0, 0])*(e[:, 1, 1]-e[:, 0, 1]))/2; s.X = np.einsum('qa,tad->tqd', mref.LAM, e).reshape(-1, 2); s.w = (A[:, None]*mref.WQ).ravel()
def lattice(x, y, h, off, ang, box):
    """all quadratics whose support meets the points box (the same list for every piece of the points); the lattice is turned by ang and shifted by off"""
    c, s_ = math.cos(ang), math.sin(ang); g = lambda X, Y: ((X*c+Y*s_-off[0])/h, (Y*c-X*s_-off[1])/h); u, v = (x*c+y*s_-off[0])/h, (y*c-x*s_-off[1])/h; U, V = g(box[:, 0], box[:, 1]); o = []; cu, cv = np.floor(U).astype(int), np.floor(V).astype(int); on = {(i-a, j-b) for i, j in set(zip(cu.tolist(), cv.tolist())) for a in range(3) for b in range(3)}
    Bu, Bv = {i: b2(u-float(i)) for i in {p[0] for p in on}}, {j: b2(v-float(j)) for j in {p[1] for p in on}}
    return [Bu[i]*Bv[j] for i, j in sorted(on)]
def strain(f): return f.a[4]*2, f.a[5]-f.a[3]                           # 2 D:D = (2 psi_xy)^2 + (psi_yy - psi_xx)^2, u = (psi_y, -psi_x)
def snormal(x, y, segs):
    """smooth direction away from the body: int r / r^5 over its outline, made of length 1"""
    Nx, Ny = const(0., x.a.shape[1]), const(0., x.a.shape[1])
    for A, B in segs:
        L = math.hypot(*(B-A)); t = (B-A)/L; v = np.array([t[1], -t[0]]); q = (x-A[0])*v[0]+(y-A[1])*v[1]; qq = q+np.where(abs(q.a[0]) < 1e-9, 1e-9, 0.); u = (x-A[0])*t[0]+(y-A[1])*t[1]     # source at A + s t, r = X - that
        def F(w):                                                         # w = s - u; int ds / r^5 = sin (3 - sin^2) / (3 q^4)
            z = np.sign(w.a[0])+(w.a[0] == 0); W = w*z; r2 = qq*qq+W*W; r = r2.pw(.5); si = W/r; o = 1.+si; return z*((-1/3.)*((2.+si)/(o*o*r2*r2))), z, (1/3.)*(r2*r).pw(-1)
        (h, zh, ch), (l, zl, cl) = F(L-u), F(-1.*u); I0 = h-l+(2/3.*(zh-zl))*(qq*qq*qq*qq).pw(-1); Nq = qq*I0; Nt = ch-cl; Nx, Ny = Nx+Nq*v[0]+Nt*t[0], Ny+Nq*v[1]+Nt*t[1]
    r = (Nx*Nx+Ny*Ny).pw(-.5); return Nx*r, Ny*r
def sdist(x, y, segs):
    """smooth distance to a whole closed curve: (half the integral of 1/r^3)^(-1/2); exact at a flat wall, no normals, no corners listed"""
    tot = const(0., x.a.shape[1])
    for A, B in segs:
        L = math.hypot(*(B-A)); t = (B-A)/L; v = np.array([t[1], -t[0]]); q = (x-A[0])*v[0]+(y-A[1])*v[1]; qq = q+np.where(abs(q.a[0]) < 1e-9, 1e-9, 0.); u = (x-A[0])*t[0]+(y-A[1])*t[1]
        def F(w): z = np.sign(w.a[0])+(w.a[0] == 0); W = w*z; r2 = qq*qq+W*W; return z*((-1.)*((1.+W/r2.pw(.5))*r2).pw(-1)), z      # sin/q^2 = 1/q^2 - 1/((1+sin) r^2)
        (h, zh), (l, zl) = F(L-u), F(-1.*u); tot = tot+h-l+(zh-zl)*(qq*qq).pw(-1)
    return (.5*tot).pw(-.5)
def motions(dx, dy, L, flex):
    """told motions as potentials; u = (psi_y, -psi_x): x, y, spin, and bending v = cos(2 pi x / L), sin(3 pi x / L) for a level sheet"""
    o = [dy, -1.*dx, -.5*(dx*dx+dy*dy)]
    if flex:
        k = 2*math.pi/L; z = k*dx; o.append(z.f(-np.sin(z.a[0])/k, -np.cos(z.a[0])/k, np.sin(z.a[0])/k)); k = 3*math.pi/L; z = k*dx; o.append(z.f(np.cos(z.a[0])/k, -np.sin(z.a[0])/k, -np.cos(z.a[0])/k))
    return o
def told(c, L, m):
    """the same as speeds, for the fitted mesh"""
    c = np.array(c); return lambda X: np.stack([m[0]-m[2]*(X[:, 1]-c[1]), m[1]+m[2]*(X[:, 0]-c[0])+(m[3]*np.cos(2*math.pi/L*(X[:, 0]-c[0]))+m[4]*np.sin(3*math.pi/L*(X[:, 0]-c[0])) if len(m) > 3 else 0)], 1)
class Skin:
    """functions at points X. h, off, ang: the room's lattice; cap: depth of the skin; lad: wall factor times 1, eta, eta^2, ...; layers: lengths, wall factor times exp(-d/l); beta: node distance of own surface numbers;
    cop: every wall function also times the smooth normal; face=1: hidden faces not counted"""
    def __init__(s, X, room, body, h=1., off=(.37, .21), ang=0.3, cap=1., lad=1, beta=0., face=0, layers=(), cop=0, flex=0, keep=False, share=0, box=None):
        s.box = X if box is None else box; x, y = xy(X); W0, H0 = room; Q = np.asarray(body); n = len(X); seg = lambda R: [(R[i], R[(i+1) % len(R)]) for i in range(len(R))]; s.C = []; s.keep = keep; s.J = []
        if share: s.shared(x, y, Q, W0, H0, h, off, ang, share, cop, layers, flex); return
        d, nx, ny, sig, fan = dist(X, Q); s.d, s.fan = d, fan; wall = np.array([[0, 0], [W0, 0], [W0, H0], [0, H0]], float)[::-1]
        eb, Hb = eta(d, front(x, y, nx, ny, seg(wall), 0), cap); s.eb = eb; W = Pb = P3(eb)
        for dd, a, b in ((x, 1., 0.), (W0-x, -1., 0.), (y, 0., 1.), (H0-y, 0., -1.)):
            e, _ = eta(dd, front(x, y, const(a, n), const(b, n), seg(Q), face), cap); W = W*P3(e)
        c = ms.cen(Q); s.c = c; dx, dy = x-c[0], y-c[1]; q = 1.-Pb; s.add(q); Lx = np.ptp(Q[:, 0]); L = lattice(x, y, h, off, ang, s.box); s.nl = len(L); fac = [W]
        for k in range(1, lad): fac.append(W*(1.-eb)*(1.-eb)*(eb.pw(k-1) if k > 1 else 1.))        # must end flat where the skin ends, else a slip line at its edge
        for l in layers: fac.append(W*((-1./l)*d).exp())
        if cop: a, b = snormal(x, y, seg(Q)); fac += [g*z for g in list(fac) for z in (a, b)]
        for g in fac:
            for l in L: s.add(g*l)
        if beta:
            Lm = np.hypot(*(np.roll(Q, -1, 0)-Q).T); at = np.r_[0, np.cumsum(Lm)]; g = Hb*eb*eb*(1.-eb)*(1.-eb)
            for i, l in enumerate(Lm):
                k = max(3, round(l/beta)); z = (sig-at[i])*(k/l); on = ~fan & (sig.a[0] >= at[i]) & (sig.a[0] <= at[i+1])
                for j in range(k-2): s.add(J(np.where(on, (b2(z-float(j))*g).a, 0.)))
        s.n = len(s.C)
        for m in motions(dx, dy, Lx, flex): s.add(q*m)
        s.C = np.stack(s.C, 1)                                            # (4, n) blocks: strains, then speeds
    def shared(s, x, y, Q, W0, H0, h, off, ang, share, cop, layers, flex):
        """the other coordinate: eta = 1 - share of each closed curve, share = (1/d) / sum of 1/d, d smooth. No end of the skin, no normals, no cone.
        share=1: one factor G; 2: G x share of each curve; cop: x 1, nx, ny; layers: share^3 (d - l + l exp(-d/l)) per curve. (2 with cop and layers = the lean form B of r6lf2)"""
        seg = lambda R: [(R[i], R[(i+1) % len(R)]) for i in range(len(R))]; wall = np.array([[0, 0], [W0, 0], [W0, H0], [0, H0]], float); cu = [seg(Q), seg(wall)]; D = [sdist(x, y, g) for g in cu]; iv = [z.pw(-1) for z in D]; T = (iv[0]+iv[1]).pw(-1); sh = [z*T for z in iv]
        c = ms.cen(Q); s.c = c; dx, dy = x-c[0], y-c[1]; q = P3(sh[0]); s.add(q); L = lattice(x, y, h, off, ang, s.box); s.nl = len(L); G = sh[0]*sh[1]*T; n = [snormal(x, y, g) for g in cu] if cop else None; fac = [G] if share == 1 else []
        for k in (0, 1):
            m = [1.]+(list(n[k]) if cop else []); base = ([G*sh[k]] if share == 2 else [])+[sh[k]*sh[k]*sh[k]*(D[k]-l+l*((-1./l)*D[k]).exp()) for l in layers]
            nb = len(base)-len(layers); fac += [b*z for i, b in enumerate(base) for z in (m if cop == 1 or (cop == 2) == (i < nb) else m[:1])]            # cop 1: copies of all; 2: of the wall factor only; 3: of the layers only
        for g in fac:
            for l in L: s.add(g*l)
        s.n = len(s.C)
        for m in motions(dx, dy, np.ptp(Q[:, 0]), flex): s.add(q*m)
        s.C = np.stack(s.C, 1)
    def add(s, f): s.C.append(np.stack([2*f.a[4], f.a[5]-f.a[3], f.a[2], -f.a[1]])); s.J += [f] if s.keep else []
    def mat(s, w, a=0.):
        r = np.sqrt(w); q = np.sqrt(w*a); A = [s.C[0]*r, s.C[1]*r]+([s.C[2]*q, s.C[3]*q] if a else []); return np.concatenate(A, 1).T
    def u(s, c): return np.stack([c@s.C[2], c@s.C[3]], 1)
def reduce(p, a, room, Q, vo=None, chunk=9000, **kw):
    """the least-squares triangle of all points, piece by piece: small memory. Last column (if vo, old flow at the points): the old flow"""
    R = None
    for i in range(0, len(p.X), chunk):
        z = slice(i, i+chunk); s = Skin(p.X[z], room, Q, box=p.X, **kw); A = s.mat(p.w[z], a)
        if vo is not None: r = np.sqrt(p.w[z]*a); n = len(r); A = np.c_[A, np.r_[np.zeros(2*n), r*vo[z][:, 0], r*vo[z][:, 1]]]
        R = np.linalg.qr(A if R is None else np.r_[R, A], mode='r')
    return R, s.n
def solve(A, m, tol=1e-11, g=None):
    """least energy; m told motions last. Returns resistance, all weights (rows = motions), singular values. g: old flow (times root of weight): then also the row for it"""
    n = A.shape[1]-m; K, B = A[:, :n], A[:, n:]; B = B if g is None else np.c_[B, -g]; sc = np.sqrt((K**2).sum(0)); ok = sc > 1e-9*sc.max(); K = K[:, ok]/sc[ok]; Qr, R = np.linalg.qr(K); U, sv, Vt = np.linalg.svd(R); k = sv > tol*sv[0]; Qk = Qr@U[:, k]
    T = Qk.T@B; c = -Vt[k].T@(T/sv[k][:, None]); r = B-Qk@T; full = np.zeros((n, B.shape[1])); full[ok] = c/sc[ok][:, None]; return r.T@r, full, sv
def truth(sc, q, m, a=0.):
    """resistance matrix of m told motions from the fitted mesh, by sums of pairs"""
    Q = np.array(sc['bodies'][0]['poly']); c = ms.cen(Q); L = np.ptp(Q[:, 0]); R = np.zeros((m, m)); one = np.eye(m)
    def W(v): s = dict(sc, given=[told(c, L, v)], loads=[], a=a); r = mref.Ref(s, q); return r.W
    for i in range(m): R[i, i] = W(one[i])
    for i in range(m):
        for j in range(i): R[i, j] = R[j, i] = (W(one[i]+one[j])-R[i, i]-R[j, j])/2
    return R
def err(S, R):
    """percent: each motion alone; least and worst over all mixtures"""
    import scipy.linalg as sl; e = sl.eigh((S+S.T)/2-(R+R.T)/2, (R+R.T)/2, eigvals_only=True); return [round(float(100*(S[i, i]/R[i, i]-1)), 2) for i in range(len(R))], round(float(100*e[0]), 2), round(float(100*e[-1]), 2)
def scene(l, t, gap, ang=0., W0=6., H0=4.5, a=0., x=3.):
    P = ms.bar(x, H0/2, l, t, ang) if t > 0 else ms.disc(x, H0/2, l/2, 48) if t == 0 else ms.rot(ms.elle(x-l/2, H0/2-l/2, l, -t), ang, (x, H0/2)); P = P if gap is None else ms.drop(P, gap); return ms.scene('x', [[0, 0], [W0, 0], [W0, H0], [0, H0]], [(P, ms.mat(None))], th=0., sh=(0., 0.), a=a, given=[[1., 0., 0.]])
