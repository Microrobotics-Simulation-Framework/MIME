"""can.py: short cylinder (flat ends, round side, two sharp rims) over the plane z = 0, one skin rule; from R10S3D's ball.py (sphere kept as a check).
1/D^2 = shares of the two ends and the side; T's weight has P = D^2 (1 + 1/(q^2 + sig^2)), q = distance to the rim (rim=1), or D^2 (rim=0). Slow flow. u = curl A, A = w (motion + grad phi) + g T + (1 - w) room,
T and phi on STRAIGHT split tetrahedra whose inner corners lie on the sphere; w, g vanish on the TRUE skin. Least dissipation."""
import numpy as np, scipy.linalg as sl, time, json, sys, resource, itertools
from jets import *
import wf
def bodyway(y, C, rim, sig, J_=None):
    """D and P at body places y: numbers (n,3) or three J"""
    R, h = C; x, yy, z = y; F = (x*x+yy*yy-R*R)*(.5/R); G_ = (z*z-h*h)*(.5/h)          # nought on the side, on the ends; both on the rims
    lib = isinstance(x, J); sq = (lambda q: q.sqrt()) if lib else np.sqrt; inv = (lambda q: q.inv()) if lib else (lambda q: 1/q); val = (lambda q: q.v) if lib else (lambda q: q)
    def share(f, t):          # t > 0 over the piece
        r = sq(f*f+t*t); up = val(t) > 0; a = lambda q, m: J(np.where(m, q.v, 1.), np.where(m[:, None], q.g, 0), np.where(m[:, None], q.H, 0)) if lib else np.where(m, q, 1.)
        one = (1+a(t, up)*inv(a(r, up)))*inv(a(f*f, up)); two = inv(a(r*(r-t), ~up)); return J(np.where(up, one.v, two.v), np.where(up[:, None], one.g, two.g), np.where(up[:, None], one.H, two.H))*.5 if lib else np.where(up, one, two)*.5
    q = share(F, -G_)+share(G_, -F); D2 = inv(q); P = D2*(1+inv(F*F+G_*G_+sig*sig)) if rim else D2; return sq(D2), P
PI = np.pi
EX = {.001: (1002.3533268802, 4.6400381652, 3.1379837568), .1: (11.4591572034, 2.2643030354, 1.4548512100), .01: (101.8961723246, 3.4225329664, 2.2407976494), .3: (4.6107197643, 1.7855780821, 1.1925057671), .03: (35.0159091226, 2.8552570059, 1.8401430092)}
SUB = np.array(wf.SUB)
CAN = {((1., 1.), .1, 0.): (326.901, 4.17705, 25.7023), ((1., 1.), .03, 0.): (10006.7, 8.59922, 654.209), ((1., .5), .1, 0.): (326.353, 3.65056, 24.265), ((1., .5), .03, 0.): (10006.1, 8.05787, 651.851)}                                                # (cylinder, gap, tilt): towards, along, turning by bie.py
def octa(n):
    """n^2 facets an octant, mirror-symmetric; canonical keys order the corners"""
    pts, tri = {}, []
    def vid(p):
        k = tuple(np.round(p, 9)+0.); return pts.setdefault(k, len(pts))
    P = lambda i, j: (lambda v: v/np.linalg.norm(v))(np.sin(PI/2*np.array([i, j, n-i-j])/n))
    for sg in itertools.product((1, -1), repeat=3):
        for i in range(n):
            for j in range(n-i):
                t = [P(i, j), P(i+1, j), P(i, j+1)]; tri.append([vid(q*sg) for q in t])
                if i+j < n-1: tri.append([vid(q*sg) for q in (P(i+1, j), P(i+1, j+1), P(i, j+1))])
    return np.array(list(pts)), np.array(tri)
def can(n, m, C, p):
    """8 n^2 facets on the cylinder: rings 0..m on each end (packed to the rim by p), m..n down the side; every ring k has 4 k corners"""
    R, h = C; V, F = octa(n); W = np.zeros_like(V)
    def back(v):
        a = np.arcsin(np.clip(abs(v)/np.linalg.norm(v), 0, 1)); return a
    # find (i, j, k) of each corner again
    look = {}
    for i in range(n+1):
        for j in range(n+1-i): q = np.sin(PI/2*np.array([i, j, n-i-j])/n); look[tuple(np.round(q/np.linalg.norm(q), 7)+0.)] = (i, j, n-i-j)
    g = lambda t: 1-(1-t)**p
    for a, v in enumerate(V):
        i, j, l = look[tuple(np.round(abs(v), 7)+0.)]; k = i+j; f = PI/2*j/k if k else 0.; sg = np.where(v < -1e-12, -1., 1.); rho = R*g(k/m) if k <= m else R; z = h if k <= m else h*g(l/(n-m)); W[a] = sg*np.array([rho*np.cos(f), rho*np.sin(f), z]); W[a][abs(W[a]) < 1e-12] = 0
    return W, F
def foot(y, ax):
    """signed distance to the ellipsoid with half axes ax, and its normal at the foot"""
    a2 = np.array(ax)**2; t = np.maximum(-.5*a2.min(), a2.min()*(np.sqrt((y*y/a2).sum(1))-1))
    for _ in range(60): q = np.array(ax)*y/(t[:, None]+a2); f = (q*q).sum(1)-1; d = -2*(q*q/(t[:, None]+a2)).sum(1); t = np.maximum(t-f/d, -.6*a2.min())
    x = a2*y/(t[:, None]+a2); m = x/a2; l = np.linalg.norm(m, axis=1); return t*l, m/l[:, None]
def free_drag(ax):
    """slow-flow drag (along x, along z) and turning resistance about y of an ellipsoid alone, over 6 pi and 8 pi"""
    from scipy.special import elliprd, elliprf
    a, b, c = np.array(ax)**2; al = [2/3*elliprd(b, c, a), 2/3*elliprd(a, c, b), 2/3*elliprd(a, b, c)]; X = 2*elliprf(a, b, c)
    return 16/6/(X+al[2]*c), 16/6/(X+al[0]*a), 16/8*(a+c)/(3*(a*al[0]+c*al[2]))
class Coat:
    """layers of split tetrahedra on the facets; corner values and slopes, side slopes with mirror-symmetric directions"""
    def __init__(s, n, rad, R, inner=(), axes=(1., 1., 1.), cyl=None):
        V, F = octa(n) if cyl is None else can(n, *cyl); V = V*np.array(axes); s.V0, s.F0 = V, F; nv = len(V); rad = [*inner, *rad]; s.nl = len(rad)-1; X0 = np.concatenate([V*r for r in rad]); X0 = np.r_[X0, np.zeros((1, 3))] if len(inner) else X0
        a = np.round(abs(V), 8); key = np.lexsort((a[:, 2], a[:, 1], a[:, 0])); u, inv = np.unique(a, axis=0, return_inverse=True); rk = inv.ravel()          # equal for mirror images
        T = []; s.col = []
        for f in F:
            f = f[np.argsort(rk[f])]; c = []
            if len(inner): c.append(len(T)); T.append([f[0], f[1], f[2], len(X0)-1])
            for l in range(s.nl):
                b, t = f+l*nv, f+(l+1)*nv; c += [len(T), len(T)+1, len(T)+2]; T += [[b[0], b[1], b[2], t[2]], [b[0], b[1], t[1], t[2]], [b[0], t[0], t[1], t[2]]]
            s.col.append(c)
        s.F0 = np.array([f[np.argsort(rk[f])] for f in F]); s.col = np.array(s.col); s.X0 = X0
        M = wf.Mesh(X0, np.array(T)); s.M = M
        # directions of the side slopes: symmetric under the mirrors, then rebuild
        e = M.E; mid = M.mid; sg = np.where(mid < -1e-9, -1., 1.); A = X0[e[:, 0]]*sg; B = X0[e[:, 1]]*sg; ra = np.round(np.stack([A, B], 1), 8)
        sw = np.array([tuple(q[0]) > tuple(q[1]) for q in ra]); t = np.where(sw[:, None], A-B, B-A); t /= np.linalg.norm(t, axis=1, keepdims=True)
        n1 = np.zeros_like(t)
        for i in range(len(t)):
            z = np.nonzero((abs(A[i]) < 1e-9) & (abs(B[i]) < 1e-9))[0]
            h = np.eye(3)[z[0]] if len(z) else np.cross(t[i], np.eye(3)[abs(t[i]).argmin()]); n1[i] = h/np.linalg.norm(h)
        n2 = np.cross(t, n1); s.n1, s.n2 = n1*sg, n2*sg; build0 = wf.Mesh.build
        def build(m): build0(m)
        # wf.Mesh.build sets its own directions: rotate its two side columns to ours
        for (c1, c2) in [((s.n1*M.n1).sum(1), (s.n1*M.n2).sum(1))]: d1, d2 = (s.n2*M.n1).sum(1), (s.n2*M.n2).sum(1)
        for m in range(6):          # slope along M.n1 = c1 a + d1 b, along M.n2 = c2 a + d2 b
            ed = M.te[:, m]; p, q = M.C[:, :, 16+2*m].copy(), M.C[:, :, 17+2*m].copy()
            M.C[:, :, 16+2*m] = p*c1[ed][:, None]+q*c2[ed][:, None]; M.C[:, :, 17+2*m] = p*d1[ed][:, None]+q*d2[ed][:, None]
        s.R = R; s.nd = 4*M.nv+2*M.ne; s.S = M.S; s.g = M.g                                   # one scalar table: corners 4 each, sides 2 each
        s.C = M.C[:, wf.SUBIDX]                                                             # nt,12,20,28
        s.ids = np.concatenate([(4*M.T[:, :, None]+np.arange(4)).reshape(M.nt, 16), (4*M.nv+2*M.te[:, :, None]+np.arange(2)).reshape(M.nt, 12)], 1)
        s.cst = -(s.g*s.S[:, :, :1]).sum(-1)+np.array([1., 0, 0, 0])                            # barycentrics = g . x + cst
        s.rout = np.min([abs(np.linalg.det(q))/np.linalg.norm(np.cross(q[1]-q[0], q[2]-q[0])) for q in V[F]])
    def mirror(s, ax):
        """partner and sign (for an even scalar) of every number under x_ax -> -x_ax"""
        M = s.M; f = np.ones(3); f[ax] = -1; look = {tuple(np.round(p, 7)+0.): i for i, p in enumerate(s.X0)}; pv = np.array([look[tuple(np.round(p*f, 7)+0.)] for p in s.X0])
        el = {tuple(e): i for i, e in enumerate(M.E)}; pe = np.array([el[tuple(sorted(pv[e]))] for e in M.E]); p = np.zeros(s.nd, int); g = np.ones(s.nd)
        for m in range(4): p[m:4*M.nv:4] = 4*pv+m; g[m:4*M.nv:4] = -1. if m == ax+1 else 1.
        for m, n in enumerate((s.n1, s.n2)): p[4*M.nv+m::2] = 4*M.nv+2*pe+m; q = (n[pe]*n*f).sum(1); assert abs(abs(q)-1).max() < 1e-6, abs(abs(q)-1).max(); g[4*M.nv+m::2] = np.round(q)
        return p, g
    def read(s, t, sub, y):
        """rows value, slope, second slopes (body axes) of the 28 functions of tetrahedron t at y (q,3), pieces sub (q,)"""
        g = s.g[t][sub]; lam = np.einsum('qai,qi->qa', g, y)+s.cst[t][sub]; N, D, H = wf.bern(lam); C = s.C[t][sub]; q = len(y); T = np.zeros((q, 10, 28)); T[:, 0] = np.einsum('qm,qmf->qf', N, C)
        T[:, 1:4] = np.einsum('qmi,qmf->qif', np.einsum('qma,qai->qmi', D, g), C); h = np.einsum('qmab,qai,qbj->qmij', H, g, g, optimize=True)
        for r, (i, j) in enumerate(VO): T[:, 4+r] = np.einsum('qm,qmf->qf', h[..., i, j], C)
        return T
ORD = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
def tens(a, b, c): n = a.shape[1]; return np.stack([np.einsum('qi,qj,qk->qijk', a[i], b[j], c[k], optimize=True).reshape(n, -1) for i, j, k in ORD], 1)
def times(W, T):
    P = np.zeros((len(W.v), 10, 10)); P[:, range(10), range(10)] = W.v[:, None]; P[:, 1:4, 0] = W.g; P[:, 4:, 0] = W.H
    for r, (i, j) in enumerate(VO): P[:, 4+r, 1+j] += W.g[:, i]; P[:, 4+r, 1+i] += W.g[:, j]
    return P@T
# rules on a triangle: 6 points (degree 4), 12 points (degree 6)
def _tri(q):
    if q == 6: o = [(.445948490915965, .223381589678011), (.091576213509771, .109951743655322)]; L = [(1-2*a, a, a, w) for a, w in o]; r = [p for a, b, c, w in L for p in ((a, b, c, w), (b, a, c, w), (b, c, a, w))]
    else:
        r = [p for a, w in ((.249286745170910, .116786275726379), (.063089014491502, .050844906370207)) for b in (1-2*a,) for p in ((b, a, a, w), (a, b, a, w), (a, a, b, w))]
        a, b, w = .310352451033785, .053145049844816, .082851075618374; c = 1-a-b; r += [(*p, w) for p in itertools.permutations((a, b, c))]
    r = np.array(r); return r[:, :3], r[:, 3]/r[:, 3].sum()
DEF = dict(gap=.1, mot='x', n=3, nl=2, l0=.15, l1=.9, hR=.5, flat=1.2, grR=1.6, hz0=None, H=40., sym=1, tilt=0., spin=0., film='phi', pw=2, gw='film', skin='true', na=6, ns=1, sq=.7, nr=3, nm=4, sub=2, band=.6, tau=(1e-12,), drop=1e-10, cond=1, grade=1., spec=0, mat=0., inner=(.5,), own=1, free=0, axes=(1., 1., 1.), a=0., rings=None, cyl=None, m=2, pack=1., rim=1, sig=.05, rsz=.12)
class Form:
    def __init__(s, **kw):
        assert not set(kw)-set(DEF), kw; s.__dict__.update({**DEF, **kw}); s.t0 = time.time(); s.gap = s.H-s.axes[2] if s.free else s.gap; s.c = np.array([0, 0, (s.axes[2] if not s.cyl else s.cyl[0]*np.sin(s.tilt)+s.cyl[1]*np.cos(s.tilt))+s.gap]); assert s.skin == 'table' or s.axes == (1., 1., 1.); s.Rc = max(s.axes)+s.l1
        ca, sa, cb, sb = np.cos(s.spin), np.sin(s.spin), np.cos(s.tilt), np.sin(s.tilt); s.R = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])@np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])   # y_world = R y_body
        s.planes = [] if not s.sym else ([0, 1] if s.tilt == 0 else [1]); assert not (s.sym and s.spin); s.fac = 2.**len(s.planes)
        V, F = octa(s.n); q = V[F]; fl = np.min(abs(np.linalg.det(q))/np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1)); top = (1+s.l1)/fl+1e-6
        if s.axes != (1., 1., 1.):
            b = np.array([(i, j, 8-i-j) for i in range(9) for j in range(9-i)])/8; q = np.einsum('qv,tvi->tqi', b, V[F]*np.array(s.axes)).reshape(-1, 3)
            while foot(q*top, s.axes)[0].min() < s.l1+.01: top *= 1.01
        if s.cyl:
            V, F = can(s.n, s.m, s.cyl, s.pack); b = np.array([(i, j, 8-i-j) for i in range(9) for j in range(9-i)])/8; q = np.einsum('qv,tvi->tqi', b, V[F]).reshape(-1, 3); top = 1.05
            while s.Dn(q*top).min() < s.l1+.01: top *= 1.01
            t = np.linspace(0, PI/2, 400); d = np.stack([np.sin(t), 0*t, np.cos(t)], 1); s.Rc = s.root(d, s.l1).max()+1e-3
        s.nl = len(s.rings)+1 if s.rings else s.nl; u = np.linspace(0, 1, s.nl+1); s.rad = np.r_[1, s.rings, top] if s.rings else top**u; s.B = Coat(s.n, s.rad, s.R, s.inner if s.mat else (), s.axes, (s.m, s.cyl, s.pack) if s.cyl else None)
        r = grow(s.hR, 99., s.grR, s.H, max(s.flat, s.Rc-.7)); s.sx = Spl(np.r_[-r[:0:-1], r]); top = 1+s.c[2]; s.sz = Spl(s.sx.b+s.H) if s.free else Spl(grow(s.hR, 99., s.grR, s.H, top))
        if s.hz0: b = grow(s.hz0, s.hR, 1.5, top); s.sz = Spl(np.r_[b[:-1], top+grow(s.hR, 99., s.grR, s.H-top)])
        s.par(); s.G = G
        if s.skin == 'table':           # the skin as nought of one more split cubic, fed distance and normal of the sphere
            M = s.B.M; x = np.zeros(s.B.nd); dd, m = foot(s.B.X0+1e-300, s.axes); x[0:4*M.nv:4] = dd; x[1:4*M.nv:4], x[2:4*M.nv:4], x[3:4*M.nv:4] = m.T
            m = foot(M.mid, s.axes)[1]; x[4*M.nv::2] = (m*s.B.n1).sum(1); x[4*M.nv+1::2] = (m*s.B.n2).sum(1); s.dF = x
    def Dn(s, y): return bodyway(y.T, s.cyl, 0, 0)[0]
    def first(s, nb): return np.minimum(s.cyl[0]/np.maximum(np.hypot(nb[:, 0], nb[:, 1]), 1e-12), s.cyl[1]/np.maximum(abs(nb[:, 2]), 1e-12))
    def root(s, nb, v):
        lo = s.first(nb); hi = lo+6
        for _ in range(45): r = (lo+hi)/2; k = s.Dn(nb*r[:, None]) < v; lo, hi = np.where(k, r, lo), np.where(k, hi, r)
        return hi
    def par(s):
        px, py = {'z': ([1, -1, -1], [-1, 1, -1]), 'x': ([-1, 1, 1], [-1, 1, -1])}[s.mot]; nx, nz = s.sx.n, s.sz.n; s.red = {}; off = 0; pl = s.planes
        def orbit(n, maps, dead):
            """maps: list of (partner, sign)"""
            I = np.arange(n); cand = [(I, np.ones(n))]
            for p, g in maps: cand += [(p[a], b*g[a]) for a, b in cand]
            z = dead.copy()
            for p, g in cand: z |= (p == I) & (g < 0)
            P = np.stack([c[0] for c in cand]); Gg = np.stack([c[1] for c in cand]); k = P.argmin(0); return np.where(z, -1, P[k, I]), Gg[k, I]
        def put(key, r, g):
            nonlocal off
            u = np.unique(r[r >= 0]); m = np.full(len(r)+1, -1); m[u] = np.arange(len(u))+off; s.red[key] = (np.where(r >= 0, m[r], -1), g); off += len(u)
        I = np.arange(nx*nx*nz); i, j, k = np.unravel_index(I, (nx, nx, nz)); inn = lambda i, n: (i < 2) | (i >= n-2); dead = inn(i, nx) | inn(j, nx) | inn(k, nz)
        mr = {0: np.ravel_multi_index((nx-1-i, j, k), (nx, nx, nz)), 1: np.ravel_multi_index((i, nx-1-j, k), (nx, nx, nz))}; par = {0: px, 1: py}
        for a in range(3): put(('R', a), *orbit(len(I), [(mr[d], np.full(len(I), float(par[d][a]))) for d in pl], dead))
        s.nR = off; nd = s.B.nd; bm = {d: s.B.mirror(d) for d in pl}; z = np.zeros(nd, bool)
        for a in range(3): put(('T', a), *orbit(nd, [(bm[d][0], bm[d][1]*par[d][a]) for d in pl], z))
        s.nT = off-s.nR
        if s.mat:
            for a in range(3): put(('S', a), *orbit(nd, [(bm[d][0], bm[d][1]*par[d][a]) for d in pl], z))
        s.nS = off-s.nR-s.nT
        if s.film == 'phi': put('F', *orbit(nd, [(bm[d][0], bm[d][1]*(-px[0] if d == 0 else -py[1])) for d in pl], z))
        s.nF = off-s.nR-s.nT-s.nS
        if s.film == 'con':
            for a in range(3):
                ok = all(par[d][a] > 0 for d in pl); s.red['C', a] = (np.array([off if ok else -1]), np.ones(1)); off += ok
        s.N = off; s.L = [('U', 2)] if s.mot == 'z' else [('U', 0), ('O', 1)]; s.M = s.N+(0 if s.mat else 2*len(s.L)); s.load = np.zeros((s.N, len(s.L))); s.size = np.zeros(len(s.L))
    def batch(s, y, w, t=None, sub=None, ins=False):
        """points y (from the middle, room axes) in tetrahedron t (None: outside the coat's reach) and one room cell"""
        nq = len(y); Z = np.zeros((nq, 6)); E = [np.eye(3)[[i]*nq] for i in range(3)]; Y = [J(y[:, i], E[i], Z) for i in range(3)]; x = y+s.c; s.npt += nq; s.vol += w.sum()*s.fac; w = w*s.fac
        r = (Y[0]*Y[0]+Y[1]*Y[1]+Y[2]*Y[2]).sqrt(); Tb = None; zw = J(x[:, 2], E[2], Z)
        if t is not None:
            yb = y@s.R; Tb = s.B.read(t, sub, yb)
            if s.R[0, 0] != 1 or s.R[0, 1] != 0:           # to room axes
                Tb[:, 1:4] = np.einsum('ij,qjf->qif', s.R, Tb[:, 1:4]); Tb[:, 4:] = np.einsum('ia,jb,qabf->qijf', s.R, s.R, Tb[:, 4:][:, VI], optimize=True)[:, [a for a, b in VO], [b for a, b in VO]]
        if ins:
            I = s.B.ids[t]; blk = [(np.tensordot(Tb[:, 4:], G[:, k], (1, 1)).transpose(0, 2, 1)*s.mat**.5, *(z[I] for z in s.red['S', k])) for k in range(3)]
            for q, (ty, d) in enumerate(s.L):
                v = np.tile(np.eye(3)[d], (nq, 1)) if ty == 'U' else np.cross(np.eye(3)[d], y); s.size[q] += (w*(v*v).sum(1)).sum()     # the matter's own summed volume and second moment
                for k in range(3): l = np.einsum('q,qi,ij,qjf->f', w, v, EPS[:, :, k], Tb[:, 1:4], optimize=True); i, g = (z[I] for z in s.red['S', k]); m = i >= 0; np.add.at(s.load[:, q], i[m], (l*g)[m])
            return s.put(blk, w, nq)
        if s.skin == 'table' and t is not None: q = Tb@s.dF[s.B.ids[t]]; D = J(q[:, 0], q[:, 1:4], q[:, 4:])
        elif s.cyl: D, PP = bodyway([Y[0]*s.R[0, i]+Y[1]*s.R[1, i]+Y[2]*s.R[2, i] for i in range(3)], s.cyl, s.rim, s.sig)
        else: D = r-1.
        blk = []; rows = 9 if s.a else 6; assert not (s.a and s.mat)
        if t is not None:
            H = D+zw; tt = D*H.inv(); f = 1-step(D, s.l0, s.l1, 5); f2 = 1-step(D, .6*s.l0, .9*s.l1, 5); w1 = f*(1-step(tt, 0., 1., 3)); w2 = f2*(1-step(tt, 0., 1., 5)); wR = 1-w1
            P = (PP if s.pw == 2 else PP.sqrt()) if s.cyl else D*D if s.pw == 2 else D
            gb = f*P*H.inv()*((1-tt)*(1-tt)) if s.gw == 'film' else w1*P
        def add(T, key, ids):
            for k in range(3):
                B = np.tensordot(T[:, 4:], G[:, k], (1, 1)).transpose(0, 2, 1)
                if s.a: B = np.concatenate([B, s.a**.5*np.tensordot(T[:, 1:4], EPS[:, :, k], (1, 1)).transpose(0, 2, 1)], 1)
                blk.append((B, *(z[ids] for z in s.red[key, k])))
        (a, ia), (b, ib), (cc, ic) = s.sx.read(x[:, 0]), s.sx.read(x[:, 1]), s.sz.read(x[:, 2]); T = tens(a, b, cc); ids = np.ravel_multi_index([q.ravel() for q in np.meshgrid(ia, ib, ic, indexing='ij')], (s.sx.n, s.sx.n, s.sz.n))
        add(T if t is None else times(wR, T), 'R', ids); one = np.ones(1)
        def vec(A):
            B = np.zeros((nq, rows, 1))
            for k in range(3):
                if A[k] is not None:
                    B[:, :6, 0] += A[k].H@G[:, k].T
                    if s.a: B[:, 6:, 0] += s.a**.5*A[k].g@EPS[:, :, k].T
            return B
        if t is not None:
            I = s.B.ids[t]; 
            if s.own: add(times(gb, Tb), 'T', I)
            if s.mat: add(times(w1, Tb), 'S', I)
            if s.film == 'phi':
                Hw = w1.H[:, VI]; HF = Tb[:, 4:][:, VI]; gF = Tb[:, 1:4]; B = np.zeros((nq, rows, 28)); dU = np.einsum('ijk,qjl,qkf->qilf', EPS, Hw, gF, optimize=True)+np.einsum('ijk,qj,qklf->qilf', EPS, w1.g, HF, optimize=True)
                for rr, (i, l) in enumerate(VO): B[:, rr] = .5*SC[rr]*(dU[:, i, l]+dU[:, l, i])
                if s.a: B[:, 6:] = s.a**.5*np.einsum('ijk,qj,qkf->qif', EPS, w1.g, gF, optimize=True)
                blk.append((B, *(z[I] for z in s.red['F'])))
            if s.film == 'con':
                for k in range(3): blk.append((vec([w1 if i == k else None for i in range(3)]), *s.red['C', k]))
            for v in range(0 if s.mat else 2):
                W = w2 if v else w1
                for q, (ty, d) in enumerate(s.L):
                    A = [None]*3
                    if ty == 'U': XX = [Y[0], Y[1], Y[2]+1.] if v else Y; i, j = (d+1)%3, (d+2)%3; A[i] = -.5*W*XX[j]; A[j] = .5*W*XX[i]
                    else: A[d] = -.5*W*(r*r-1.*bool(v))
                    blk.append((vec(A), np.array([s.N+v*len(s.L)+q]), one))
        s.put(blk, w, nq)
    def put(s, blk, w, nq):
        rows = blk[0][0].shape[1]; ids = np.concatenate([b[1] for b in blk]); sg = np.concatenate([b[2] for b in blk]); keep = np.nonzero(ids >= 0)[0]
        B = np.concatenate([b[0] for b in blk], 2).reshape(nq*rows, -1); o = keep[np.argsort(ids[keep], kind='stable')]; u, st = np.unique(ids[o], return_index=True)
        B = B[:, o]*sg[o]*np.repeat(np.sqrt(w), rows)[:, None]
        if len(u) < len(o): B = np.add.reduceat(B, st, axis=1)
        s.nfun = max(s.nfun, len(u)); s.K[np.ix_(u, u)] += B.T@B
    def grouped(s, y, w, t, sub, ins):
        x = y+s.c; q = [np.clip(np.searchsorted(b, x[:, i], 'right')-1, 0, len(b)-2) for i, b in enumerate((s.sx.b, s.sx.b, s.sz.b))]; key = np.where(ins, -(t+2), ((t+1)*1000+q[0])*1000000+q[1]*1000+q[2])
        o = np.argsort(key, kind='stable'); st = np.nonzero(np.diff(np.r_[-10**15, key[o]]))[0]
        for a, b in zip(st, np.r_[st[1:], len(o)]):
            for c in range(a, b, 400): k = o[c:min(b, c+400)]; tt = t[k[0]]; s.batch(y[k], w[k], None if tt < 0 else tt, sub[k], ins[k[0]])
    def rays(s, N, W, f):
        """unit directions N (room axes) with weights W inside facet f's cone: pieces, room planes and fade ends cut every ray"""
        B = s.B; col = B.col[f]; g = B.g[col].reshape(-1, 4, 3); c = B.cst[col].reshape(-1, 4); nb = N@s.R; al = np.einsum('kai,qi->qka', g, nb); K = len(g)
        with np.errstate(divide='ignore', invalid='ignore'): q = -c/al
        lo = np.where(al > 1e-13, q, -1e9).max(2); hi = np.where(al < -1e-13, q, 1e9).min(2); bad = ((abs(al) <= 1e-13) & (c < -1e-11)).any(2) | (hi-lo < 1e-11); lo = np.where(bad, 9e9, lo); hi = np.where(bad, 9e9, hi)
        rb = s.Rc+s.band; end = np.where(N[:, 2] < -1e-9, np.minimum(s.c[2]/np.maximum(-N[:, 2], 1e-9), rb), rb); cut = [lo, hi]
        for i, b in enumerate((s.sx.b, s.sx.b, s.sz.b)):
            b = b-s.c[i]; b = b[abs(b) < rb]
            with np.errstate(divide='ignore'): cut.append(np.clip(np.nan_to_num(b/N[:, i:i+1], nan=9e9, posinf=9e9, neginf=-9e9), -9e9, 9e9))
        start = np.ones(len(N)); skin0 = start; far = np.full(len(N), 1+s.l1); near = np.full(len(N), 1+s.l0)
        if s.cyl: start = s.first(nb); skin0 = start; near, far = s.root(nb, s.l0), s.root(nb, s.l1)
        if s.skin == 'table':
            def F(r):
                k = ((lo <= r[:, None]+1e-12) & (hi >= r[:, None]-1e-12)).argmax(1); v = np.zeros((len(r), 2)); y = nb*r[:, None]
                for tt in np.unique(k//12): m = k//12 == tt; q_ = B.read(col[tt], k[m] % 12, y[m])@s.dF[B.ids[col[tt]]]; v[m, 0] = q_[:, 0]; v[m, 1] = (q_[:, 1:4]*nb[m]).sum(1)
                return v
            def root(v0, r):
                for _ in range(8): v = F(r); r = np.clip(r-(v[:, 0]-v0)/v[:, 1], np.sort(np.where(bad, 9e9, lo), 1)[:, 0], np.where(bad, -9e9, hi).max(1))
                return r
            g0 = 1/np.sqrt(((nb/np.array(s.axes))**2).sum(1)); start = root(0., g0); skin0 = start; near = root(s.l0, g0+s.l0); far = root(s.l1, g0+s.l1); s.off = max(s.off, abs(start-g0).max())
        if s.mat: start = np.zeros(len(N)); cut.append(skin0[:, None])
        cut += [near[:, None], far[:, None], end[:, None], start[:, None]]; C = np.sort(np.clip(np.concatenate(cut, 1), start[:, None], np.maximum(end, start)[:, None]), 1); d = np.diff(C, axis=1); q, j = np.nonzero(d > 1e-10)
        a, h = C[q, j], d[q, j]; m = a+h/2; inn = m < far[q]; k = np.full(len(q), -1); L = (lo[q] <= m[:, None]) & (hi[q] >= m[:, None]); assert L[inn].any(1).all(), 'a point outside every piece'; k[inn] = L[inn].argmax(1)
        x, wx = gl(s.nr); r = (a[:, None]+h[:, None]*x); w = W[q][:, None]*h[:, None]*wx*r*r*(1-s.chi(r)); y = N[q][:, None]*r[..., None]; t = np.where(k >= 0, col[np.maximum(k, 0)//12], -1); rep = lambda v: np.repeat(v, s.nr)
        s.grouped(y.reshape(-1, 3), w.ravel(), rep(t), rep(np.maximum(k, 0) % 12), rep(m < skin0[q]))
    def chi(s, r): q = np.clip((r-s.Rc)/s.band, 0, 1); return np.clip(q**4*(35-84*q+70*q*q-20*q**3), 0, 1)
    def points(s):
        lam, wt = _tri(s.na); sm = max(np.sqrt(2*s.gap), .02); nad = np.array([0, 0, -1.])
        def split(T, lv):
            m = T.mean(0); m = m/np.linalg.norm(m); U = T/np.linalg.norm(T, axis=1)[:, None]; size = max(np.linalg.norm(U[i]-U[j]) for i, j in ((0, 1), (1, 2), (0, 2))); ang = max(np.arccos(np.clip(m@nad, -1, 1))-.6*size, 0)
            ok = size <= s.sq*max(sm, ang)+1e-9
            if s.cyl: ok &= size <= s.sq*max(s.rsz, abs(np.arccos(min(1, abs((m@s.R)[2])))-np.arctan(s.cyl[0]/s.cyl[1]))-.6*size)+1e-9
            if lv <= 0 and ok: return [T]
            a, b, c = T; p, q, r = (a+b)/2, (b+c)/2, (a+c)/2; return [z for t in ((a, p, r), (p, b, q), (r, q, c), (p, q, r)) for z in split(np.array(t), lv-1)]
        for f, F in enumerate(s.B.F0):
            T = s.B.V0[F]@s.R.T; m = T.mean(0)
            if any(m[d] < -1e-9 for d in s.planes): continue
            if any((T[:, d] < -1e-7).any() for d in s.planes): raise ValueError('facet over a mirror')
            Q = np.array(split(T, s.ns)); p = np.einsum('qv,tvi->tqi', lam, Q); dt = abs(np.linalg.det(Q))/2; r = np.linalg.norm(p, axis=2); W = wt*dt[:, None]/r**3; N = p/r[..., None]; N = N.reshape(-1, 3); W = W.ravel()
            for a in range(0, len(N), 300): s.rays(N[a:a+300], W[a:a+300], f)
        s.npb = s.npt
        bx = [b[b > -1e-9] if d in s.planes else b for d, b in ((0, s.sx.b), (1, s.sx.b))]+[s.sz.b]; cx = lambda b, c: (np.maximum(np.maximum(b[:-1]-c, c-b[1:]), 0), np.maximum(abs(b[:-1]-c), abs(b[1:]-c))); (lx, ux), (ly, uy), (lz, uz) = [cx(bx[d], s.c[d]) for d in range(3)]
        for i, j, k in itertools.product(*[range(len(b)-1) for b in bx]):
            if ux[i]**2+uy[j]**2+uz[k]**2 <= s.Rc**2: continue
            ne = lx[i]**2+ly[j]**2+lz[k]**2 < (s.Rc+s.band)**2; m = s.sub if ne else 1; g_, w_ = gl(s.nm if ne else 4); sx, sy, sz = (np.linspace(b[q], b[q+1], m+1) for b, q in zip(bx, (i, j, k)))
            for a, b, c in itertools.product(range(m), repeat=3):
                x = np.stack([z.ravel() for z in np.meshgrid(*(q[z]+(q[z+1]-q[z])*g_ for q, z in ((sx, a), (sy, b), (sz, c))), indexing='ij')], 1); w = np.einsum('i,j,k->ijk', w_, w_, w_).ravel()*(sx[1]-sx[0])*(sy[1]-sy[0])*(sz[1]-sz[0])
                y = x-s.c
                if ne: w = w*s.chi(np.linalg.norm(y, axis=1)); q = w > 0; y, w = y[q], w[q]
                if len(w): s.batch(y, w)
    def build(s):
        s.K = np.zeros((s.M, s.M)); s.npt = s.nfun = 0; s.vol = 0.; s.off = 0.; s.points(); assert np.isfinite(s.K).all(), 'not finite'; s.tb = time.time()-s.t0
        s.volabs = s.vol-((2*s.H)**2*(s.sz.b[-1])-(0 if s.mat else 4*PI/3*np.prod(s.axes) if not s.cyl else 2*PI*s.cyl[0]**2*s.cyl[1])); return s
    def solve(s):
        K, N, nl = s.K, s.N, len(s.L); d = np.diag(K)[:N].copy(); ok = np.nonzero(d > s.drop*np.median(d[d > 0]))[0]; s.nu = len(ok); s.nk = [int(((ok >= a) & (ok < b)).sum()) for a, b in ((0, s.nR), (s.nR, s.nR+s.nT), (s.nR+s.nT+s.nS, N), (s.nR+s.nT, s.nR+s.nT+s.nS))]
        q = 1/np.sqrt(d[ok]); b = K[np.ix_(ok, np.arange(N, s.M))]*q[:, None]; KL = K[N:, N:].copy(); b = s.load[ok]/s.size*q[:, None] if s.mat else b; A = K[np.ix_(ok, ok)]; del s.K, K; A *= q; A *= q[:, None]; out = {}; from scipy.sparse.linalg import eigsh, LinearOperator as LO
        if s.spec: e = sl.eigvalsh(A); out['spectrum'] = ' '.join(f'{v:.1e}' for v in e[[0, 1, 2, 5, 10, 20, 50, 100, 200, 500, -1]])+' below '+str({k: int((e < e[-1]*10.**-k).sum()) for k in range(5, 14)})
        old = 0.
        for tau in s.tau:
            A2 = A.copy() if len(s.tau) > 1 else A; A2[range(s.nu), range(s.nu)] += tau
            top = eigsh(LO(A2.shape, matvec=lambda v: A2@v, dtype=float), k=1, which='LA', tol=1e-3, return_eigenvectors=False)[0] if s.cond else 0
            try: c, lo = sl.cho_factor(A2.T, lower=True, overwrite_a=True, check_finite=False)
            except np.linalg.LinAlgError as err: out[f'{tau:g}'] = 'not positive: '+str(err); continue
            if s.cond: l = 1/np.sort(eigsh(LO(A2.shape, matvec=lambda v: sl.cho_solve((c, lo), v, check_finite=False), dtype=float), k=4, which='LA', tol=1e-3, return_eigenvectors=False))[::-1]; cn = f'{top/l[0]:.1e} (four lowest '+' '.join(f'{v:.1e}' for v in l)+')'
            else: cn = '-'
            if s.mat: Mb = b.T@sl.cho_solve((c, lo), b, check_finite=False); out[f'{tau:g}'] = (np.linalg.inv(Mb), np.linalg.inv(Mb), cn); continue
            x = -sl.cho_solve((c, lo), b[:, :nl], check_finite=False); out[f'{tau:g}'] = (KL[:nl, :nl]+b[:, :nl].T@x, KL[nl:, :nl]+b[:, nl:].T@x, cn)
        return out
def run(**kw):
    s = Form(**kw).build(); o = s.solve(); e = ({(.1, 1280.): 248.57738, (.01, 1280.): 373.55647, (.1, 12800.): 2088.4825, (.01, 12800.): 2502.751}.get((s.gap, s.a), 1.), 1., 1.) if s.a else CAN.get((s.cyl, s.gap, round(s.tilt, 3)), (1., 1., 1.)) if s.cyl else free_drag(s.axes) if s.free or s.axes != (1., 1., 1.) else EX.get(s.gap, (1., 1., 1.)); n = {'U': 6*PI, 'O': 8*PI}; nm = {('U', 2): 'towards', ('U', 0): 'along', ('O', 1): 'turning'}
    print(f'== {json.dumps(kw)}\n   unknowns {s.nu} (room {s.nk[0]}, T {s.nk[1]}, phi {s.nk[2]}, matter {s.nk[3]}) facets {8*s.n**2} rings {np.round(s.rad, 2)} points {s.npt} ({s.npb} body) functions {s.nfun} volume off {s.volabs:.1e} skin off {s.off:.1e} build {s.tb:.0f} s all {time.time()-s.t0:.0f} s mem {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.2f} GiB')
    for k, v in o.items():
        if isinstance(v, str): print('  ', k, v); continue
        r = []
        for i, l in enumerate(s.L): q = e[{('U', 2): 0, ('U', 0): 1, ('O', 1): 2}[l]]; a, b = v[0][i, i]/n[l[0]], v[1][i, i]/n[l[0]]; r.append(f'{nm[l]} {a:.5f} ({100*(a/q-1):+.3f} %) second {100*(b/q-1):+.3f} %')
        print(f'   tau {k}: '+' | '.join(r)+f' | condition {v[2]}')
    sys.stdout.flush(); return s, o
if __name__ == '__main__':
    g = [[]]
    for a in sys.argv[1:]: g[-1].append(a) if a != '--' else g.append([])
    for q in g[1:] or [[]]:
        kw = dict(a.split('=', 1) for a in g[0]+q); run(**{k: (v if k in ('mot', 'film', 'gw', 'skin') else eval(v)) for k, v in kw.items()})
