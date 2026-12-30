"""The joined form in 3-D, one step. Same rules as seats/r8joi/pub/form.py (plane, frozen 30 Dec 02:45 UTC), read in space.
Speed = curl A, A = three parts in the room's axes, each made of the same functions. Every surface k (a part of a body's face, or a wall) has a smooth way d_k (average of 1/r^4 over it). In the water
  A = sum over bodies' parts H(s_k) S(place_k) + H grad phi (phi: splines of the room; no flow inside the body) + functions that are 0 with slope 0 on every surface
  still functions = splines of the room x {U = 1 - sum H;  missed place V = sum H (x - place), 3;  near each surface share^3 (d - L(1 - e^(-d/L))), lengths L}
S = the body's six rigid motions and, if it is soft, its own splines on its rest lattice. Rigid = the six motions only."""
import math, time, tempfile, numpy as np, numba as nb, scipy.linalg as la
from avg3 import averages, seen
from points3 import points, dirs
HI = np.array([[4, 7, 8], [7, 5, 9], [8, 9, 6]]); PAIR = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
SET = dict(w=1., D=2., ratio=5., lift=1e-5, part=2., own=.5, eta=.7, ng=6, span=2., wfull=0, knots=1, face=1., line=0, deep=1, tau=.2, wl=1, lay=1, mis=1, grad=1, cut=0, fine=1.)
opt = dict(cache=True, nogil=True)
# ---------------------------------------------------------------- jets: value, 3 slopes, 6 second slopes (xx yy zz xy xz yz) x points
def mul(a, b):
    o = np.empty(np.broadcast(a, b).shape); o[0] = a[0]*b[0]; o[1:4] = a[1:4]*b[0]+a[0]*b[1:4]
    for i, j in PAIR: n = HI[i, j]; o[n] = a[n]*b[0]+a[1+i]*b[1+j]+a[1+j]*b[1+i]+a[0]*b[n]
    return o
def comp(a, f, g, h):
    o = np.empty_like(a); o[0] = f; o[1:4] = g*a[1:4]
    for i, j in PAIR: n = HI[i, j]; o[n] = h*a[1+i]*a[1+j]+g*a[n]
    return o
def one(n, v=1.): j = np.zeros((10, n)); j[0] = v; return j
def places(x): J = np.zeros((3, 10, len(x))); J[:, 0] = x.T; J[[0, 1, 2], [1, 2, 3]] = 1; return J
def inv(e): return comp(e, 1/e[0], -1/e[0]**2, 2/e[0]**3)
# ---------------------------------------------------------------- numba: splines x factors
@nb.njit(**opt)
def ends(u, n, wall, v, ix):                       # four live cubic splines (value, slopes per h) and their numbers 0 .. n+2 (centre + 1)
    i = min(max(int(math.floor(u)), 0), n-1); t = u-i; s = 1-t
    v[0, 0] = s*s*s/6; v[0, 1] = (3*t*t*t-6*t*t+4)/6; v[0, 2] = (3*s*s*s-6*s*s+4)/6; v[0, 3] = t*t*t/6
    v[1, 0] = -s*s/2; v[1, 1] = (3*t*t-4*t)/2; v[1, 2] = -(3*s*s-4*s)/2; v[1, 3] = t*t/2
    v[2, 0] = s; v[2, 1] = 3*t-2; v[2, 2] = 3*s-2; v[2, 3] = t
    for a in range(4):
        ix[a] = i+a
        if wall:                                   # value and slope 0 at both ends: the spline next to a wall takes in the two that would not be
            for e, g in ((1, 1), (n+1, -1)):
                if i+a == e:
                    ix[a] = e+g
                    for l in range(3): v[l, a] *= -.5
                elif i+a == e-g: ix[a] = e+g
@nb.njit(**opt)
def jm(a, b, o):
    o[0] = a[0]*b[0]
    for i in range(1, 4): o[i] = a[i]*b[0]+a[0]*b[i]
    o[4] = a[4]*b[0]+2*a[1]*b[1]+a[0]*b[4]; o[5] = a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]; o[6] = a[6]*b[0]+2*a[3]*b[3]+a[0]*b[6]
    o[7] = a[7]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[7]; o[8] = a[8]*b[0]+a[1]*b[3]+a[3]*b[1]+a[0]*b[8]; o[9] = a[9]*b[0]+a[2]*b[3]+a[3]*b[2]+a[0]*b[9]
@nb.njit(**opt)
def push(T, X, o):                                 # T: jet in rest place -> room; X (3, 10): jets of the rest place
    o[0] = T[0]
    for i in range(1, 4): o[i] = T[1]*X[0, i]+T[2]*X[1, i]+T[3]*X[2, i]
    for n, i, j in ((4, 1, 1), (5, 2, 2), (6, 3, 3), (7, 1, 2), (8, 1, 3), (9, 2, 3)):
        o[n] = T[4]*X[0, i]*X[0, j]+T[5]*X[1, i]*X[1, j]+T[6]*X[2, i]*X[2, j]+T[7]*(X[0, i]*X[1, j]+X[0, j]*X[1, i])+T[8]*(X[0, i]*X[2, j]+X[0, j]*X[2, i])+T[9]*(X[1, i]*X[2, j]+X[1, j]*X[2, i])+T[1]*X[0, n]+T[2]*X[1, n]+T[3]*X[2, n]
@nb.njit(**opt)
def fill3(x, lo, h, nn, wall, fac, use, off, num, mark, cols, G, f0, Xr, rest):
    """one lattice at the points of one group: every live spline x every factor -> local columns. rest: the lattice stands in rest places Xr (3, q, 10)"""
    nq = len(x); f = f0; v = np.zeros((3, 3, 4)); ix = np.zeros((3, 4), np.int64); T = np.zeros(10); p = np.zeros(10); o = np.zeros(10); my, mz = nn[1]+3, nn[2]+3
    for q in range(nq):
        on = False
        for k in range(len(use)):
            z = fac[use[k], q]
            if z[0] != 0 or z[4] != 0 or z[5] != 0 or z[6] != 0: on = True
        if not on: continue
        for d in range(3): ends(((Xr[d, q, 0] if rest else x[q, d])-lo[d])/h, nn[d], wall[d], v[d], ix[d])
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    g = (ix[0, a]*my+ix[1, b])*mz+ix[2, c]; x0, x1, x2 = v[0, 0, a], v[0, 1, a]/h, v[0, 2, a]/h/h; y0, y1, y2 = v[1, 0, b], v[1, 1, b]/h, v[1, 2, b]/h/h; z0, z1, z2 = v[2, 0, c], v[2, 1, c]/h, v[2, 2, c]/h/h
                    T[0] = x0*y0*z0; T[1] = x1*y0*z0; T[2] = x0*y1*z0; T[3] = x0*y0*z1; T[4] = x2*y0*z0; T[5] = x0*y2*z0; T[6] = x0*y0*z2; T[7] = x1*y1*z0; T[8] = x1*y0*z1; T[9] = x0*y1*z1
                    if rest: push(T, Xr[:, q], p)
                    else: p[:] = T
                    for k in range(len(use)):
                        z = fac[use[k], q]
                        if z[0] == 0 and z[4] == 0 and z[5] == 0 and z[6] == 0: continue
                        i = num[off[k]+g]
                        if i < 0: continue
                        j = mark[i]
                        if j < 0: j = f; mark[i] = f; cols[f] = i; f += 1; G[:, :, j] = 0.
                        jm(z, p, o)
                        for l in range(9): G[l, q, j] += o[1+l]
    return f
@nb.njit(**opt)
def rows(G, f, wv, wu, B):
    """scalar functions -> weighted rows (3 stretch, 3 shear, 3 speed) of the three parts, columns 3 j + m"""
    nq = G.shape[1]
    for q in range(nq):
        a, b, c = wv[q]*math.sqrt(2.), wv[q], wu[q]; r = 9*q
        for j in range(f):
            x, y, z, xx, yy, zz, xy, xz, yz = G[0, q, j], G[1, q, j], G[2, q, j], G[3, q, j], G[4, q, j], G[5, q, j], G[6, q, j], G[7, q, j], G[8, q, j]; k = 3*j
            B[r, k] = 0.; B[r+1, k] = a*yz; B[r+2, k] = -a*yz; B[r+3, k] = b*xz; B[r+4, k] = -b*xy; B[r+5, k] = b*(zz-yy); B[r+6, k] = 0.; B[r+7, k] = c*z; B[r+8, k] = -c*y; k += 1
            B[r, k] = -a*xz; B[r+1, k] = 0.; B[r+2, k] = a*xz; B[r+3, k] = -b*yz; B[r+4, k] = b*(xx-zz); B[r+5, k] = b*xy; B[r+6, k] = -c*z; B[r+7, k] = 0.; B[r+8, k] = c*x; k += 1
            B[r, k] = a*xy; B[r+1, k] = -a*xy; B[r+2, k] = 0.; B[r+3, k] = b*(yy-xx); B[r+4, k] = b*yz; B[r+5, k] = -b*xz; B[r+6, k] = c*y; B[r+7, k] = -c*x; B[r+8, k] = 0.
@nb.njit(**opt)
def swirl(G, f, H, wv, wu, B, k0):
    """the family H grad phi: speed = grad H x grad phi"""
    nq = G.shape[1]; M = ((3, 6, 7), (6, 4, 8), (7, 8, 5)); u = np.zeros(3); g = np.zeros((3, 3)); a = np.zeros(3); b = np.zeros(3); da = np.zeros((3, 3)); db = np.zeros((3, 3))
    for q in range(nq):
        for i in range(3):
            a[i] = H[q, 1+i]
            for l in range(3): da[i, l] = H[q, 1+M[i][l]]
        s, e, c = wv[q]*math.sqrt(2.), wv[q], wu[q]; r = 9*q
        for j in range(f):
            for i in range(3):
                b[i] = G[i, q, j]
                for l in range(3): db[i, l] = G[M[i][l], q, j]
            for i in range(3):
                m, n = (i+1) % 3, (i+2) % 3; u[i] = a[m]*b[n]-a[n]*b[m]
                for l in range(3): g[i, l] = da[m, l]*b[n]+a[m]*db[n, l]-da[n, l]*b[m]-a[n]*db[m, l]
            k = k0+j; B[r, k] = s*g[0, 0]; B[r+1, k] = s*g[1, 1]; B[r+2, k] = s*g[2, 2]; B[r+3, k] = e*(g[0, 1]+g[1, 0]); B[r+4, k] = e*(g[0, 2]+g[2, 0]); B[r+5, k] = e*(g[1, 2]+g[2, 1]); B[r+6, k] = c*u[0]; B[r+7, k] = c*u[1]; B[r+8, k] = c*u[2]
@nb.njit(parallel=True, cache=True)
def put(buf, ptr, I, o, k):                        # K[I, I] += k, upper part only; I[o] sorted; element (i, j) stands at ptr[i] + j
    n = len(o)
    for a in nb.prange(n):
        p = ptr[I[o[a]]]; s = k[o[a]]
        for b in range(a, n): buf[p+I[o[b]]] += s[o[b]]
@nb.njit(parallel=True, cache=True)
def scale(buf, ptr, d):
    for i in nb.prange(len(d)):
        for j in range(i, len(d)): buf[ptr[i]+j] *= d[i]*d[j]
class Tri:
    """a symmetric matrix kept as rows from the diagonal block on (half the memory), factored in place, K = R'R"""
    def __init__(s, n, b=1500):
        s.n = n; s.a = np.r_[np.arange(0, n, b), n]; o = 0; s.ptr = np.zeros(n, np.int64); s.o = []
        for p, q in zip(s.a[:-1], s.a[1:]): s.o.append(o); s.ptr[p:q] = o+np.arange(q-p)*(n-p)-p; o += int((q-p)*(n-p))
        s.buf = np.zeros(o)
    def row(s, k): p, q = s.a[k], s.a[k+1]; return s.buf[s.o[k]:s.o[k]+(q-p)*(s.n-p)].reshape(q-p, s.n-p)
    def diag(s): return s.buf[s.ptr+np.arange(s.n)]
    def copy(s): t = object.__new__(Tri); t.n, t.a, t.ptr, t.o, t.buf = s.n, s.a, s.ptr, s.o, s.buf.copy(); return t
    def factor(s):
        for k in range(len(s.o)):
            A = s.row(k); p, q = s.a[k], s.a[k+1]
            for j in range(k):
                R = s.row(j)[:, p-s.a[j]:]
                for c in range(0, s.n-p, 6000): A[:, c:c+6000] -= R[:, :q-p].T@R[:, c:c+6000]
            c, info = la.lapack.dpotrf(np.triu(A[:, :q-p]), lower=0, overwrite_a=0, clean=1)
            if info: return p+info
            A[:, :q-p] = c
            if q < s.n: A[:, q-p:] = la.blas.dtrsm(1., c, A[:, q-p:], trans_a=1)
        return 0
    def down(s, b):
        y = b.copy()
        for k in range(len(s.o)):
            A = s.row(k); p, q = s.a[k], s.a[k+1]; y[p:q] = la.solve_triangular(A[:, :q-p], y[p:q], trans='T', check_finite=False)
            if q < s.n: y[q:] -= A[:, q-p:].T@y[p:q]
        return y
    def up(s, b):
        y = b.copy()
        for k in reversed(range(len(s.o))):
            A = s.row(k); p, q = s.a[k], s.a[k+1]; y[p:q] = la.solve_triangular(A[:, :q-p], y[p:q]-(A[:, q-p:]@y[q:] if q < s.n else 0), check_finite=False)
        return y
# ---------------------------------------------------------------- the ways
def ball(x, b, eta):
    """closed form of the averages over a sphere: smooth way and average place"""
    y = places(x-b.c); r2 = sum(mul(v, v) for v in y); R = b.R; q = r2[0]; d = comp(r2, (q-R*R)/2/R, .5/R*np.ones_like(q), 0*q); p = np.sqrt(q)
    # foot = c + y m(rho), m = (rho^2 + R^2)/(2 rho^2) - (rho^2 - R^2)^2 ln((rho+R)/(rho-R))/(4 R rho^3), as a function of q = rho^2
    l = np.log((p+R)/(p-R)); lq = -R/(p*(q-R*R)); lqq = R*(3*q-R*R)/(2*p**3*(q-R*R)**2); a = (q-R*R)**2/(4*R)*q**-1.5; aq = (q-R*R)/(4*R)*(2*q**-1.5-1.5*(q-R*R)*q**-2.5); aqq = (2*q**-1.5-6*(q-R*R)*q**-2.5+3.75*(q-R*R)**2*q**-3.5)/(4*R)
    m = comp(r2, .5+R*R/2/q-a*l, -R*R/2/q**2-aq*l-a*lq, R*R/q**3-aqq*l-2*aq*lq-a*lqq); o = np.array([mul(v, m) for v in y]); o[:, 0] += b.c[:, None]; return d, o, None, None
def panels(x, b, eta, pat):
    W, N, c = averages(np.ascontiguousarray(x), b.half, b.Rad or 0., b.c, np.ascontiguousarray(b.Q), pat, 4., eta, 3 if b.rigid else 18); W = W.T; iw = inv(W); v = W[0]/np.pi; d = comp(W, v**-.5, -.5*v**-1.5/np.pi, .75*v**-2.5/np.pi**2); m = 3 if b.rigid else 18; A = np.array([mul(N[:, j].T, iw) for j in range(m)]); foot = A[:3]; foot[:, 0] += x.T
    if b.rigid: return d, foot, None, None
    C = []
    for k in range(3):
        g = A[6+k].copy(); F = A[9+3*k:12+3*k]
        for i in range(3): g[1+i] += F[i][0]
        for i, j in PAIR: g[HI[i, j]] += F[i][1+j]+F[j][1+i]
        C.append(g)
    return d, foot, A[3:6], np.array(C)
def rest(b, x):                                    # rest place with slopes, the body's true map; x: points, or for a box also places given as jets
    if x.ndim == 3: y = x.copy(); y[:, 0] -= b.c[:, None]; return np.einsum('ik,iln->kln', b.Q, y)
    n = len(x); y = (x-b.c)@b.Q; J = np.zeros((3, 10, n))
    for k in range(3): J[k, 0] = y[:, k]; J[k, 1:4] = b.Q[:, k][:, None]
    if b.Rad:
        u, z = J[0], one(n, b.Rad)-J[2]; r2 = mul(u, u)+mul(z, z); r = comp(r2, r2[0]**.5, .5*r2[0]**-.5, -.25*r2[0]**-1.5); a, c = u[0], z[0]; q = r2[0]; o = np.zeros((10, n)); o[0] = np.arctan2(a, c); fa, fb = c/q, -a/q; faa, fab = -2*a*c/q**2, (a*a-c*c)/q**2
        for i in range(3): o[1+i] = fa*u[1+i]+fb*z[1+i]
        for i, j in PAIR: o[HI[i, j]] = faa*u[1+i]*u[1+j]+fab*(u[1+i]*z[1+j]+u[1+j]*z[1+i])-faa*z[1+i]*z[1+j]+fa*u[HI[i, j]]+fb*z[HI[i, j]]
        J = np.array([b.Rad*o, J[1], one(n, b.Rad)-r])
    return J
def pats(b, h, part, hole=None):
    """face pieces of a box or bent sheet, cut in parts of `part` cells along its first axis. hole (axis, sign, lo, hi): the piece of a face that a welded body covers is no surface"""
    hf = b.half; n = max(1, math.ceil(2*hf[0]/(part*h)-.25)) if part else 1; cut = np.linspace(-hf[0], hf[0], n+1); m = [max(1, math.ceil(v/.5)) for v in hf]; o = []
    for k in range(n):
        p = []
        for a in range(3):
            i, j = (a+1) % 3, (a+2) % 3; L = [np.linspace(-hf[c], hf[c], 2*m[c]+1) if hf[c] > .3 else np.array([-hf[c], hf[c]]) for c in (i, j)]
            for c, q in ((i, 0), (j, 1)):
                if c == 0: v = L[q]; L[q] = np.unique(np.r_[cut[k], v[(v > cut[k]+1e-9) & (v < cut[k+1]-1e-9)], cut[k+1]])
            for sg in (-1, 1):
                if a == 0 and k != (0 if sg < 0 else n-1): continue
                M = L; cov = lambda *z: False
                if hole and hole[0] == a and hole[1] == sg:
                    lo, hi = hole[2:]; M = [np.unique(np.round(np.r_[v, [t for t in (lo[c], hi[c]) if v[0] < t < v[-1]]], 12)) for v, c in zip(L, (i, j))]; cov = lambda u, v: lo[i] < u < hi[i] and lo[j] < v < hi[j]
                p += [[a, sg, M[0][u], M[0][u+1], M[1][v], M[1][v+1]] for u in range(len(M[0])-1) for v in range(len(M[1])-1) if not cov(.5*(M[0][u]+M[0][u+1]), .5*(M[1][v]+M[1][v+1]))]
        if p: o.append(np.array(p, float))
    return o
def weld(b, c):                                    # what of b's face the welded box c covers
    r = b.Q.T@(c.c-b.c); a = int(np.argmin(abs(abs(r)-b.half-c.half))); assert abs(b.Q-c.Q).max() < 1e-9 and abs(abs(r[a])-b.half[a]-c.half[a]) < 1e-6; return a, int(np.sign(r[a])), r-c.half, r+c.half
def pushj(T, X):                                   # jets T of a function of a place, X (3, 10, n) the place's jets -> jets in the room
    o = np.empty_like(T); o[0] = T[0]
    for i in range(1, 4): o[i] = sum(T[1+k]*X[k, i] for k in range(3))
    for i, j in PAIR: n = HI[i, j]; o[n] = sum(T[HI[k, l]]*X[k, 1+i]*X[l, 1+j] for k in range(3) for l in range(3))+sum(T[1+k]*X[k, n] for k in range(3))
    return o
def gap(k, ds, w):
    """s of surface k: 0 on it, 1 on every other surface and from the coat's end w on -> H(s) and 1/(1 + 2 s)"""
    d = ds[k]; a = np.maximum(d[0], 1e-300); S = one(d.shape[1], w**-4.); d4 = comp(d, a**4, 4*a**3, 12*a**2)
    for j, e in enumerate(ds):
        if j != k: q = d+e; v = q[0]; q = comp(q, v**-4, -4*v**-5, 20*v**-6); S = S+q-mul(d4, mul(S, q))
    v = S[0]; r = mul(d, comp(S, v**.25, .25*v**-.75, -.1875*v**-1.75)); on = r[0] < 1; e = np.minimum(r[0], 1); b = 1+2*e
    return comp(r, (1-e)**2*b, -6*e*(1-e)*on, (12*e-6)*on)*on, comp(r, 1/b, -2/b**2, 8/b**3)
def motions(p, c):
    """potentials of the six rigid motions at places p (3 jets) about c: half e x r (push e), - r.r/2 e (turn about e) -> (6, 3, 10, n)"""
    r = p.copy(); r[:, 0] -= c[:, None]; n = p.shape[2]; o = np.zeros((6, 3, 10, n)); q = -.5*sum(mul(v, v) for v in r)
    for i in range(3): j, k = (i+1) % 3, (i+2) % 3; o[i, j] = -.5*r[k]; o[i, k] = .5*r[j]; o[3+i, i] = q
    return o
def ridge(b, d):
    """rest places along the twelve edges of a box or bent sheet, at most d apart"""
    if b.shape == 'ball': return np.zeros((0, 3))
    o = []
    for a in range(3):
        t = np.linspace(-1, 1, math.ceil(2*b.half[a]/d)+1)
        for i in (-1, 1):
            for j in (-1, 1): q = np.zeros((len(t), 3)); q[:, a] = t; q[:, (a+1) % 3] = i; q[:, (a+2) % 3] = j; o.append(q*b.half)
    return np.concatenate(o)
def closeness(S, i, y, n, h0):
    """log of 1/c, told apart up to h0. 1/c^2 = 3/(2 pi) x integral over walls and other bodies of max(0, n.r)/r^5 (c = the gap before a parallel wall)"""
    o = np.full(len(y), h0**-2.)
    for a in range(3):
        for sg, L in ((-1., 0.), (1., S.room[a])): d = np.maximum(sg*(L-y[:, a]), 1e-9); m = sg*n[:, a]; o += np.interp(m, MU, FM)/d**2
    for j, b in enumerate(S.bodies):
        if j != i and b.shape != 'ball': o += 1.5/np.pi*seen(np.ascontiguousarray(y), np.ascontiguousarray(n), b.half, b.Rad or 0., b.c, np.ascontiguousarray(b.Q), np.concatenate(pats(b, 1., 0)), .7)
    return .5*np.log(o)
def _fm():                                         # a whole plane seen from height 1 by a face whose outward normal makes cosine m with the way to it
    m = np.linspace(-1, 1, 81); t, w = np.polynomial.legendre.leggauss(60); c = (t+1)/2; w = w/2; f = (np.arange(240)+.5)*2*np.pi/240; s = np.sqrt(1-c*c); return m, np.array([1.5/np.pi*np.sum(w[:, None]*2*np.pi/240*c[:, None]*np.maximum(0, v*c[:, None]+math.sqrt(1-v*v)*s[:, None]*np.cos(f))) for v in m])
MU, FM = _fm()
def marks(S, i, h, h0, tau):
    """places of body i's face that need functions of size h: within h/2 along the face it turns, or its closeness changes, by over tau (an edge: the edge itself is marked). -> rest places (ball: places about its middle)"""
    b = S.bodies[i]; o = []; d = h/3
    if b.shape == 'ball':
        m = max(4, math.ceil(b.R*1.6/d)); g = (np.arange(m)+.5)*2/m-1; T = np.stack([v.ravel() for v in np.meshgrid(g, g)], 1); u = np.concatenate([dirs(a, sg, T) for a in range(3) for sg in (-1, 1)])
        if h/2/b.R > tau: return u*b.R
        l = closeness(S, i, b.c+b.R*u, u, h0); v = np.cross(u, np.eye(3)[abs(u).argmin(1)]); v /= np.linalg.norm(v, axis=1)[:, None]; w = np.cross(u, v); on = np.zeros(len(u), bool); q = h/2/b.R
        for k in range(8): z = math.cos(q)*u+math.sin(q)*(math.cos(k*np.pi/4)*v+math.sin(k*np.pi/4)*w); on |= abs(closeness(S, i, b.c+b.R*z, z, h0)-l) > tau
        return u[on]*b.R
    o.append(ridge(b, h/4)); hf = b.half
    for a in range(3):
        j, k = (a+1) % 3, (a+2) % 3; nj, nk = [max(1, math.ceil(2*hf[c]/d)) for c in (j, k)]; p, r = np.meshgrid((np.arange(nj)+.5)/nj*2-1, (np.arange(nk)+.5)/nk*2-1, indexing='ij'); q = np.zeros((p.size, 3)); q[:, j] = p.ravel()*hf[j]; q[:, k] = r.ravel()*hf[k]
        for sg in (-1, 1):
            q[:, a] = sg*hf[a]; e = np.zeros((1, 3)); e[0, a] = sg*1e-4
            f = lambda q: (lambda y, z: closeness(S, i, y, (z-y)/np.linalg.norm(z-y, axis=1)[:, None], h0))(b.fwd(q), b.fwd(q+e)); l = f(q); on = np.zeros(len(q), bool)
            for dj, dk in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                z = q.copy(); z[:, j] += dj*h/2; z[:, k] += dk*h/2; ok = (abs(z[:, j]) <= hf[j]) & (abs(z[:, k]) <= hf[k])
                if ok.any(): on[ok] |= abs(f(z[ok])-l[ok]) > tau
            o.append(q[on].copy())
    return np.concatenate(o)
def alive(L, y):
    lo, h, n, wall, _ = L; i = np.clip(np.floor((y-lo)/h).astype(int), 0, n-1); i = np.unique(i, axis=0); m = np.zeros(n+3, bool)
    for t in np.ndindex(4, 4, 4): j = i+np.array(t); m[j[:, 0], j[:, 1], j[:, 2]] = True
    return m.ravel()
# ---------------------------------------------------------------- the form
class Form:
    def __init__(s, S, h, **o):
        s.o = o = {**SET, **o}; s.S, s.h, s.room, s.al = S, h, S.room, S.al; s.b = S.bodies; s.w, s.D = o['w']*h, o['D']*h; s.surf = []; s.lat = []; s.fam = []; s.n0 = 0
        s.boss = list(range(len(s.b))); hole = [None]*len(s.b)      # welded bodies are one body: one set of motions (the first one's), one gradient family
        for i, j in S.d.get('welds', []): s.boss[j] = i; hole[i], hole[j] = weld(s.b[i], s.b[j]), weld(s.b[j], s.b[i])
        for i, b in enumerate(s.b):
            if b.shape == 'ball': s.surf.append((i, None))
            else: s.surf += [(i, p) for p in pats(b, h, o['part'], hole[i])]
        s.nb = len(s.surf); s.Ls = [.5*h] if o['lay'] else []; top = 1.5*s.al**-.5 if s.al else 9.
        while s.Ls and (s.Ls[-1] > .11*h or s.Ls[-1] > top): s.Ls.append(s.Ls[-1]/o['ratio'])
        cells = np.round(s.room/h).astype(int); assert abs(cells*h-s.room).max() < 1e-9; z = np.zeros(3)
        def lattice(lo, h, n, wall, rest=-1): s.lat.append((np.array(lo, float), float(h), np.array(n, np.int64), wall, rest)); return len(s.lat)-1
        still, free = lattice(z, h, cells, True), lattice(z, h, cells, False)
        def fam(l, fac, top, kind=0, live=None): n = int(np.prod(s.lat[l][2]+3)); s.fam.append((l, fac, s.n0, n, top, kind, live)); s.n0 += n
        # factors: 0 = U, 1..3 = V, 4.. = layers (surface, length), then H of each body (gradient family)
        fam(still, 0, 1/h)
        for c in range(3): o['mis'] and fam(free, 1+c, h)
        s.Z = [(k, L) for k in range(s.nb+(6 if o['wl'] else 0)) for L in s.Ls]
        for j, (k, L) in enumerate(s.Z):
            l = free
            if k >= s.nb: a = (k-s.nb)//2; l = lattice(z, h, cells, tuple(c != a and not o['wfull'] for c in range(3)))      # along a wall: still at the walls beside it
            fam(l, 4+j, h/min(L, h)**2)
        s.nf = 4+len(s.Z)
        for i in range(len(s.b)): o['grad'] and s.boss[i] == i and fam(free, s.nf+i, h**-3., 1)
        s.tail = {s.boss[i]: i for i, b in enumerate(s.b) if s.boss[i] != i}; s.soft = [i for i, b in enumerate(s.b) if not b.rigid]; s.restlat = {}
        for i in s.soft: b = s.b[i]; hb = o['own']*h; s.restlat[i] = l = lattice(-b.half, hb, np.maximum(1, np.ceil(2*b.half/hb-1e-9)).astype(int), False, i); fam(l, -1, b.ratio/hb, 2)
        # halvings, one law: a function of size h/2^l stands where it is live at a marked place (see marks)
        s.live_at = []
        for l in range(1, int(o['deep'])+1):
            hl = h/2**l; q = [marks(S, i, hl, h, o['tau']) for i in range(len(s.b))]; E = [b.fwd(z) if b.shape != 'ball' else b.c+z for b, z in zip(s.b, q)]; s.marked = getattr(s, 'marked', [])+[[len(z) for z in q]]
            if not sum(map(len, q)): break
            a = lattice(z, hl, cells*2**l, True); fam(a, 0, 1/hl, 0, alive(s.lat[a], np.concatenate(E))); a = lattice(z, hl, cells*2**l, False)
            for i in range(len(s.b)): y = np.concatenate([e for j, e in enumerate(E) if s.boss[j] == i]+[np.zeros((0, 3))]); o['grad'] and len(y) and fam(a, s.nf+i, hl**-3., 1, alive(s.lat[a], y))
            for i in s.soft: b = s.b[i]; hb = o['own']*hl; a_ = lattice(-b.half, hb, np.maximum(1, np.ceil(2*b.half/hb-1e-9)).astype(int), False, i); fam(a_, -1, b.ratio/hb, 2, alive(s.lat[a_], q[i]))
            c = np.clip(np.floor(np.concatenate(E)/hl).astype(int), 0, cells*2**l-1); m = np.zeros(cells*2**l, bool); c = np.unique(c, axis=0)
            for t in np.ndindex(5, 5, 5): k = np.clip(c+np.array(t)-2, 0, cells*2**l-1); m[k[:, 0], k[:, 1], k[:, 2]] = True      # room cells where functions of this size live: the points rule reads them
            s.live_at.append((hl, m))
        s.num = np.full(s.n0, -1, np.int64)
        for f in s.fam: v = np.arange(f[2], f[2]+f[3]); s.num[f[2]:f[2]+f[3]] = v if f[6] is None else np.where(f[6], v, -1)
    def still(s, j, p):
        """beside a rigid piece j of the same body the soft functions start still: square of the way to it (0 inside)"""
        b = s.b[j]; y = p[:, 0].T; d = panels(y, b, s.o['eta'], np.concatenate(pats(b, s.h, 0)))[0]; d = mul(d, d); d[:, b.inside(y)] = 0; return pushj(d, p)
    def ways(s, x):
        rd = [(ball(x, s.b[i], 0) if p is None else panels(x, s.b[i], s.o['eta'], p)) for i, p in s.surf]; ds = [r[0] for r in rd]
        for a in range(3):
            for sg, L in ((1., 0.), (-1., s.room[a])): z = np.zeros((10, len(x))); z[0] = sg*(x[:, a]-L); z[1+a] = sg; ds.append(z)
        return rd, ds
    def water(s, x):
        """-> factors (nf + bodies, n, 10); motions' potentials (bodies, 6, 3, 10, n); for soft bodies the parts (H, rest place read)"""
        n = len(x); rd, ds = s.ways(x); X = places(x); F = np.zeros((s.nf+2*len(s.b), 10, n)); F[0] = one(n); A = np.zeros((len(s.b), 6, 3, 10, n)); R = []
        for k, (i, _) in enumerate(s.surf):
            H, g = gap(k, ds, s.w); _, foot, RX, C = rd[k]; p = np.array([f+mul(a-f, g) for a, f in zip(X, foot)]); F[0] -= H; F[s.nf+s.boss[i]] += H
            for c in range(3): F[1+c] += mul(H, X[c]-p[c])
            t = s.boss[i]; m = motions(p, s.b[t].c)
            for q in range(6):
                for c in range(3): A[t, q, c] += mul(H, m[q, c])
            if t in s.tail: R.append((s.tail[t], mul(H, s.still(t, p)), rest(s.b[s.tail[t]], p)))
            elif not s.b[i].rigid: R.append((i, H, np.array([a+mul(c-a, g) for a, c in zip(RX, C)])))
        if s.Z:
            iv = [inv(d) for d in ds]; T = inv(sum(iv)); zz = {}
            for j, (k, L) in enumerate(s.Z):
                d = ds[k]; e = d[0]
                if k not in zz: z = mul(iv[k], T); q = np.clip(1-(e/s.D)**2, 0, None); zz[k] = mul(mul(z, mul(z, z)), comp(d, q**3, -6*e/s.D**2*q*q, -6/s.D**2*q*q+24*e*e/s.D**4*q))
                y = e/L; v = np.exp(-y); F[4+j] = mul(zz[k], comp(d, e+L*np.expm1(-y), -np.expm1(-y), v/L))
        F[np.abs(F) < 1e-15] = 0; nb_ = len(s.b); F[s.nf+nb_:, 0] = np.any(F[s.nf:s.nf+nb_] != 0, 1); return F, A, R      # last: 1 where a body's H lives (phi itself goes in without H)
    def groups(s, x, lab, most=500):
        """points by cell of the room, at most `most` a group, one label a group"""
        c = np.minimum((x/s.h).astype(int), np.round(s.room/s.h).astype(int)-1); k = (lab+1)*10**9+((c[:, 0]*1000+c[:, 1])*1000+c[:, 2]); o = np.argsort(k, kind='stable'); e = np.flatnonzero(np.diff(k[o]))+1; g = []
        for q in np.split(o, e): g += np.array_split(q, math.ceil(len(q)/most))
        return g
    def scan(s, x, lab, do, block=24000):
        """do(points' numbers, factors, motions, rests) for each group"""
        G = s.groups(x, lab); i = 0
        while i < len(G):
            j, n = i, 0
            while j < len(G) and n < block and lab[G[j][0]] == lab[G[i][0]]: n += len(G[j]); j += 1
            q = np.concatenate(G[i:j]); l = lab[q[0]]; t = time.time()
            if l < 0: F, A, R = s.water(x[q])
            else:
                b = s.b[l]; F = np.zeros((s.nf+2*len(s.b), 10, len(q))); A = np.zeros((len(s.b), 6, 3, 10, len(q))); t = s.boss[l]; A[t] = motions(places(x[q]), s.b[t].c); R = [(l, s.still(t, places(x[q])) if t != l else one(len(q)), rest(b, x[q]))]
            F = np.ascontiguousarray(F.transpose(0, 2, 1)); R = [(b, np.ascontiguousarray(H.T), np.ascontiguousarray(X.transpose(0, 2, 1))) for b, H, X in R]; s.tm['ways'] += time.time()-t; a = 0
            for g in G[i:j]: k = slice(a, a+len(g)); a += len(g); do(g, F[:, k], A[..., k], [(b, H[k], X[:, k]) for b, H, X in R])
            i = j
    def live(s, x, lab):
        """number the functions the points reach"""
        hit = np.zeros(s.n0); mark = np.full(s.n0, -1, np.int64); cols = np.zeros(40000, np.int64); s.tm = dict(ways=0., fill=0., prod=0., put=0.); s.G = np.zeros((9, 500, 5000)); s.mark = mark; s.cols = cols
        def do(g, F, A, R): f, e = s.functions(x[g], F, R); c = cols[:e]; np.maximum.at(hit, c, abs(s.G[3:9, :len(g), :e]).max((0, 1)))
        s.scan(x, lab, do); ok = np.zeros(s.n0, bool)
        for l, _, a, n, *_ in s.fam: v = hit[a:a+n]; ok[a:a+n] = v > 1e-9*v.max()
        kd = np.zeros(s.n0, int)
        for f in s.fam: kd[f[2]:f[2]+f[3]] = f[5]
        s.nm = 6*len(s.b); g = np.flatnonzero(ok & (kd == 1)); a = np.flatnonzero(ok & (kd != 1)); s.num[:] = -1; s.num[g] = np.arange(len(g)); s.num[a] = len(g)+np.arange(len(a)); s.ng = len(g); s.N = s.nm+s.ng+3*len(a); s.mark = np.full(len(g)+len(a), -1, np.int64); s.top = np.ones(s.N); s.who = np.zeros(s.N, int); s.top[:s.nm] = 1.; s.who[:s.nm] = np.repeat(np.arange(len(s.b)), 6)+1
        s.count = {}
        for l, fc, a0, n, t, k, _ in s.fam:
            v = s.num[a0:a0+n]; v = v[v >= 0]; j = s.nm+v if k == 1 else (s.nm+s.ng+3*(v-s.ng)[:, None]+np.arange(3)).ravel(); s.top[j] = t; s.who[j] = 0 if k == 0 else fc-s.nf+1 if k == 1 else s.lat[l][4]+1; q = 'U' if fc == 0 else 'V' if 0 < fc < 4 else 'grad' if k == 1 else 'own' if k == 2 else 'layer' if s.Z[fc-4][0] < s.nb else 'wall'; s.count[q] = s.count.get(q, 0)+len(j)
    def functions(s, x, F, R):
        """local columns: first the gradient family (f of them), then all others"""
        e = 0; f = 0; X0 = np.zeros((3, 1, 10))
        for kind in (1, 0):
            for l, L in enumerate(s.lat):
                fm = [z for z in s.fam if z[0] == l and z[5] == kind]
                if fm: e = fillw(x, L, F, np.array([z[1]+kind*len(s.b) for z in fm]), np.array([z[2] for z in fm]), s.num, s.mark, s.cols, s.G, e, X0, False)
            if kind == 1: f = e
        for i, H, X in R:
            for l, L in enumerate(s.lat):
                if L[4] == i: z = [z for z in s.fam if z[0] == l][0]; e = fillw(x, L, H[None], np.zeros(1, np.int64), np.array([z[2]]), s.num, s.mark, s.cols, s.G, e, X, True)
        s.mark[s.cols[:e]] = -1; return f, e
    def build(s, x, w, lab):
        N = s.N; s.K = Tri(N); nl = len(s.S.names); s.F = np.zeros((N, nl)); s.nfun = [0, 0, 0]; mu = s.S.mu(lab); rho = s.S.rho(lab); s.vol = {int(l): float(w[lab == l].sum()) for l in np.unique(lab)}; nb_ = len(s.b); jold = [j for j, n in enumerate(s.S.names) if n == 'old']
        def do(g, F, A, R):
            t = time.time(); nq = len(g); f, e = s.functions(x[g], F, R); wv, wu = np.sqrt(mu[g]*w[g]), np.sqrt(np.maximum(rho[g], 1e-300)*w[g]); on = [i for i in range(nb_) if np.any(A[i])]; nm = 6*len(on); nc = nm+f+3*(e-f); B = np.zeros((9*nq, nc)); G = s.G
            for a, i in enumerate(on):             # rigid motions: three parts of A given as jets
                for m in range(3): Q = np.zeros((9*nq, 18)); T = np.ascontiguousarray(A[i, :, m, 1:].transpose(1, 2, 0)); rows(T, 6, wv, wu, Q); B[:, 6*a:6*a+6] += Q[:, m::3]
            if f:
                for i in range(nb_):
                    q = np.flatnonzero(s.gw[s.cols[:f]] == i)
                    if len(q): T = np.zeros((9*nq, len(q))); swirl(np.ascontiguousarray(G[:, :nq, q]), len(q), F[s.nf+i], wv, wu, T, 0); B[:, nm+q] = T
            rows(G[:, :nq, f:], e-f, wv, wu, B[:, nm+f:]); I = np.concatenate([np.arange(6)+6*i for i in on]+[s.nm+s.cols[:f], (s.nm+s.ng+3*(s.cols[f:e]-s.ng)[:, None]+np.arange(3)).ravel()]).astype(np.int64); s.nfun[0] += nc*nq; s.nfun[1] += nq; s.nfun[2] = max(s.nfun[2], nc); t1 = time.time(); s.tm['fill'] += t1-t
            k = B.T@B; t2 = time.time(); s.tm['prod'] += t2-t1; put(s.K.buf, s.K.ptr, I, np.argsort(I), k); s.tm['put'] += time.time()-t2; l = lab[g[0]]
            for j in (range(nl) if l >= 0 else jold):
                v = s.S.force(j, x[g], lab[g])
                if np.any(v): c = np.zeros(9*nq); c.reshape(nq, 9)[:, 6:] = v*(w[g]/wu)[:, None]; s.F[I, j] += B.T@c
        s.gw = s.who[s.nm:s.nm+s.ng]-1               # whose gradient family
        s.scan(x, lab, do)
        for i, b in enumerate(s.b):
            if not b.rigid: continue
            for j in range(nl): s.F[6*i:6*i+6, j] += s.S.resultant(j, i)
            if b.rho: k = np.zeros((6, 6)); k[:3, :3] = b.rho*b.vol*np.eye(3); k[3:, 3:] = b.rho*b.J; put(s.K.buf, s.K.ptr, np.arange(6)+6*i, np.arange(6), k)
        return s
    def again(s):
        """a matrix too large to keep twice in memory waits on disk between two sizes of the helper term"""
        if not hasattr(s, 'disk'): s.disk = tempfile.TemporaryFile(); s.K.buf.tofile(s.disk); s.dg = np.sqrt(s.K.diag())
        else: s.disk.seek(0); s.disk.readinto(memoryview(s.K.buf).cast('B'))
        return s.K
    def solve(s, lift=1.):
        """one helper term: (share)^2 of the rubbing each function would do in the open"""
        K = s.K; N = s.N; e = lift*s.o['lift']; s.keep or hasattr(s, 'disk') or s.again(); dg = np.sqrt(K.diag()) if s.keep else s.dg; s.warn = []; tries = 0
        while True:
            t = e*np.sqrt(s.top); d = 1/np.maximum(dg, t); L = K.copy() if s.keep else s.again(); scale(L.buf, L.ptr, d); L.buf[L.ptr+np.arange(N)] += (t*d)**2; info = L.factor()
            if info == 0: break
            tries += 1
            if tries > 4: raise ValueError('the factor stops at number %d of %d, helper %.0e' % (info, N, e))
            s.warn.append('helper %.0e too small' % e); e *= 10
        y = L.down(d[:, None]*s.F); s.c = d[:, None]*L.up(y); s.P = y.T@y; s.lifted = e; return s
def fillw(x, L, F, use, off, num, mark, cols, G, e, X, rest):
    lo, h, n, wall, _ = L; wall = wall if isinstance(wall, tuple) else (wall,)*3; return fill3(x, lo, h, n, np.array(wall), F, use.astype(np.int64), off.astype(np.int64), num, mark, cols, G, e, X, rest)
LAST = {}
def solve(S, cell, lift=1., keep=1, count=0, **o):
    """count = 1: also counts steps of an iterative solve (bench3)"""
    t0 = time.time(); key = (S.name, cell, tuple(sorted(o.items())))
    if LAST.get('key') != key:                     # the same equations serve every size of the helper term
        LAST.clear(); f = Form(S, cell, **o); x, w, lab, rep = points(f); t1 = time.time(); f.live(x[::7], lab[::7]); t2 = time.time(); f.keep = bool(keep) and f.N < 32000; print('numbers', f.N, f.count, 'points', len(x), flush=True); f.build(x, w, lab); r = np.prod(S.room)-sum(b.vol for b in S.bodies if b.rigid); f.npt = len(x); f.t = time.time()-t0
        f.rep = dict(count=f.count, marked=getattr(f, 'marked', []), vol_off=float(sum(f.vol.values())-r), shell=rep, tm={k: round(v, 1) for k, v in f.tm.items()}, funcs=round(f.nfun[0]/f.nfun[1]), most=f.nfun[2], t_points=round(t1-t0, 1), t_live=round(t2-t1, 1)); print(f.rep, flush=True); LAST.update(key=key, f=f)
    f = LAST['f']; t3 = time.time(); f.solve(lift); t4 = time.time(); out = dict(P=f.P, n=int(f.N), pts=f.npt, t_setup=round(f.t, 1), t_solve=round(t4-t3, 1), stored=len(f.K.buf), warn=f.warn, form=f)
    if count and f.keep:
        import bench3, scipy.sparse as sp
        r = [sp.triu(sp.csr_matrix(f.K.row(k)), 0) for k in range(len(f.K.o))]; K = sp.vstack([sp.hstack([sp.csr_matrix((m.shape[0], f.N-m.shape[1])), m]) for m in r]).tocsr(); q = bench3.steps(K, f.F, f.who, f.o['lift']**2*lift**2, kinds=('diag', 'split')); out['steps'] = {k: q[k] for k in ('diag', 'split')}; out['stored'] = q['stored_matrix']; print(q, flush=True)
    return out
