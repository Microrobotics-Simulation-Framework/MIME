"""g2.py: slow and inertial flow round discs in a box; stream function on a square spline grid and on one ring grid per disc, joined by weights that sum to one."""
import numpy as np, scipy.sparse as sp, math, time
from scipy.interpolate import BSpline, PPoly
# --- jets in (x, y, t): channels 1, x, y, t, xx, xy, yy, xt, yt
PR = ((4, 1, 1), (5, 1, 2), (6, 2, 2), (7, 1, 3), (8, 2, 3))
def mul(a, b):
    c = [a[0]*b[0]]+[a[i]*b[0]+a[0]*b[i] for i in (1, 2, 3)]; return np.array(c+[a[k]*b[0]+a[i]*b[j]+a[j]*b[i]+a[0]*b[k] for k, i, j in PR])
def comp(f0, f1, f2, a): return np.array([f0]+[f1*a[i] for i in (1, 2, 3)]+[f2*a[i]*a[j]+f1*a[k] for k, i, j in PR])
def inv(a): v = 1/a[0]; return comp(v, -v*v, 2*v**3, a)
def root(a): v = np.sqrt(a[0]); return comp(v, .5/v, -.25/v**3, a)
def const(c, n): z = np.zeros((9, n)); z[0] = c; return z
def S(t):  # step, C2
    t = np.clip(t, 0, 1); return t**3*(10-15*t+6*t*t), 30*t*t*(1-t)**2, 60*t*(1-t)*(1-2*t)
def IS(t): t = np.clip(t, 0, 1); return t**4*(2.5-3*t+t*t)
class Tab:  # cubic splines on given knots as a table of polynomials
    def __init__(s, x, per=False):
        s.x = np.asarray(x, float); n = len(x)-1; s.n = n; s.per = per; h = s.x
        k = np.r_[[h[0]]*3, h, [h[-1]]*3] if not per else np.r_[h[-4:-1]-(h[-1]-h[0]), h, h[1:4]+(h[-1]-h[0])]
        s.nf = n if per else n+3; s.c = np.zeros((n, 4, 4))
        for f in range(n+3):
            c = np.zeros(n+3); c[f] = 1; p = PPoly.from_spline(BSpline(k, c, 3))
            for i in range(max(0, f-3), min(n, f+1)): s.c[i, f-i] = p.c[::-1, i+3]
    def __call__(s, x, i=None):
        L = s.x[-1]-s.x[0]
        if s.per: x = s.x[0]+np.mod(x-s.x[0], L)
        if i is None: i = np.clip(np.searchsorted(s.x, x, 'right')-1, 0, s.n-1)
        d = (x-s.x[i])[:, None]; c = s.c[i]; f = i[:, None]+np.arange(4)
        if s.per: f = f % s.nf
        return f, c[..., 0]+d*(c[..., 1]+d*(c[..., 2]+d*c[..., 3])), c[..., 1]+d*(2*c[..., 2]+3*d*c[..., 3]), 2*c[..., 2]+6*d*c[..., 3]
class Disc:
    def __init__(s, R, L, nt, ne, dl=.5, b0=.5, grow=1.): s.R, s.L, s.nt, s.ne, s.dl, s.b0 = R, L, nt, ne, dl, b0; s.T = Tab(np.linspace(0, 2*np.pi, nt+1), True); k = np.r_[0, np.cumsum(grow**np.arange(ne))]; s.E = Tab(k/k[-1])
def gl(n): x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2
class Prob:
    """discs: list of Disc; box (0,0)-(bx,by), cell h; form 'F2' or 'F1' (ring functions without weight)"""
    def __init__(s, discs, h=.05, box=(8., 6.), qr=4, ql=5, form='F2', sub=1):
        s.sub, s.owner, s.cut = sub, None, False
        s.slope = form == 'F3s'; form = form[:2]; s.D, s.h, s.box, s.qr, s.ql, s.form = discs, h, box, qr, ql, form; s.nx, s.ny = int(round(box[0]/h)), int(round(box[1]/h)); s.X, s.Y = Tab(np.linspace(0, box[0], s.nx+1)), Tab(np.linspace(0, box[1], s.ny+1))
        s.nr = s.X.nf*s.Y.nf; s.off = []; o = s.nr
        for d in discs: s.off.append(o); o += d.nt*d.E.nf
        s.oc = o; o += len(discs); s.og = o; o += 3*len(discs); s.N = o; ok = np.ones(o, bool)
        r = np.arange(s.nr).reshape(s.X.nf, s.Y.nf); ok[r[:2].ravel()] = ok[r[-2:].ravel()] = ok[r[:, :2].ravel()] = ok[r[:, -2:].ravel()] = False
        for d, q in zip(discs, s.off): e = np.arange(d.nt*d.E.nf).reshape(d.nt, d.E.nf); ok[q+e[:, :2].ravel()] = False
        s.ok = ok; s.kill = np.zeros(o, bool)      # kill: planted removal
        x, w = gl(4); f, v, v1, v2 = s.X(np.r_[x, x, x, x]*h+4*h, None); s.el = None
    # pose: list of (cx, cy, phi); rate: list of (vx, vy, om)
    def geo(s, x, k, pose, rate):  # jets of theta, eta, X, Y seen from disc k
        d = s.D[k]; c, v = pose[k], rate[k]; n = len(x[0]); X = const(x[0]-c[0], n); X[1] = 1; X[3] = -v[0]; Y = const(x[1]-c[1], n); Y[2] = 1; Y[3] = -v[1]
        r2 = mul(X, X)+mul(Y, Y); r = root(r2); q = r2[0]; a, b = X[0], Y[0]; fx, fy = -b/q, a/q; fxx, fxy, fyy = 2*a*b/q**2, (b*b-a*a)/q**2, -2*a*b/q**2
        th = np.array([np.arctan2(b, a)-c[2], fx, fy, -v[0]*fx-v[1]*fy-v[2], fxx, fxy, fyy, -v[0]*fxx-v[1]*fxy, -v[0]*fxy-v[1]*fyy]); l = const(d.L, n); ri = inv(r); ex, ey = mul(X, ri), mul(Y, ri)
        for j, o in enumerate(s.D):
            if j == k or s.form == 'F3': continue
            Dx, Dy = pose[j][0]-c[0], pose[j][1]-c[1]; jx, jy = const(Dx, n), const(Dy, n); jx[3], jy[3] = rate[j][0]-v[0], rate[j][1]-v[1]
            p = mul(ex, jx)+mul(ey, jy); q = mul(p, p)-mul(jx, jx)-mul(jy, jy); q[0] += o.R**2; m = (p[0] > 0) & (q[0] > 1e-9)
            m[m] = p[0][m]-np.sqrt(q[0][m])-d.R < d.L*(1+d.dl)
            if m.any(): z = p[:, m]-root(q[:, m]); z[0] -= d.R; z /= d.L; t = (z[0]-1+d.dl)/(2*d.dl); s0, s1, _ = S(t); g = comp(z[0]-2*d.dl*IS(t), 1-s0, -s1/(2*d.dl), z); g *= d.L; l[:, m] = mul(l[:, m], g)/d.L
        e = r.copy(); e[0] -= d.R; return th, mul(e, inv(l)), X, Y, l[0], e
    def wj(s, eta, b0=.5): g = 1/(1-b0); t = (eta[0]-b0)*g; a, b, c = S(t); return comp(a, g*b, g*g*c, eta)
    def rows(s, x, pose, rate, own=None, side=None):
        """all functions at points x; returns csr pattern + data of the channels, and the weights (room, disc 0, ...)"""
        n = len(x[0]); K = len(s.D); G = [s.geo(x, k, pose, rate) for k in range(K)]; W = [s.wj(g[1], d.b0) for g, d in zip(G, s.D)]; s.dj = [g[5] for g in G]; one = const(1., n)
        if s.form == 'F1': wr = W[0].copy(); [wr := mul(wr, w) for w in W[1:]]; V = None
        else:
            wr = W[0]
            for w in W[1:]: wr = mul(wr, w)
            V = s.split(W, one)
        sh = [wr[0]]+[v[0] for v in (V or s.split(W, one))]; P, C, A = [], [], []
        def add(pt, col, J): P.append(pt.ravel()); C.append(col.ravel()); A.append(J.reshape(9, -1)[[1, 2, 4, 5, 6, 7, 8]])
        def tens(t0, t1, jx, jy, W, m, base, nf):   # product of two 1-D tables times a weight jet
            f, a, a1, a2 = t0; g, b, b1, b2 = t1; q = len(f); i = np.repeat(np.arange(4), 4); j = np.tile(np.arange(4), 4)
            jx, jy, W = jx[:, :, None], jy[:, :, None], (W[:, :, None] if W is not None else None)
            J = mul(comp(a[:, i], a1[:, i], a2[:, i], jx), comp(b[:, j], b1[:, j], b2[:, j], jy)); J = mul(J, W) if W is not None else J
            add(np.repeat(m, 16), base+f[:, i]*nf+g[:, j], J)
        m = np.flatnonzero(wr[0] > 0)
        if len(m):
            xj, yj = const(x[0][m], len(m)), const(x[1][m], len(m)); xj[1] = 1; yj[2] = 1; tens(s.X(x[0][m]), s.Y(x[1][m]), xj, yj, wr[:, m], m, 0, s.Y.nf)
        for k in range(K):
            th, eta, X, Y, _, _ = G[k]; d = s.D[k]; v = V[k] if V else None; m = np.flatnonzero((v[0] > 0) if V else (eta[0] < 1))
            if not len(m): continue
            tens(d.T(th[0][m]), d.E(np.clip(eta[0][m], 0, 1)), th[:, m], eta[:, m], None if V is None else v[:, m], m, s.off[k], d.E.nf)
            if V is None: v = one-W[k]; v = v if K == 1 else mul(v, one+sum(W[j] for j in range(K) if j != k))/2      # rigid data in F1: same split of one
            q = mul(X, X)+mul(Y, Y); o = np.ones(len(m), int)
            for col, f in ((s.oc+k, one), (s.og+3*k, Y), (s.og+3*k+1, -X), (s.og+3*k+2, -q/2)): add(m, o*col, mul(f[:, m], v[:, m]))
        if s.slope and K == 2:      # the thin film's exact profile for the walls' slopes: zero value and slope on both discs, gone where either ring fades
            a, b = s.dj; t = mul(a, inv(a+b)); v = t[0]; p = comp(v*v*(1-v)**2, 2*v*(1-v)*(1-2*v), 2-12*v+12*v*v, t); p = -2*mul(mul(p, a+b), mul(one-W[0], one-W[1])); m = np.flatnonzero((W[0][0] < 1) & (W[1][0] < 1))
            for k in range(2):
                r = s.dj[k][:, m].copy(); r[0] += s.D[k].R; ri = inv(r); X, Y = G[k][2][:, m], G[k][3][:, m]; o = np.ones(len(m), int)
                for c, f in ((0, mul(Y, ri)), (1, -mul(X, ri)), (2, const(-s.D[k].R, len(m)))): add(m, o*(s.og+3*k+c), mul(f, p[:, m]))
        P, C, A = np.concatenate(P), np.concatenate(C), np.concatenate(A, 1); keep = (s.ok & ~s.kill)[C]; P, C, A = P[keep], C[keep], A[:, keep]
        
        if s.slope and K == 2:
            c = C.astype(np.int64)+P.astype(np.int64)*s.N; u, iv = np.unique(c, return_inverse=True); A = np.array([np.bincount(iv, x, len(u)) for x in A]); P, C = u//s.N, u % s.N
        B = sp.csr_matrix((np.arange(1, len(P)+1, dtype=float), (P, C)), (n, s.N)); od = B.data.astype(int)-1; return B, A[:, od], sh
    def split(s, W, one):
        K = len(W)
        if K == 1: return [one-W[0]]
        if s.form == 'F3': a, b = s.dj; t = mul(a, inv(a+b)); v = t[0]; H = comp(v*v*(3-2*v), 6*v*(1-v), 6-12*v, t); return [mul(one-W[0], W[1]+mul(one-W[1], one-H)), mul(one-W[1], W[0]+mul(one-W[0], H))]
        if K == 2 and s.owner is not None: v = [one-W[0], one-W[1]]; j = 1-s.owner; v[j] = mul(v[j], W[s.owner]); return v
        if K == 2: return [mul(one-W[0], one+W[1])/2, mul(one-W[1], one+W[0])/2]
        # K discs: 1 - prod w shared by the mean over all orders of telescoping products (reduces to the above at K = 2)
        import itertools; V = [0*one for _ in W]; pr = list(itertools.permutations(range(K)))
        for p in pr:
            c = one
            for k in p: V[k] = V[k]+mul(one-W[k], c)/len(pr); c = mul(c, W[k])
        return V
    def points(s, pose, allroom=False):
        """quadrature points: near room cells and rings. returns x, y, area weight, own grid number; far cells list"""
        h = s.h; ix, iy = np.meshgrid(np.arange(s.nx), np.arange(s.ny), indexing='ij'); mx, my = (ix+.5)*h, (iy+.5)*h; near = np.zeros(ix.shape, bool); dead = near.copy()
        for d, c in zip(s.D, pose): r = np.hypot(mx-c[0], my-c[1]); near |= r < d.R+d.L+.75*h; dead |= r < d.R-.75*h
        g, w = gl(s.qr); far = ~near; m = s.sub; g, w = ((np.arange(m)[:, None]+g)/m).ravel(), np.tile(w, m)/m; sel = (near & ~dead) | (far if allroom else False); i, j = ix[sel], iy[sel]; a, b = np.meshgrid(g, g, indexing='ij'); wa = np.outer(w, w).ravel()*h*h
        x = [((i[:, None]+a.ravel())*h).ravel()]; y = [((j[:, None]+b.ravel())*h).ravel()]; W = [np.tile(wa, len(i))]; O = [np.zeros(len(x[0]), int)]
        g, w = gl(s.ql)
        if s.cut: return s.points_cut(pose, near & ~dead, far)
        if s.form == 'F3':      # rays with cells cut by the partner's outline
            keep = np.all([np.hypot(x[0]-c[0], y[0]-c[1]) > d.R for d, c in zip(s.D, pose)], 0); x[0], y[0], W[0], O[0] = x[0][keep], y[0][keep], W[0][keep], O[0][keep]
            for k, d in enumerate(s.D):
                t = ((np.arange(d.nt)[:, None]+g)*2*np.pi/d.nt).ravel()+pose[k][2]; wt = np.tile(w, d.nt)*2*np.pi/d.nt; j = 1-k; D = np.array(pose[j][:2])-pose[k][:2]; p = np.cos(t)*D[0]+np.sin(t)*D[1]; q = p*p-D@D+s.D[j].R**2; hit = (p > 0) & (q > 0); q = np.sqrt(np.where(hit, q, 0)); d1 = np.where(hit, p-q-d.R, 9.); d2 = np.where(hit, p+q-d.R, 9.)
                for a, b in zip(d.E.x[:-1]*d.L, d.E.x[1:]*d.L):
                    for lo, hi in ((np.full(len(t), a), np.minimum(b, d1)), (np.maximum(a, d2), np.full(len(t), b))):
                        m = hi-lo > 1e-13; l = (hi-lo)[m]; r = d.R+lo[m][:, None]+l[:, None]*g; x.append((pose[k][0]+r*np.cos(t[m])[:, None]).ravel()); y.append((pose[k][1]+r*np.sin(t[m])[:, None]).ravel()); W.append((r*l[:, None]*wt[m][:, None]*w).ravel()); O.append(np.full(r.size, k+1))
            return [np.concatenate(x), np.concatenate(y)], np.concatenate(W), np.concatenate(O), far
        for k, d in enumerate(s.D):
            t = ((np.arange(d.nt)[:, None]+g)*2*np.pi/d.nt).ravel()+pose[k][2]; wt = np.tile(w, d.nt)*2*np.pi/d.nt; e = ((np.arange(d.ne)[:, None]+g)/d.ne).ravel(); we = np.tile(w, d.ne)/d.ne
            l = s.geo([pose[k][0]+2*d.R*np.cos(t), pose[k][1]+2*d.R*np.sin(t)], k, pose, [(0, 0, 0)]*len(s.D))[4]; r = d.R+e*l[:, None]
            x.append((pose[k][0]+r*np.cos(t)[:, None]).ravel()); y.append((pose[k][1]+r*np.sin(t)[:, None]).ravel()); W.append((r*l[:, None]*wt[:, None]*we).ravel()); O.append(np.full(r.size, k+1))
        return [np.concatenate(x), np.concatenate(y)], np.concatenate(W), np.concatenate(O), far
    def levels(s, x, pose):     # cell numbers (not rounded) of every grid at points x: they cross whole numbers on that grid's lines
        o = [x[0]/s.h, x[1]/s.h]; r0 = [(0., 0., 0.)]*len(s.D)
        for k, d in enumerate(s.D): g = s.geo(x, k, pose, r0); e = np.minimum(g[1][0], 1); o += [e*d.ne, np.where(e < 1, np.mod(g[0][0], 2*np.pi)*d.nt/(2*np.pi), -1)]
        return np.array(o)
    def cuts(s, seg, X, own, pose, q, ns=9):
        """seg = (a, b): intervals on lines; X(i, t) -> points of lines i; own: level numbers that need no cut. returns line number, t, weight of points on the cut pieces"""
        a, b = seg; n = len(a); u = np.linspace(1e-9, 1-1e-9, ns); T = a[:, None]+(b-a)[:, None]*u; I = np.repeat(np.arange(n), ns); F = np.floor(s.levels(X(I, T.ravel()), pose)).reshape(-1, n, ns); br = [(np.arange(n), a), (np.arange(n), b)]
        for m in range(len(F)):
            if m in own: continue
            i, j = np.nonzero(np.diff(F[m], axis=1))
            if not len(i): continue
            lo, hi, f0 = T[i, j], T[i, j+1], F[m][i, j]
            for _ in range(46): c = (lo+hi)/2; z = np.floor(s.levels(X(i, c), pose)[m]) == f0; lo, hi = np.where(z, c, lo), np.where(z, hi, c)
            br.append((i, (lo+hi)/2))
        i, t = np.concatenate([v[0] for v in br]), np.concatenate([v[1] for v in br]); o = np.lexsort((t, i)); i, t = i[o], t[o]; m = (i[1:] == i[:-1]) & (t[1:]-t[:-1] > 1e-15); i, lo, hi = i[:-1][m], t[:-1][m], t[1:][m]; g, w = gl(q); return np.repeat(i, q), (lo[:, None]+(hi-lo)[:, None]*g).ravel(), ((hi-lo)[:, None]*w).ravel()
    def points_cut(s, pose, near, far):
        g, w = gl(s.qr); h = s.h; i, j = np.nonzero(near); i, j = np.repeat(i, s.qr), np.repeat(j, s.qr); xl = (i+np.tile(g, len(i)//s.qr))*h; wl = np.tile(w, len(i)//s.qr)*h
        k, t, v = s.cuts((j*h, (j+1.)*h), lambda n, t: [xl[n], t], (0, 1), pose, s.qr); x, y, W, O = [xl[k]], [t], [wl[k]*v], [np.zeros(len(k), int)]; g, w = gl(s.ql)
        for n, d in enumerate(s.D):
            c = pose[n]; th = ((np.arange(d.nt)[:, None]+g)*2*np.pi/d.nt).ravel()+c[2]; wt = np.tile(w, d.nt)*2*np.pi/d.nt; l = s.geo([c[0]+2*d.R*np.cos(th), c[1]+2*d.R*np.sin(th)], n, pose, [(0, 0, 0)]*len(s.D))[4]
            r = np.repeat(np.arange(len(th)), d.ne); e = np.tile(d.E.x[:-1], len(th)); f = np.tile(d.E.x[1:], len(th)); X = lambda m, t: [c[0]+(d.R+t*l[r[m]])*np.cos(th[r[m]]), c[1]+(d.R+t*l[r[m]])*np.sin(th[r[m]])]
            k, t, v = s.cuts((e, f), X, (2+2*n, 3+2*n), pose, s.ql); p = X(k, t); q = r[k]; x.append(p[0]); y.append(p[1]); W.append((d.R+t*l[q])*l[q]*wt[q]*v); O.append(np.full(len(k), n+1))
        return [np.concatenate(x), np.concatenate(y)], np.concatenate(W), np.concatenate(O), far
    def farmat(s, far):     # constant element matrices for plain room cells (away from the walls' special knots: by table)
        if s.el is None:    # 1-D matrices per cell: values, first, second derivatives
            g, w = gl(4); s.el = []
            for T, n in ((s.X, s.nx), (s.Y, s.ny)):
                i = np.repeat(np.arange(n), 4); f, a, a1, a2 = T((i+np.tile(g, n))*s.h, i); B = np.array([a, a1, a2]).reshape(3, n, 4, 4); s.el.append(np.einsum('pnqi,rnqj,q->prnij', B, B, w*s.h))
        i, j = np.nonzero(far); A, B = s.el; e = lambda p, q, r, t: np.einsum('nij,nkl->nikjl', A[p, q][i], B[r, t][j]).reshape(len(i), 16, 16)
        M = e(1, 1, 0, 0)+e(0, 0, 1, 1); K = 4*e(1, 1, 1, 1)+e(0, 0, 2, 2)+e(2, 2, 0, 0)-e(0, 2, 2, 0)-e(2, 0, 0, 2)
        f = ((i[:, None]+np.repeat(np.arange(4), 4))*s.Y.nf+j[:, None]+np.tile(np.arange(4), 4)); I, J = np.repeat(f, 16, 1).ravel(), np.tile(f, (1, 16)).ravel(); k = s.ok[I] & s.ok[J]
        return [sp.csr_matrix((Z.ravel()[k], (I[k], J[k])), (s.N, s.N)) for Z in (K, M)]
    def mats(s, pose, rate=None, z=None, conv=True):
        """K (viscosity 1), M (density 1); with z (old coefficients) also the skew transport matrix"""
        rate = rate or [(0., 0., 0.)]*len(s.D); x, w, O, far = s.points(pose, z is not None); B, A, sh = s.rows(x, pose, rate); w = w*np.choose(O, sh); s.sh = sh; keep = w > 0
        row = np.repeat(np.arange(len(w)), np.diff(B.indptr)); q = np.sqrt(np.maximum(w, 0))[row]; mk = lambda d: sp.csr_matrix((d, B.indices, B.indptr), B.shape)
        a = sp.vstack([mk(2*A[3]*q), mk((A[4]-A[2])*q)]).tocsr(); K = (a.T@a).tocsr(); a = sp.vstack([mk(A[0]*q), mk(A[1]*q)]).tocsr(); M = (a.T@a).tocsr(); s.np = len(w); s.per = np.diff(B.indptr).max()
        if z is None: Kf, Mf = s.farmat(far); return K+Kf, M+Mf
        u, v = mk(A[1])@z, -(mk(A[0])@z); u, v = (u[row], v[row]) if conv else (0, 0)
        b = sp.vstack([mk((A[5]+u*A[2]+v*A[3])*q), mk((A[6]+u*A[3]+v*A[4])*q)]).tocsr(); T = (a.T@b).tocsr(); return K, M, T if getattr(s, 'raw', False) else (T-T.T)*.5
    def live(s, *Ms): d = sum(m.diagonal() for m in Ms); return (d > 0) & s.ok & ~s.kill
EPS = 1e-13     # relative shift: room functions seen by too few points can be dependent
def solver(A):
    import pypardiso; d = 1/np.sqrt(A.diagonal()); B = sp.diags(d)@A@sp.diags(d); ps = pypardiso.PyPardisoSolver(mtype=2); U = sp.triu(B+EPS*sp.identity(len(d)), format='csr'); U.sort_indices(); ps.factorize(U)
    def one(b): return ps.solve(U, b)
    def f(b):      # conjugate gradients with the (shifted) factor in front: 1 to 6 steps
        b = np.asarray(b, float); C = (b.T*d).T; C = C.reshape(len(C), -1); Y = np.zeros_like(C)
        for j in range(C.shape[1]):
            r = C[:, j].copy(); n0 = np.linalg.norm(r); y = np.zeros_like(r); z = one(r); p = z.copy(); q = r@z
            for k in range(12):
                if n0 == 0 or np.linalg.norm(r) < 1e-14*n0: break
                Ap = B@p; al = q/(p@Ap); y += al*p; r -= al*Ap; z = one(r); qn = r@z; p = z+qn/q*p; q = qn
            Y[:, j] = y
        return (Y.reshape(b.shape).T*d).T
    f.free = lambda: ps.free_memory(everything=True); return f
RES = []       # relative residual of every unsymmetric solve, and which solver gave it
def usolve(A, b):
    import scipy.sparse.linalg as sl, pypardiso; d = 1/np.sqrt(abs(A.diagonal())); B = (sp.diags(d)@A@sp.diags(d)).tocsr(); ps = pypardiso.PyPardisoSolver(mtype=11); c = b*d; n = np.linalg.norm(c); y = ps.solve(B, c)
    for k in range(4): y += ps.solve(B, c-B@y)
    ps.free_memory(everything=True); r = np.linalg.norm(c-B@y)/n if n else 0.; RES.append(('fast', r))
    if not r < 1e-8:     # the fast solver failed: the same matrix with full pivoting
        f = sl.splu(B.tocsc()); y = f.solve(c)
        for k in range(2): y += f.solve(c-B@y)
        RES.append(('pivot', np.linalg.norm(c-B@y)/n))
    return y*d
def resist(P, pose, a=(0.,), full=False):
    """force of the discs on the fluid by unit speeds, for each a = density/step: symmetric 3K x 3K from the energy"""
    K, M = P.mats(pose); g = np.arange(P.og, P.N); R = []
    for s in a:
        A = (K+s*M).tocsr(); l = P.live(A); l[g] = False; l = np.flatnonzero(l); f = solver(A[l][:, l]); Z = np.zeros((P.N, len(g))); Z[g, np.arange(len(g))] = 1; Z[l] = -f(A[l][:, g].toarray()); f.free(); X = Z.T@(A@Z); R.append((X+X.T)/2); P.nu = len(l); P.nroom = int((l < P.nr).sum())
        if full: P.Z, P.A, P.l = Z, A, l
    return R
# --- the pair of the tests
C0 = np.array([4.15, 3.05]); NN = np.array([-1., 1.])/2**.5; TT = np.array([1., 1.])/2**.5; RR = .8; GAP = .001*RR
def pair(q, gap=GAP, R1=RR, shift=(0., 0.), ang=(0., 0.)): a = C0-NN*(RR+GAP/2)*.75+np.asarray(shift); b = a+NN*(RR+R1+gap)+TT*q; return [(a[0], a[1], ang[0]), (b[0], b[1], ang[1])]
def read(X):    # disc 1 moves, disc 0 held: pushes on 1 and held forces on 0
    X = np.asarray(X); return dict(slide=X[3:5, 3:5]@TT, press=X[3:5, 3:5]@NN, turn=X[5:6, 5], hslide=X[0:2, 3:5]@TT, hpress=X[0:2, 3:5]@NN, hturn=X[2:3, 5])
