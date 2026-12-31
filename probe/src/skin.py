"""skin.py: plane flow, potential on straight split triangles (Hsieh-Clough-Tocher), round bodies whose TRUE circle is seen through a weight.
psi = sum_b [ w_b S_b + g_b T_b ] + w_0 T_0 (+ film slope term). S_b = body's own motion, T_b = its free table, T_0 = the room's.
opts: N sides, sn first cell, gr growth, L coat, H room cell, var A|B|C, eps, th (halving), ng points, a = density/step, turn, bad (planted fault)."""
import sys, json, time, math, resource, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
PI = math.pi; R = .8; ROOM = (8., 6.)
# ---------------- jets: last axis = value, x, y, xx, xy, yy
def mul(a, b):
    o = np.empty(np.broadcast_shapes(a.shape, b.shape)); a0, ax, ay, axx, axy, ayy = np.moveaxis(a, -1, 0); b0, bx, by, bxx, bxy, byy = np.moveaxis(b, -1, 0)
    o[..., 0] = a0*b0; o[..., 1] = ax*b0+a0*bx; o[..., 2] = ay*b0+a0*by; o[..., 3] = axx*b0+2*ax*bx+a0*bxx; o[..., 4] = axy*b0+ax*by+ay*bx+a0*bxy; o[..., 5] = ayy*b0+2*ay*by+a0*byy; return o
def comp(a, f, f1, f2):                            # f(a) from f, f', f'' at a
    o = np.empty(a.shape); ax, ay = a[..., 1], a[..., 2]; o[..., 0] = f; o[..., 1] = f1*ax; o[..., 2] = f1*ay; o[..., 3] = f2*ax*ax+f1*a[..., 3]; o[..., 4] = f2*ax*ay+f1*a[..., 4]; o[..., 5] = f2*ay*ay+f1*a[..., 5]; return o
def inv(a): v = 1/a[..., 0]; return comp(a, v, -v*v, 2*v**3)
def h3(t): v = t[..., 0]; return comp(t, v*v*(3-2*v), 6*v*(1-v), 6-12*v)
def one_minus(a): o = -a; o[..., 0] += 1; return o
def lin(n, c0, cx, cy): o = np.zeros((n, 6)); o[:, 0] = c0; o[:, 1] = cx; o[:, 2] = cy; return o
# ---------------- the split triangle on the unit triangle: 12 numbers -> cubic on each of 3 parts
P3 = [(i, j) for i in range(4) for j in range(4-i)]
def mono(x):
    X, Y = x[..., 0], x[..., 1]; pw = lambda z, n: z**n if n > 0 else np.ones_like(z); o = np.zeros(x.shape[:-1]+(10, 6))
    for k, (i, j) in enumerate(P3):
        o[..., k, 0] = pw(X, i)*pw(Y, j)
        if i: o[..., k, 1] = i*pw(X, i-1)*pw(Y, j)
        if j: o[..., k, 2] = j*pw(X, i)*pw(Y, j-1)
        if i > 1: o[..., k, 3] = i*(i-1)*pw(X, i-2)*pw(Y, j)
        if i and j: o[..., k, 4] = i*j*pw(X, i-1)*pw(Y, j-1)
        if j > 1: o[..., k, 5] = j*(j-1)*pw(X, i)*pw(Y, j-2)
    return o
RV = np.array([[0., 0], [1, 0], [0, 1]]); RC = RV.mean(0)
def refbasis():
    A, B = np.zeros((30, 30)), np.zeros((30, 12)); r = 0; at = lambda p: mono(np.asarray(p, float))
    for v in range(3):
        for s in ((v+1) % 3, (v+2) % 3):
            for d in range(3): A[r, 10*s:10*s+10] = at(RV[v])[:, d]; B[r, 3*v+d] = 1; r += 1
    for k in range(3): m = (RV[(k+1) % 3]+RV[(k+2) % 3])/2; q = RV[k]-m; z = at(m); A[r, 10*k:10*k+10] = q[0]*z[:, 1]+q[1]*z[:, 2]; B[r, 9+k] = 1; r += 1
    for s in (1, 2):
        for d in range(3): z = at(RC)[:, d]; A[r, :10] = z; A[r, 10*s:10*s+10] = -z; r += 1
    for v in range(3): m = (RV[v]+RC)/2; e = RC-RV[v]; z = at(m); z = -e[1]*z[:, 1]+e[0]*z[:, 2]; s, t = (v+1) % 3, (v+2) % 3; A[r, 10*s:10*s+10] = z; A[r, 10*t:10*t+10] = -z; r += 1
    return np.linalg.solve(A, B).reshape(3, 10, 12)
RB = refbasis()
class Grid:
    """corners V, triangles T (counter-clockwise). Unknowns: 3 a corner (value, x, y slope), then 1 a side (slope along its normal at the middle)"""
    def __init__(s, V, T):
        s.V, s.T = V, T; n = len(V); E = np.sort(np.concatenate([T[:, [(k+1) % 3, (k+2) % 3]] for k in range(3)]), 1); s.E, i = np.unique(E, axis=0, return_inverse=True); s.te = i.reshape(3, -1).T; s.n = 3*n+len(s.E)
        s.dof = np.concatenate([np.stack([3*T[:, v]+d for d in range(3)], 1) for v in range(3)]+[3*n+s.te], 1); a = V[T[:, 0]]; J = np.stack([V[T[:, 1]]-a, V[T[:, 2]]-a], 2); s.a, s.J, s.Ji = a, J, np.linalg.inv(J)
        e = V[s.E[:, 1]]-V[s.E[:, 0]]; s.len = np.hypot(*e.T); s.nor = np.stack([-e[:, 1], e[:, 0]], 1)/s.len[:, None]; M = np.zeros((len(T), 12, 12))
        for v in range(3): M[:, 3*v, 3*v] = 1; M[:, 3*v+1, 3*v+1:3*v+3] = J[:, :, 0]; M[:, 3*v+2, 3*v+1:3*v+3] = J[:, :, 1]
        for k in range(3):
            i, j = (k+1) % 3, (k+2) % 3; q = V[T[:, k]]-(V[T[:, i]]+V[T[:, j]])/2; ed = s.te[:, k]; M[:, 9+k, 9+k] = (q*s.nor[ed]).sum(1); t = V[T[:, j]]-V[T[:, i]]; l = np.hypot(*t.T); t = t/l[:, None]; c = (q*t).sum(1)
            M[:, 9+k, 3*j] += 1.5*c/l; M[:, 9+k, 3*i] -= 1.5*c/l
            for v in (i, j): M[:, 9+k, 3*v+1:3*v+3] -= c[:, None]*t/4
        s.C = np.einsum('spr,erd->espd', RB, M)     # (tri, part, monomial, unknown)
    def jets(s, q, x):                             # q: part ids 3 e + k, shape (m,), x: (m, p, 2) -> (m, p, 12, 6)
        e, k = q//3, q % 3; y = np.einsum('mij,mpj->mpi', s.Ji[e], x-s.a[e][:, None]); z = np.einsum('mpca,mcd->mpda', mono(y), s.C[e, k], optimize=True); G = s.Ji[e]; o = np.empty(z.shape); o[..., 0] = z[..., 0]
        g = lambda i, j: G[:, i, j][:, None, None]; o[..., 1] = g(0, 0)*z[..., 1]+g(1, 0)*z[..., 2]; o[..., 2] = g(0, 1)*z[..., 1]+g(1, 1)*z[..., 2]
        for c, i, j in ((3, 0, 0), (4, 0, 1), (5, 1, 1)): o[..., c] = g(0, i)*g(0, j)*z[..., 3]+(g(0, i)*g(1, j)+g(1, i)*g(0, j))*z[..., 4]+g(1, i)*g(1, j)*z[..., 5]
        return o
    def part(s, q): e, k = q//3, q % 3; t = s.V[s.T[e]]; return np.array([t[(k+1) % 3], t[(k+2) % 3], t.mean(0)])
    def parts(s): t = s.V[s.T]; c = t.mean(1); return np.stack([np.stack([t[:, (k+1) % 3], t[:, (k+2) % 3], c], 1) for k in range(3)], 1).reshape(-1, 3, 2)
    def interp(s, val, slope):                     # table function from values and slopes; middle slopes by the mean unless slope(x) is a function
        o = np.zeros(s.n); o[0:3*len(s.V):3] = val; g = slope if isinstance(slope, np.ndarray) else slope(s.V); o[1:3*len(s.V):3] = g[:, 0]; o[2:3*len(s.V):3] = g[:, 1]; m = (g[s.E[:, 0]]+g[s.E[:, 1]])/2 if isinstance(slope, np.ndarray) else slope(s.V[s.E].mean(1)); o[3*len(s.V):] = (m*s.nor).sum(1); return o
def lattice(xs, ys):
    n, m = len(xs), len(ys); X = np.stack(np.meshgrid(xs, ys, indexing='ij'), 2).reshape(-1, 2); i, j = [z.ravel() for z in np.meshgrid(range(n-1), range(m-1), indexing='ij')]; I = lambda a, b: a*m+b; a, b, c, d = I(i, j), I(i+1, j), I(i+1, j+1), I(i, j+1); f = (i+j) % 2 == 0
    return Grid(X, np.concatenate([np.stack([a, b, np.where(f, c, d)], 1), np.stack([np.where(f, a, b), c, d], 1)]))
def coat(c, N, rs, turn):
    m = len(rs); t = turn+2*PI*np.arange(N)/N; X = (c+np.array(rs)[None, :, None]*np.stack([np.cos(t), np.sin(t)], 1)[:, None]).reshape(-1, 2); i, j = [z.ravel() for z in np.meshgrid(range(N), range(m-1), indexing='ij')]; I = lambda a, b: (a % N)*m+b; a, b, d, e = I(i, j), I(i, j+1), I(i+1, j+1), I(i+1, j); f = (i+j) % 2 == 0
    return Grid(X, np.concatenate([np.stack([a, b, np.where(f, d, e)], 1), np.stack([np.where(f, a, b), d, e], 1)])), X.reshape(N, m, 2)[:, -1]
# ---------------- cutting
def clip(P, n, p, tol=1e-13):                      # part of the convex polygon P (k, 2) with n.x <= p
    d = [n[0]*q[0]+n[1]*q[1]-p for q in P]
    if max(d) <= tol: return P
    if min(d) >= -tol: return None
    o = []; k = len(P)
    for i in range(k):
        a, b, da, db = P[i], P[(i+1) % k], d[i], d[(i+1) % k]
        if da <= tol: o.append(a)
        if (da < -tol and db > tol) or (da > tol and db < -tol): t = da/(da-db); o.append((a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1])))
    return o if len(o) > 2 else None
def area(P): return sum(P[i][0]*P[(i+1) % len(P)][1]-P[i][1]*P[(i+1) % len(P)][0] for i in range(len(P)))/2
def sides(P): return [((b[1]-a[1])/l, -(b[0]-a[0])/l, ((b[1]-a[1])*a[0]-(b[0]-a[0])*a[1])/l) for a, b in zip(P, P[1:]+P[:1]) for l in [math.hypot(b[0]-a[0], b[1]-a[1])]]      # outward for counter-clockwise
class Flow:
    def __init__(s, kind, gap, a=0., N=32, sn=.05, gr=.6, L=.5, H=.25, var='A', eps=1e-7, th=1., ng=6, turn=0., bad='', smax=.2, B=.3, hw=0., told=None, shift=(0., 0.), log=False):
        s.o = dict(kind=kind, gap=gap, a=a, N=N, sn=sn, gr=gr, L=L, H=H, var=var, eps=eps, th=th, ng=ng, turn=turn, bad=bad, smax=smax, B=B, hw=hw); s.R = R*(1-1e-3) if bad == 'skin' else R; s.a, s.var, s.bad, s.th, s.ng, s.told = a, var, bad, th, ng, told
        if kind == 'wall': s.c = np.array([[4.03, R+gap*R]])
        else: n = .75*PI; d = np.array([math.cos(n), math.sin(n)]); c = np.array([4.15, 3.05])-d*(R+.0004)*.75; s.c = np.array([c, c+d*(2+gap)*R])
        s.c = s.c+np.array(shift); s.shape0(kind, gap, N, turn)
        rs = [0.]
        while rs[-1] < L-1e-9: rs.append(rs[-1]+min(sn+gr*rs[-1], smax))
        rs = np.array(rs); rs = np.where(rs > .3*L, .3*L+(rs-.3*L)*(L-.3*L)/(rs[-1]-.3*L), rs); s.rs = rs
        nx, ny = int(round(ROOM[0]/H)), int(round(ROOM[1]/H)); ys = np.linspace(0, 6, ny+1)
        s.room = lattice(np.linspace(0, 8, nx+1), ys); s.G, s.rim, s.f = [], [], []; s.K = len(s.c)
        for k, c in enumerate(s.c): g, r = s.grid(c, N, rs, (turn+.123*k)*2*PI/N); s.G.append(g); s.rim.append(r)
        for g, c in zip(s.G, s.c): r, x = s.way(g.V, c); t = np.clip((r-(L-B))/B, 0, 1); v = 1-t*t*(3-2*t); dv = -6*t*(1-t)/B; s.f.append(g.interp(v, dv[:, None]*x))
        s.L0, s.B0 = 1., .5; s.tol = 1e-13; s.pieces(); s.boxes(); s.build()
    # ------------ the disc's own shape; the soft skin (soft.py) replaces these
    def shape0(s, kind, gap, N, turn): s.Rm = s.R
    def grid(s, c, N, rs, t): return coat(c, N, s.R+rs, t)
    def way(s, x, c): d = x-c; r = np.hypot(d[..., 0], d[..., 1]); return r-s.R, d/r[..., None]
    def rho(s, t): return s.R
    def cross(s, p, al, a, b, t0):
        if p >= s.R: return set()
        z = math.acos(p/s.R); return {q for q in ((al+z+PI) % (2*PI)-PI, (al-z+PI) % (2*PI)-PI) if a < q < b}
    # pieces: (polygon, room part, part of coat 0 or -1, part of coat 1 or -1)
    def pieces(s):
        pr = s.room.parts(); todo = [([tuple(q) for q in p], [i]) for i, p in enumerate(pr)]
        for k in range(s.K):
            g = s.G[k]; pp = g.parts(); lo, hi = pp.min(1), pp.max(1); ps = [sides([tuple(q) for q in p]) for p in pp]; rim = sides([tuple(q) for q in s.rim[k]]); far = s.Rm+s.rs[-1]+1e-9; new = []; apo = min(l[2]-l[0]*s.c[k][0]-l[1]*s.c[k][1] for l in rim)
            for P, tag in todo:
                A = np.array(P); a, b = A.min(0), A.max(0); d = np.maximum(np.maximum(a-s.c[k], s.c[k]-b), 0)
                if d@d > far*far: new.append((P, tag+[-1])); continue
                if np.hypot(*(A-s.c[k]).T).max() > apo:
                    Q = P
                    for n0, n1, p in rim:
                        o = clip(Q, (-n0, -n1), -p)
                        if o is not None and o is not Q: new.append((o, tag+[-1]))
                        elif o is Q: new.append((Q, tag+[-1])); Q = None; break
                        Q = clip(Q, (n0, n1), p)
                        if Q is None: break
                    if Q is None: continue
                for i in np.flatnonzero((lo[:, 0] < b[0]) & (hi[:, 0] > a[0]) & (lo[:, 1] < b[1]) & (hi[:, 1] > a[1])):
                    Q = P
                    for n0, n1, p in ps[i]:
                        Q = clip(Q, (n0, n1), p)
                        if Q is None: break
                    if Q is not None and area(Q) > 1e-15: new.append((Q, tag+[int(i)]))
            todo = new
        s.pc = [(P, t if s.K > 1 else t+[-1]) for P, t in todo]
    def wedges(s, P, k, out, tag):                 # seen from the middle of disc k: strips of angle between a lower and an upper side, outside the true circle
        c = s.c[k]; X = np.array(P)-c; m = X.mean(0); t0 = math.atan2(m[1], m[0]); ang = [(math.atan2(y, x)-t0+PI) % (2*PI)-PI for x, y in X]; n = len(P); S = []; br = set(ang)
        for i in range(n):
            j = (i+1) % n; a, b = ang[i], ang[j]
            if abs(a-b) < 1e-13: continue
            e = X[j]-X[i]; l = math.hypot(*e); nx, ny = e[1]/l, -e[0]/l; p = nx*X[i][0]+ny*X[i][1]; al = math.atan2(ny, nx)-t0
            if p < 0: p = -p; al += PI
            S.append((min(a, b), max(a, b), al, p))
            br |= s.cross(p, al, min(a, b), max(a, b), t0)
        br = sorted(br)
        for a, b in zip(br, br[1:]):
            if b-a < 1e-13: continue
            q = (a+b)/2; z = sorted((p/math.cos(q-al), al, p) for u, v, al, p in S if u <= q <= v)
            if len(z) < 2: continue
            (rl, al, pl), (rh, ah, ph) = z[0], z[-1]
            rq = float(s.rho(q+t0))
            if rh <= rq: continue
            if rl <= rq: al, pl = 0., -1.
            out.append((a+t0, b+t0, al+t0, pl, ah+t0, ph, k)); tag.append(None)
    def boxes(s):
        near, tn, far, tf = [], [], [], []; mid = None
        if s.K == 2: d = s.c[1]-s.c[0]; d = d/np.hypot(*d); mid = (d[0], d[1], float(d@(s.c[0]+s.c[1])/2))
        for P, t in s.pc:
            if t[1] < 0 and t[2] < 0: far.append(P); tf.append(t[0]); continue
            for k in range(s.K):
                Q = P if mid is None else clip(P, mid[:2], mid[2]) if k == 0 else clip(P, (-mid[0], -mid[1]), -mid[2])
                if Q is None: continue
                m = []; s.wedges(Q, k, near, m); tn += [t]*len(m)
        s.far, s.tf = far, np.array(tf); s.W = np.array(near); s.tn = np.array(tn); n = len(s.W); s.B = np.c_[np.zeros(n), np.ones(n), np.zeros(n), np.ones(n)]; s.iw = np.arange(n); s.refine()
        s.area = sum(area(P) for P in far); s.nbox = len(s.B)
    def place(s, W, B, u, v):                      # W (m, 7), B (m, 4), u, v (p,) -> x (m, p, 2), measure
        U = B[:, :1]+(B[:, 1:2]-B[:, :1])*u; Z = B[:, 2:3]+(B[:, 3:4]-B[:, 2:3])*v; dt = (W[:, 1]-W[:, 0])[:, None]; t = W[:, :1]+dt*U; lo = np.where(W[:, 3:4] < 0, s.rho(t), W[:, 3:4]/np.cos(t-W[:, 2:3])); hi = W[:, 5:6]/np.cos(t-W[:, 4:5]); r = lo+(hi-lo)*Z; c = s.c[W[:, 6].astype(int)]
        return np.stack([c[:, :1]+r*np.cos(t), c[:, 1:]+r*np.sin(t)], 2), r*(hi-lo)*dt*((B[:, 1]-B[:, 0])*(B[:, 3]-B[:, 2]))[:, None], r*dt*(B[:, 1:2]-B[:, :1]), (hi-lo)*(B[:, 3:4]-B[:, 2:3])
    def ways(s, x): D = [s.way(x, c)[0] for c in s.c]; return D+[x[..., 1]]
    def refine(s):
        g = np.array([.02, .5, .98]); u, v = [z.ravel() for z in np.meshgrid(g, g, indexing='ij')]; B, iw = s.B, s.iw; done = []
        for _ in range(40):
            x, _, wu, wv = s.place(s.W[iw], B, u, v); D = np.sort(np.stack(s.ways(x), 0), 0); S = np.maximum((D[0]+D[1]).min(1), 1e-9)*s.th; wu, wv = wu.max(1), wv.max(1); bu, bv = wu > S, wv > S; ok = ~(bu | bv); done.append((B[ok], iw[ok])); B, iw, bu = B[~ok], iw[~ok], (wu >= wv)[~ok]
            if not len(B): break
            m = np.where(bu, (B[:, 0]+B[:, 1])/2, (B[:, 2]+B[:, 3])/2); B1, B2 = B.copy(), B.copy(); B1[bu, 1] = B2[bu, 0] = m[bu]; B1[~bu, 3] = B2[~bu, 2] = m[~bu]; B, iw = np.r_[B1, B2], np.r_[iw, iw]
        s.B, s.iw = np.concatenate([d[0] for d in done]), np.concatenate([d[1] for d in done])
    # ------------ weights at points x (m, p, 2)
    def Dj(s, x, k):                               # way: jets of D and of its two slopes
        if k == s.K: o = np.zeros(x.shape[:-1]+(3, 6)); o[..., 0, 0] = x[..., 1]; o[..., 0, 2] = 1; o[..., 2, 0] = 1; return o
        d = x-s.c[k]; r = np.hypot(d[..., 0], d[..., 1]); n = d/r[..., None]; nx, ny = n[..., 0], n[..., 1]; Px, Pq, Py = (1-nx*nx), -nx*ny, (1-ny*ny); o = np.empty(x.shape[:-1]+(3, 6)); o[..., 0, 0] = r-s.R; o[..., 0, 1] = nx; o[..., 0, 2] = ny; o[..., 0, 3] = Px/r; o[..., 0, 4] = Pq/r; o[..., 0, 5] = Py/r; q = -1/r**2
        xxx, xxy, xyy, yyy = q*3*nx*Px, q*(2*nx*Pq+ny*Px), q*(2*ny*Pq+nx*Py), q*3*ny*Py
        o[..., 1, 0] = nx; o[..., 1, 1] = Px/r; o[..., 1, 2] = Pq/r; o[..., 1, 3] = xxx; o[..., 1, 4] = xxy; o[..., 1, 5] = xyy; o[..., 2, 0] = ny; o[..., 2, 1] = Pq/r; o[..., 2, 2] = Py/r; o[..., 2, 3] = xxy; o[..., 2, 4] = xyy; o[..., 2, 5] = yyy; return o
    def rigid(s, x, k):                            # flux constant, speed x, y, turning: jets (.., 4, 6)
        d = x-s.c[k]; o = np.zeros(x.shape[:-1]+(4, 6)); o[..., 0, 0] = 1; o[..., 1, 0] = d[..., 1]; o[..., 1, 2] = 1; o[..., 2, 0] = -d[..., 0]; o[..., 2, 1] = -1; o[..., 3, 0] = -(d**2).sum(-1)/2; o[..., 3, 1] = -d[..., 0]; o[..., 3, 2] = -d[..., 1]; o[..., 3, 3] = o[..., 3, 5] = -1; return o
    def lift(s, x, k, N, q): return s.rigid(x, k)
    def rows(s, x, tg):                            # all functions at points: jets (m, p, functions, 6). columns: room 12, coat 12 (each coat present), 4 a body
        K = s.K; on = [k for k in range(K) if tg[1+k] is not None]; D = [s.Dj(x, k) for k in range(K+1)]; f, N = {}, {}
        for k in on: N[k] = s.G[k].jets(tg[1+k], x); f[k] = np.einsum('mpda,md->mpa', N[k], s.f[k][s.G[k].dof[tg[1+k]//3]])
        y = x[..., 1]; t = np.clip((y-(s.L0-s.B0))/s.B0, 0, 1); f[K] = np.zeros(x.shape[:-1]+(6,)); f[K][..., 0] = 1-t*t*(3-2*t); f[K][..., 2] = -6*t*(1-t)/s.B0; f[K][..., 5] = np.where((t > 0) & (t < 1), -(6-12*t)/s.B0**2, 0)
        have = on+[K]; w, g, lift = {}, {}, {}
        T = lambda b, c: mul(D[b][..., 0, :], inv(D[b][..., 0, :]+D[c][..., 0, :]))
        for b in on:
            w[b] = f[b]; q = f[b]
            for c in have:
                if c == b: continue
                t = T(b, c); w[b] = mul(w[b], one_minus(mul(f[c], h3(t)))); q = mul(q, one_minus(mul(f[c], one_minus(mul(one_minus(t), one_minus(t))))))
            Db = D[b][..., 0, :]; ph = mul(Db, Db)
            if s.bad == 'slope': ph = Db
            if s.var in 'BCD': z = 0; z = sum(inv(Db+D[c][..., 0, :]) for c in range(K+1) if c != b); ph = mul(ph, z)
            else: ph = ph/.25
            if s.var == 'D':                       # the addendum's text: w_b P_b (sum) / product of (1 + 2 t)
                for c in range(K+1):
                    if c != b: t = 2*T(b, c); t[..., 0] += 1; ph = mul(ph, inv(t))
            g[b] = mul(q if s.var == 'C' else w[b], ph)
        E = {b: s.lift(x, b, N[b], tg[1+b]) for b in on}; Sb = {b: mul(w[b][..., None, :], E[b]) for b in on}
        if s.var == 'A':
            for i, b in enumerate(have):
                for c in have[i+1:]:
                    t = T(b, c); t1 = one_minus(t); q = mul(mul(mul(t, t), mul(t1, t1)), D[b][..., 0, :]+D[c][..., 0, :]); q = mul(q, mul(f[b], f[c]))
                    for d in have:
                        if d not in (b, c): q = mul(q, mul(one_minus(mul(f[d], h3(T(b, d)))), one_minus(mul(f[d], h3(T(c, d))))))
                    nb = (D[b][..., 1:, :]-D[c][..., 1:, :])/2
                    for z, sg in ((b, -2.), (c, 2.)):
                        if z == K: continue
                        e = s.mean(x, z); Sb[z] = Sb[z]+sg*mul(q[..., None, :], mul(nb[..., None, 0, :], e[..., 0, :])+mul(nb[..., None, 1, :], e[..., 1, :]))
        w0 = one_minus(sum(w.values())); o = [mul(w0[..., None, :], s.room.jets(tg[0], x))]; o += [mul(g[b][..., None, :], N[b]) for b in on]; o += [Sb[b] for b in on]; return np.concatenate(o, 2), on
    def mean(s, x, k):                             # jets of the two slopes of the body's motion (.., 4, 2, 6)
        o = np.zeros(x.shape[:-1]+(4, 2, 6)); d = x-s.c[k]; o[..., 1, 1, 0] = 1; o[..., 2, 0, 0] = -1; o[..., 3, 0, 0] = -d[..., 0]; o[..., 3, 0, 1] = -1; o[..., 3, 1, 0] = -d[..., 1]; o[..., 3, 1, 2] = -1; return o
    def en(s, J, w):                               # energy matrices (m, n, n)
        if w.min() < -1e-13: raise SystemExit('STOP: negative area %g' % w.min())
        s.neg = min(getattr(s, 'neg', 0.), float(w.min())); w = np.maximum(w, 0)
        B = [J[..., 3]-J[..., 5], 2*J[..., 4]]+([math.sqrt(s.a)*J[..., 1], math.sqrt(s.a)*J[..., 2]] if s.a else []); B = np.concatenate([b*np.sqrt(w)[..., None] for b in B], 1); return np.einsum('mpi,mpj->mij', B, B, optimize=True)
    def add(s, D, A): n = D.shape[1]; s.I.append(np.repeat(D, n, 1).ravel()); s.Jx.append(np.tile(D, (1, n)).ravel()); s.Vx.append(A.ravel())
    def build(s):
        s.I, s.Jx, s.Vx = [], [], []; off = np.cumsum([0, s.room.n]+[g.n for g in s.G]); nq = off[-1]; s.nq = nq; ntot = nq+s.nmot()*s.K; g1, w1 = np.polynomial.legendre.leggauss(s.ng); g1, w1 = (g1+1)/2, w1/2; u, v = [z.ravel() for z in np.meshgrid(g1, g1, indexing='ij')]; ww = np.outer(w1, w1).ravel(); nm = s.nmot()
        # far: only the room's functions, exact
        t4, q4 = np.polynomial.legendre.leggauss(4); t4, q4 = (t4+1)/2, q4/2; a, b = [z.ravel() for z in np.meshgrid(t4, t4, indexing='ij')]; wt = np.outer(q4*t4, q4).ravel(); X, Wt, Tg = [], [], []
        for P, t in zip(s.far, s.tf):
            P = np.array(P)
            for i in range(1, len(P)-1): e, f = P[i]-P[0], P[i+1]-P[0]; ar = e[0]*f[1]-e[1]*f[0]; X.append(P[0]+a[:, None]*(e+b[:, None]*(f-e))); Wt.append(ar*wt); Tg.append(t)
        X, Wt, Tg = np.array(X), np.array(Wt), np.array(Tg)
        for i in range(0, len(X), 3000): z = slice(i, i+3000); s.add(s.room.dof[Tg[z]//3], s.en(s.room.jets(Tg[z], X[z]), Wt[z]))
        tg = s.tn[s.iw]; code = (tg[:, 1] >= 0)*1+(tg[:, 2] >= 0)*2; s.pts = 0
        for c in (1, 2, 3):
            ix = np.flatnonzero(code == c)
            for i in range(0, len(ix), 1500):
                j = ix[i:i+1500]; x, m, _, _ = s.place(s.W[s.iw[j]], s.B[j], u, v); T = [tg[j, 0]]+[tg[j, 1+k] if c >> k & 1 else None for k in range(s.K)]; J, on = s.rows(x, T); s.area += (m*ww).sum(); s.pts += m.size
                d = np.concatenate([s.room.dof[T[0]//3]]+[off[1+k]+s.G[k].dof[T[1+k]//3] for k in on]+[s.mdof(k, T[1+k], nq) for k in on], 1); s.add(d, s.en(J, m*ww))
        A = sp.csr_matrix((np.concatenate(s.Vx), (np.concatenate(s.I), np.concatenate(s.Jx))), (ntot, ntot))
        # weak law: every table's own energy over its whole grid
        s.I, s.Jx, s.Vx = [], [], []; p = s.room.parts(); X = p[:, :1]+a[None, :, None]*(p[:, 1:2]-p[:, :1]+b[None, :, None]*(p[:, 2:3]-p[:, 1:2])); e, f = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]; Wt = (e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0])[:, None]*wt; q = np.arange(len(p)); s.add(s.room.dof[q//3], s.en(s.room.jets(q, X), Wt))
        for k in range(s.K):
            W, m = [], []
            for i, P in enumerate(s.G[k].parts()): l = []; s.wedges([tuple(z) for z in P], k, W, l); m += [i]*len(l)
            W, m = np.array(W), np.array(m); x, me, _, _ = s.place(W, np.tile([0., 1, 0, 1], (len(W), 1)), u, v); D = s.Dj(x, k)[..., 0, :]; s.add(off[1+k]+s.G[k].dof[m//3], s.en(mul((mul(D, D)/.25)[..., None, :], s.G[k].jets(m, x)), me*ww))
        E = sp.csr_matrix((np.concatenate(s.Vx), (np.concatenate(s.I), np.concatenate(s.Jx))), (ntot, ntot)); s.I = s.Jx = s.Vx = None
        s.finish(A, E, nq, ntot, nm)
    def mdof(s, k, q, nq): nm = s.nmot(); return np.tile(nq+nm*k+np.arange(nm), (len(q), 1))
    def finish(s, A, E, nq, ntot, nm):
        V = s.room.V; bd = (V[:, 0] < 1e-9) | (V[:, 1] < 1e-9) | (V[:, 0] > ROOM[0]-1e-9) | (V[:, 1] > ROOM[1]-1e-9); eb = V[s.room.E].mean(1); eb = (eb[:, 0] < 1e-9) | (eb[:, 1] < 1e-9) | (eb[:, 0] > ROOM[0]-1e-9) | (eb[:, 1] > ROOM[1]-1e-9); keep = np.ones(nq, bool); keep[:s.room.n] = ~np.r_[np.repeat(bd, 3), eb]; s.free = fr = np.flatnonzero(keep); mo = nq+np.arange(nm*s.K)
        s.A = A; s.n = len(fr); Ac = (A+s.o['eps']*E).tocsr()[fr][:, fr]; d = 1/np.sqrt(Ac.diagonal()); S = (sp.diags(d)@Ac@sp.diags(d)).tocsc(); S = (S+S.T)/2; F = -(d[:, None]*A[fr][:, mo].toarray()); s.lu = lu = sl.splu(S, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); z = lu.solve(F); s.res = []
        for _ in range(3): r = F-S@z; s.res.append(float(abs(r).max()/abs(F).max())); z = z+lu.solve(r)
        s.S, s.x = S, np.zeros((ntot, len(mo))); s.x[fr] = d[:, None]*z; s.x[mo, np.arange(len(mo))] = 1; s.M = s.x.T@(A@s.x); s.weak = s.x.T@(E@s.x)*s.o['eps']
    def nmot(s): return 4
    def cond(s): n = s.S.shape[0]; hi = sl.eigsh(s.S, 1, return_eigenvectors=False, tol=1e-2)[0]; lo = sl.eigsh(s.S, 1, sigma=0, OPinv=sl.LinearOperator((n, n), s.lu.solve), return_eigenvectors=False, tol=1e-2)[0]; return float(hi/lo)
    def resist(s):                                 # forces per unit speed x, y, turn of every body: flux constants free
        M = (s.M+s.M.T)/2; c = np.arange(0, 4*s.K, 4); m = np.setdiff1d(np.arange(4*s.K), c); return M[np.ix_(m, m)]-M[np.ix_(m, c)]@np.linalg.solve(M[np.ix_(c, c)], M[np.ix_(c, m)])
def read(kind, X):
    X = np.asarray(X)
    if kind == 'wall': return dict(towards=X[1, 1], along=X[0, 0], turn=X[2, 2])
    n = np.array([-1., 1.])/2**.5; t = np.array([1., 1.])/2**.5; return dict(towards=n@X[3:5, 3:5]@n, along=t@X[3:5, 3:5]@t, turn=X[5, 5])
def main(argv):
    global fl
    for s in argv:
        k = {}
        for q in s.split(','): a, b = q.split('='); k[a] = b if a in ('kind', 'var', 'bad') else int(b) if a in ('N', 'ng') else float(b)
        t = time.time(); c = k.pop('cond', 1); F = Flow(**k); r = read(k['kind'], F.resist()); w = read(k['kind'], np.delete(np.delete(F.weak, range(0, 4*F.K, 4), 0), range(0, 4*F.K, 4), 1)); true = 48-F.K*PI*F.R**2
        print(json.dumps(dict(F.o, unknowns=F.n, pieces=len(F.W), boxes=F.nbox, pts=F.pts, area_err=F.area-true, res=F.res, neg=F.neg, R={a: float('%.8g' % b) for a, b in r.items()}, weak={a: float('%.2g' % (w[a]/r[a])) for a in r}, cond=float('%.3g' % F.cond()) if c else None, sec=round(time.time()-t, 1), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2))), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
