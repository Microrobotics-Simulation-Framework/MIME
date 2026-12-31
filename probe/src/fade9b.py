"""fade9b.py (version 2): plane flow round one body that owns a grid fitted to its surface (a disc: radius and angle; a box: its own straight lines). The room keeps its own grid.
psi = chi * room + (1 - chi) * (own grid + rigid motion + one constant); speed = (psi_y, -psi_x). Smooth cubic splines, one unknown a node; value and slope zero on every solid surface.
Points: whole cells of both grids; the body's points ride with it and carry the whole band, the room's begin (weight beta) where the body's functions have ended. A step: norm-keeping transport, then the old FIELD handed over at the points and one symmetric positive solve. Units: viscosity 1."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
OPT = dict(c=1., H=.5, depth=2., band=2., grade=.4, first=None, n=6)    # c scales every cell; H room cell; depth of the body's grid, whatever the cells; band in room cells, one more cell to change points over; grade: growth of cells with distance; first: cell at a surface
def fade(s): s = np.where(s.real > 0, s, 0); s = np.where(s.real < 1, s, 1); return s**3*(10-15*s+6*s*s), 30*s*s*(1-s)**2, 60*s*(1-s)*(1-2*s)
def lines(ends, surf, h):                                             # grid lines between the ends; every surface place in surf is a line; h(d) = cell at the distance d from the nearest surface
    P = sorted({*ends, *surf}); o = [np.array([P[0]])]
    for a, b in zip(P, P[1:]):
        z = np.linspace(a, b, 4001); m = (z[1:]+z[:-1])/2; d = np.min([abs(m-q) for q in surf], 0); s = np.r_[0, np.cumsum(np.diff(z)/h(d))]; k = max(int(np.ceil(s[-1]-1e-9)), 3); o.append(np.interp(np.linspace(0, s[-1], k+1), s, z)[1:]); o[-1][-1] = b
    return np.concatenate(o)
class Line:                                                           # cubic splines on lines t; m cells, m + 3 functions (or m if periodic)
    def __init__(s, t, per=0.):
        s.t = t; s.m = len(t)-1; k = np.arange(1, 4); s.per = per; s.k = np.r_[t[-4:-1]-per, t, t[1:4]+per] if per else np.r_[t[0]-k[::-1]*(t[1]-t[0]), t, t[-1]+k*(t[-1]-t[-2])]; s.nf = s.m+3
    def at(s, x):                                                     # -> first function, values and two derivatives (points, 4)
        r = x.real; i = np.clip(np.searchsorted(s.t, r, 'right')-1, 0, s.m-1); k = i+3; K = lambda j: s.k[k+j]; N = [np.ones((len(x), 1), x.dtype)]
        for p in (1, 2, 3):
            A, B = N[-1], np.zeros((len(x), p+1), x.dtype)
            for a in range(p): L, R = K(a+1-p), K(a+1); z = A[:, a]/(R-L); B[:, a] += (R-x)*z; B[:, a+1] += (x-L)*z
            N.append(B)
        def slope(A, p): B = np.zeros((len(x), p+1), x.dtype); z = [p*A[:, a]/(K(a+1)-K(a+1-p)) for a in range(p)]; B[:, 1:] += np.stack(z, 1); B[:, :-1] -= np.stack(z, 1); return B
        d1 = slope(N[2], 3); q = slope(N[1], 2); B = np.zeros_like(N[3]); z = [3*q[:, a]/(K(a+1)-K(a-2)) for a in range(3)]; B[:, 1:] += np.stack(z, 1); B[:, :-1] -= np.stack(z, 1); return i, (N[3], d1, B)
    def tie(s, p):                                                    # the one mix of the three functions that see line p with value and slope zero there
        i, (v, d, _) = s.at(np.array([s.t[p]])); j = i[0] if p < s.m else i[0]+1; o = slice(0, 3) if p < s.m else slice(1, 4); n = np.cross(v[0, o], d[0, o]); return j, n/abs(n).max()
    def tied(s, lo, hi):                                              # functions on the lines lo..hi, zero with slope zero at lo and (if hi is given) at hi
        j, n = s.tie(lo); C = [(j+np.arange(3), n)]; top = s.nf if hi is None else hi; C += [([k], [1.]) for k in range(lo+3, top)]
        if hi is not None: j, n = s.tie(hi); C.append((j+np.arange(3), n))
        return sp.csc_matrix((np.concatenate([c[1] for c in C]), (np.concatenate([c[0] for c in C]), np.repeat(np.arange(len(C)), [len(c[0]) for c in C]))), (s.nf, len(C)))
    def gauss(s, n): g, w = np.polynomial.legendre.leggauss(n); h = np.diff(s.t); return (s.t[:-1, None]+h[:, None]*(g+1)/2), h[:, None]*w/2
def rot(F, c, s): f, a, b, aa, ab, bb = F; return [f, c*a-s*b, s*a+c*b, c*c*aa-2*c*s*ab+s*s*bb, c*s*(aa-bb)+(c*c-s*s)*ab, s*s*aa+2*c*s*ab+c*c*bb]
def times(W, F): w, wx, wy, wxx, wxy, wyy = [z[:, None] for z in W]; f, x, y, xx, xy, yy = F; return [w*f, wx*f+w*x, wy*f+w*y, wxx*f+2*wx*x+w*xx, wxy*f+wx*y+wy*x+w*xy, wyy*f+2*wy*y+w*yy]
class Grid:                                                           # two lines, a map (polar or none), the unknowns Z
    def __init__(s, u, v, Z, polar=False): s.u, s.v, s.Z, s.polar = u, v, Z.tocsr(), polar
    def at(s, X):                                                     # raw functions at places X in the grid's own axes, derivatives in those axes
        if s.polar: x, y = X.T; r = np.sqrt(x*x+y*y); a = np.arctan2(y.real, x.real) % (2*np.pi); a = a+1j*(x.real*y.imag-y.real*x.imag)/r.real**2 if np.iscomplexobj(X) else a; X = np.stack([r, a], 1)
        i, U = s.u.at(X[:, 0]); j, V = s.v.at(X[:, 1]); t = lambda a, b: np.einsum('pi,pj->pij', U[a], V[b]).reshape(len(X), -1); F = [t(0, 0), t(1, 0), t(0, 1), t(2, 0), t(1, 1), t(0, 2)]; I = ((i[:, None]+np.arange(4))[:, :, None]*s.v.nf+(j[:, None]+np.arange(4))[:, None]).reshape(len(X), -1)
        if s.polar: q = r[:, None]; F = rot([F[0], F[1], F[2]/q, F[3], F[4]/q-F[2]/q**2, F[5]/q**2+F[1]/q], (x/r)[:, None], (y/r)[:, None])
        return F, I
    def points(s, n, skip=None):                                      # Gauss points of whole cells: place in own axes, weight
        (a, wa), (b, wb) = s.u.gauss(n), s.v.gauss(n); on = np.ones((s.u.m, s.v.m), bool)
        if skip: on[skip[0]:skip[1], skip[2]:skip[3]] = False
        i, j = np.nonzero(on); x, y = [z.ravel() for z in np.broadcast_arrays(a[i][:, :, None], b[j][:, None])]; w = np.einsum('ca,cb->cab', wa[i], wb[j]).ravel(); return (np.stack([x*np.cos(y), x*np.sin(y)], 1), w*x) if s.polar else (np.stack([x, y], 1), w)
class Form:
    def __init__(s, body, room, a0, **o):                             # body: dict(R=) or dict(box=(A, B)); a0 = density / step the grids are laid for (0: at rest)
        s.o = o = {**OPT, **{k: v for k, v in o.items() if v is not None}}; c = o['c']; f = o['first'] or min(.1 if 'R' in body else .005, a0**-.5 if a0 else .1); H = c*o['H']; h = lambda d: c*np.minimum(o['H'], f+o['grade']*d); s.H = H; D = s.D = o['depth']; s.b0 = D-(o['band']+1)*H; assert s.b0 > 0; s.body = body; n = int(o['n'])
        X, Y = [Line(lines((0, L), (0, L), h)) for L in room]; s.room = Grid(X, Y, sp.kron(X.tied(0, X.m), Y.tied(0, Y.m))); s.Xr, s.Wr = s.room.points(n)
        if 'R' in body:
            R = body['R']; u = Line(lines((R, R+D), (R,), h)); m = int(round(2*np.pi*(R+D)/H)); v = Line(np.linspace(0, 2*np.pi, m+1), 2*np.pi); w = sp.csc_matrix((np.ones(m+3), (np.arange(m+3), np.arange(-3, m) % m)), (m+3, m)); s.own = Grid(u, v, sp.kron(u.tied(0, None), w), True); s.Xb, s.Wb = s.own.points(n)
        else:
            L = []; T = []
            for A in body['box']:
                l = Line(lines((-A/2-D, A/2+D), (-A/2, A/2), h)); p, q = [int(np.argmin(abs(l.t-z))) for z in (-A/2, A/2)]; t = l.tied(p, q); e = np.r_[0:p, q+3:l.nf]; L.append(l); T.append((p, q, t, e, sp.identity(l.nf, format='csc')))
            (p, q, tx, ex, Ix), (r, z, ty, ey, Iy) = T; mid = np.setdiff1d(np.arange(L[0].nf), ex); K = sp.kron(tx, ty).tocsc(); m = np.zeros((tx.shape[1], ty.shape[1]), bool); m[[0, -1]] = True; m[:, [0, -1]] = True
            s.own = Grid(*L, sp.hstack([sp.kron(Ix[:, ex], Iy), sp.kron(Ix[:, mid], Iy[:, ey]), K[:, np.flatnonzero(m.ravel())]])); s.Xb, s.Wb = s.own.points(n, (p, q, r, z))
        s.Wb = s.Wb*(1-s.beta(s.Xb)[0]); k = s.Wb > 0; s.Xb, s.Wb = s.Xb[k], s.Wb[k]; s.W0r = np.r_[0*s.Wb, s.Wr]; s.nb, s.nr = s.own.Z.shape[1], s.room.Z.shape[1]; s.N = 4+s.nb+s.nr
    def chi(s, X): return s.weight(X, s.b0, s.o['band']*s.H)          # weight of the room's functions
    def beta(s, X): return s.weight(X, s.D-s.H, s.H)     # weight of the room's points: they begin where the body's functions have ended
    def weight(s, X, b, B):                                           # rises from 0 to 1 between the depths b and b + B; derivatives in the body's axes. Disc: one fade; box: a product
        x, y = X.T
        if 'R' in s.body: r = np.sqrt(x*x+y*y); f, d, e = fade((r-s.body['R']-b)/B); d, e = d/B, e/B**2; return rot([f, d, 0*r, e, 0*r, d/r], x/r, y/r)
        g = []
        for z, A in zip((x, y), s.body['box']): q = np.sign(z.real); f, d, e = fade((q*z-A/2-b)/B); g.append((1-f, -d*q/B, -e/B**2))
        (f, d, e), (F, D, E) = g; return [1-f*F, -d*F, -f*D, -e*F, -d*D, -f*E]
    def tables(s, q, W0=None):                                                 # at the pose q = (x, y, turn): rows (all points) of slope and second slopes of psi in the room's axes; sets weights s.W, places s.X
        q = np.asarray(q); C, S = np.cos(q[2]), np.sin(q[2]); Rm = np.array([[C, -S], [S, C]]); X = np.concatenate([s.Xb@Rm.T+q[:2], s.Xr.astype(q.dtype)]); Y = np.concatenate([s.Xb.astype(q.dtype), (s.Xr-q[:2])@Rm]); nb = len(s.Xb); chi = s.chi(Y); B = s.beta(Y); W = np.r_[s.Wb.astype(q.dtype), s.Wr*B[0][nb:]]; k = B[0].real > 0; k[:nb] = (X[:nb].real > 0).all(1) & (X[:nb].real < [s.room.u.t[-1], s.room.v.t[-1]]).all(1); W[~k] = 0; B = rot(B, C, S); s.db = B[1:3]; n = len(X); k = k if W0 is None else k | (W0 > 0); s.np = int(k.sum())
        chi = rot(chi, C, S); on = k & (chi[0].real > 0); own = k & (chi[0].real < 1) & ((np.arange(n) < nb) | s.near(Y)); I0, I1 = np.flatnonzero(own), np.flatnonzero(on); f1 = [z[own] for z in chi]; f1 = [1-f1[0]]+[-z for z in f1[1:]]
        y = Y[own]; x1, x2 = y.T; o, e = 0*x1, 0*x1+1; P = [np.stack(z, 1) for z in ((x2, -x1, -(x1*x1+x2*x2)/2, e), (o, -e, -x1, o), (e, o, -x2, o), (o, o, -e, o), (o, o, o, o), (o, o, -e, o))]; L = times(f1, rot(P, C, S)); F, J = s.own.at(y); F = times(f1, rot(F, C, S)); G, Jr = s.room.at(X[on]); f2 = [z[on] for z in chi]; g = times(f2, G)
        sm = lambda D, I, J, Z: sp.csr_matrix((D.ravel(), (np.repeat(I, D.shape[1]), J.ravel())), (n, Z.shape[0]))@Z; one = sp.identity(4, format='csr'); J0 = np.tile(np.arange(4), (len(I0), 1)); own_ = [sp.hstack([sm(a, I0, J0, one), sm(b, I0, J, s.own.Z)], 'csr') for a, b in zip(L[1:], F[1:])]; rm = [sm(a, I1, Jr, s.room.Z) for a in g[1:]]; T = [sp.hstack([a, b], 'csr') for a, b in zip(own_, rm)]; s.X, s.W = X, W
        return T
    def mats(s, T, W=None): W = sp.diags(s.W if W is None else W); gx, gy, xx, xy, yy = T; e = yy-xx; return (gx.T@W@gx+gy.T@W@gy).tocsc(), (4*(xy.T@W@xy)+e.T@W@e).tocsc()       # mass (density 1), rubbing (viscosity 1)
    def skew(s, T, x, q, w, plain=False):                             # transport by the speed of x: body points ride at w = (vx, vy, rate), room points stay; half its difference with its transpose
        gx, gy, xx, xy, yy = T; d = s.X-q[:2]; b = np.arange(len(d)) < len(s.Xb); u = sp.diags(gy@x-b*(w[0]-w[2]*d[:, 1])); v = sp.diags(-(gx@x)-b*(w[1]+w[2]*d[:, 0])); r = sp.diags(b*w[2]); W = sp.diags(s.W); N = gx.T@W@(u@xx+v@xy-r@gy)+gy.T@W@(u@xy+v@yy+r@gx); 
        if plain: return N.tocsc(), None
        S = ((N-N.T)/2).tocsc(); c = ~b*s.W0r*(-(w[0]-w[2]*d[:, 1])*s.db[0]-(w[1]+w[2]*d[:, 0])*s.db[1]); return S, N@x-S@x-.5*(gx.T@(c*(gx@x))+gy.T@(c*(gy@x)))       # the defect: what point sums miss of integration by parts (c: rate of the room points' weight)
    def near(s, Y): return np.hypot(*Y.T.real) > s.body['R'] if 'R' in s.body else (abs(Y.real) > np.array(s.body['box'])/2).any(1)          # not in the body
    def push(s, f):                                                   # load of a given momentum f(places) -> (n, 2)
        gx, gy = s.T[:2]; m = f(s.X.real); return gy.T@(s.W*m[:, 0])-gx.T@(s.W*m[:, 1])
def solve(A, B, free, sym=True):                                      # scaled to unit diagonal; -> x with x[free] solved, zero elsewhere
    d = 1/np.sqrt(A.diagonal()[free]); D = sp.diags(d); K = (D@A[free][:, free]@D).tocsc(); lu = sla.splu(K, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0. if sym else .1, options=dict(SymmetricMode=sym)); b = B[free]; r = (d*b.T).T; z = lu.solve(r); z += lu.solve(r-K@z); x = np.zeros_like(B); x[free] = (d*z.T).T; return x
def ends(A, free):                                                    # condition of the scaled matrix
    d = 1/np.sqrt(A.diagonal()[free]); D = sp.diags(d); K = (D@A[free][:, free]@D).tocsc(); lu = sla.splu(K, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); n = len(d); v0 = np.ones(n); hi = sla.eigsh(K, 1, which='LA', return_eigenvectors=False, tol=1e-3, v0=v0)[0]; lo = 1/sla.eigsh(sla.LinearOperator((n, n), matvec=lu.solve), 1, which='LM', return_eigenvectors=False, tol=1e-3, v0=v0)[0]; return lo, hi
def alive(M, K): return M.diagonal()+K.diagonal() > 0
def one(F, q, a, old=None, V=(1., 0, 0), slope=False, cond=False):                  # one step of density / step = a at the pose q. -> forces for the three unit motions (room axes), force that holds the body at the speed V with the old flow, counts
    T = F.tables(q); F.T = T; M, K = F.mats(T); A = (a*M+K).tocsc(); on = alive(M, K); fr = np.flatnonzero(on); fr = fr[fr > 2]; C, S = np.cos(q[2]), np.sin(q[2]); Q = np.array([[C, S, 0], [-S, C, 0], [0, 0, 1.]]); f = np.zeros((F.N, 3+(old is not None)))
    B = -np.asarray(A[:, :3]@Q); 
    if old is not None: b = a*F.push(old); B = np.c_[B, b]
    x = solve(A, B, fr); x[:3, :3] = Q; f = Q.T@(A[:3]@x); r = dict(R=f[:, :3], n=int(on.sum())-3, rooms=int(on[4+F.nb:].sum()), points=F.np)
    if old is not None: r['old'] = r['R']@np.asarray(V)+f[:, 3]-Q.T@b[:3]; r['x'] = x
    if cond: r['lo'], r['hi'] = ends(A, fr)
    if slope:                                                         # exact slope of the forces by x, y and turn, by a step along the imaginary axis
        r['dR'] = []
        for i in range(3):
            z = np.asarray(q, complex); z[i] += 1e-30j; Mz, Kz = F.mats(F.tables(z)); D = (a*Mz.imag+Kz.imag)/1e-30; X = x[:, :3]; dX = np.array([[0, 1., 0], [-1., 0, 0], [0, 0, 0]])@Q if i == 2 else np.zeros((3, 3)); G = A[:3]@X; g = X.T@(D@X)+dX.T@G+G.T@dX; r['dR'].append(g)
    return r
def cayley(M, S, r, x, on, dt):                                       # norm-keeping step with S and the smallest skew matrix that carries r: (r m' - m r') / x'm, m = M x
    if r is None: return solve((M+dt/2*S).tocsc(), M@x-dt/2*(S@x), on, sym=False)
    m = M@x; e = x@m; g = m-dt/2*(S@x+r-m*(r@x)/e); Z = solve((M+dt/2*S).tocsc(), np.stack([g, r, m], 1), on, sym=False); c = dt/2/e; U, V = Z[:, 1:], np.stack([m, -r], 1); return Z[:, 0]-U@np.linalg.solve(np.eye(2)/c+V.T@U, V.T@Z[:, 0])
def march(F, m, dt, rho, T, plain=False, say=None, body=None, x0=None):       # told: m = pose(t), rate(t) in the room's axes. free: m = start pose and speed, body = (mass, inertia). -> rows t, pose, force on the body's drive (x, y, turn), energy, work, rubbed, handed, core loss, counts
    free = body is not None; t = 0.; q = np.asarray(m['pose'](0.), float); V = np.asarray(m['rate'](0.), float); x = np.zeros(F.N); out = []; Mb = sp.diags(np.r_[body[0], body[0], body[1], np.zeros(F.N-3)]).tocsc() if free else 0*sp.identity(F.N, format='csc')
    turn = lambda a: np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.]])
    if x0 is not None: x = x0.copy()
    elif np.any(V): x[:3] = turn(q[2])@V; M, K = F.mats(F.tables(q)); fr = np.flatnonzero(alive(M, K)); fr = fr[fr > 2]; x += solve(M.tocsc(), -M@x, fr)          # start: the flow with the least energy
    Tb = F.tables(q); M, K = F.mats(Tb); W0 = F.W; bp = sp.diags((np.arange(len(W0)) < len(F.Xb))*1.)
    for i in range(1, int(round(T/dt))+1):
        q1 = q+dt*V if free else np.asarray(m['pose'](i*dt), float); w = (q1-q)/dt; M0 = rho*M+Mb; E = .5*x@(M0@x); S, de = F.skew(Tb, x, q, w, plain); S = rho*S; de = None if de is None else rho*de; on = np.flatnonzero(alive(M, K)); xs = np.zeros(F.N)
        if free: J = sp.lil_matrix((F.N, F.N)); J[0, 1], J[1, 0] = -body[0]*w[2], body[0]*w[2]; S = S+J.tocsc()
        if x.any(): xs = cayley(M0, S, de, x, on, dt)
        hand = .5*xs@(M0@xs); c, z = np.cos(q1[2]-q[2])-1, np.sin(q1[2]-q[2]); g = [Tb[0]@xs, Tb[1]@xs]; g = [g[0]+bp@(c*g[0]-z*g[1]), g[1]+bp@(z*g[0]+c*g[1])]                  # old flow at the points; at body points it turns with the body
        Tb = F.tables(q1, W0); M, K = F.mats(Tb); Mm = rho*F.mats(Tb, (W0+F.W)/2)[0]+Mb; A = (Mm/dt+K).tocsc(); on = np.flatnonzero(alive(M, K)); r = W0; b = (rho*(Tb[0].T@(r*g[0])+Tb[1].T@(r*g[1]))+Mb@xs)/dt; x1 = np.zeros(F.N)
        if not free: on = on[on > 2]; x1[:3] = turn(q1[2])@np.asarray(m['rate'](i*dt), float)
        x1 += solve(A, b-A@x1, on); f = A[:3]@x1-b[:3]; loss = .5*rho*sum((W0*(Tb[k]@x1-g[k])**2).sum() for k in (0, 1))+.5*(x1-xs)@(Mb@(x1-xs)); V1 = turn(q1[2]).T@x1[:3]; f = turn(q1[2]).T@f
        out.append([i*dt, *q1, *f, .5*x1@(rho*(M@x1)+Mb@x1), dt*f@V1, dt*x1@(K@x1), hand, loss, E, len(on), F.np, *V1]); x, q, V, W0 = x1, q1, V1, F.W
        if say and i % say == 0: print('%.4f' % (i*dt), np.round(f, 4), 'E %.6g' % out[-1][7], 'loss %.3g' % loss, flush=True)
    return np.array(out)
