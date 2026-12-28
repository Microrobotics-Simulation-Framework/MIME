"""The coat "foot" (copied, unchanged) with laws handed in, volume change inside a body, and plain fields (seat R7CPL). Plane.
A field is ('flow'): speeds from the coat's potential; in a stuff whose laws ask for 'rest', plus v = b x (rest splines) x room directions, b = pi / (sum over the outline of dl/r^2): 0 on the face,
  free slope, and exactly the parabola d1 d2/(d1+d2) between two parallel faces.
         ('plain'): one number. Inside a body: its rest splines, and b x the same (still on the face). In the water the body is READ AT ITS FACE: sum over parts H(place of the face) S + room splines x {1 - sum H; missed place; layers}, H = (1 - s) (1-(d/w)^2)^2, s = d/(d + other ways)
         ('inner', i): a second motion that lives in body i only (skeleton of a sponge): the potential's body functions + rest splines x room directions, free at the face.
No law is named here. Sums are kept for each stuff apart (flux by pull needs it).
readp: the functions still on the face are also laid out in stuffs that keep their volume, but only as probes for reading the pressure (never solved for)."""
from foot import *
from numba import njit
@njit(cache=True)
def inv2(X, seg):
    """b = pi / integral of 1/r^2 over the outline, with its first slopes"""
    o = np.zeros((6, len(X)))
    for i in range(len(X)):
        f = fx = fy = 0.
        for e in range(len(seg)):
            ax, ay, bx, by = seg[e]; L = math.sqrt((bx-ax)**2+(by-ay)**2); tx, ty = (bx-ax)/L, (by-ay)/L; nx, ny = -ty, tx; d = (X[i, 0]-ax)*nx+(X[i, 1]-ay)*ny; t1 = (X[i, 0]-bx)*tx+(X[i, 1]-by)*ty; t2 = t1+L
            if abs(d) < 1e-12: d = 1e-12
            g = math.atan2(d*L, d*d+t1*t2)/d; r1, r2 = t1*t1+d*d, t2*t2+d*d; ft = 1/r2-1/r1; fd = -g/d-(t2/r2-t1/r1)/d; f += g; fx += ft*tx+fd*nx; fy += ft*ty+fd*ny
        o[0, i] = math.pi/f; o[1, i] = -math.pi*fx/f**2; o[2, i] = -math.pi*fy/f**2
    return o
class At:
    def __init__(s, B, rate=0., old=None, read=None): s.B, s.rate, s.o, s.rd = B, rate, old, read or {}
    def value(s, f): return s.B[f][0]
    def slope(s, f): return s.B[f][1]
    def old(s, f, what='value'): return s.o[f]
    def read(s, n): return s.rd.get(n, 0.)
class MScene(FScene):
    def __init__(s, bodies, laws, fields=(('v', 'flow'),), still=1, readp=0, **q):
        super().__init__(bodies, **q); s.laws, s.fields, s.off, s.still = laws, fields, {}, still; o = 0; dead = []
        for b in bodies: b.n1 = (len(b.ks[0])-b.p-1)*(len(b.ks[1])-b.p-1); b.nv = b.nt+sum(1 for e in b.ext if e[0] <= len(b.fine))
        s.want = {(w, r) for r, ll in enumerate(laws) for l in ll for w in l.wants()}; n = s.nroom; a, c = np.divmod(np.arange(n), s.nn[1]); d0 = (a < 1) | (a >= s.nn[0]-1) | (c < 1) | (c >= s.nn[1]-1); s.npart = len(s.prt)
        for f, k, *i in fields:
            if k == 'flow':
                s.off[f] = o; o += s.N; dead.append(s.dead_)
                for r, b in enumerate(bodies):
                    if (f, r+1) in s.want or readp: s.off[f, r+1] = o; o += 2*b.nv; dead.append(np.full(2*b.nv, (f, r+1) not in s.want))
            elif k == 'inner': b = bodies[i[0]-1]; s.off[f] = o; o += s.N+2*b.nv; dead.append(np.r_[s.dead_, np.zeros(2*b.nv, bool)])
            else:
                s.off[f] = o; m = 3*n+s.npart*len(s.Ls)*n; o += m; dead.append(np.tile(d0, m//n)); s.off[f, 'S'] = []
                for r, b in enumerate(bodies): s.off[f, 'S'].append(o); nb = b.nv*(1+still); m = nb+len(s.pose)*n*(len(bodies)-1); o += m; dead.append(np.r_[np.zeros(nb, bool), np.tile(d0, len(s.pose)*(len(bodies)-1))])
        s.M = o; s.dd = np.concatenate(dead)
    def Sval(s, i, X, Y, put, ind=None):
        """rest splines of body i (with finer ones at inner corners, and copies for separate pieces) at rest jets X, Y: columns 0 .. nv-1"""
        b = s.b[i]; x0, y0 = np.clip(X[0], b.lo[0]+1e-9, b.hi[0]-1e-9), np.clip(Y[0], b.lo[1]+1e-9, b.hi[1]-1e-9); cc = 0; q0 = {}
        for l, e in enumerate(b.ext):
            if e[0] <= len(b.fine): q0[l] = b.nt+cc; cc += 1
        for k, (ks, idx) in enumerate([(b.ks, None)]+b.fine):
            I, T = tens(ks, (b.p, b.p), x0, y0); T = jpush((X, Y), T)
            for l, c in q0.items():
                e = b.ext[l]
                if e[0] == k:
                    p, q = np.nonzero(I == e[1])
                    if len(p): put(np.full((len(p), 1), c), jmul(ind[:, p, l], T[:, p, q])[:, :, None], p)
            if idx is None: put(I, T, np.arange(len(x0)))
            else:
                J = idx[I]; m = np.flatnonzero((J >= 0).any(1))
                if len(m): put(np.maximum(J[m], 0), np.where(J[m] >= 0, T[:, m], 0.), m)
    def lay(s, d, L): e = d[0]; x = np.exp(-e/L); return jfun(d, 1-x, x/L, -x/L**2)
    def pressed(s, i, xy, put):
        """functions that follow every other body's present edge, inside body i and read by the water at its face"""
        b = s.b[i]; jj = 0; y = np.stack([xy[0][0], xy[1][0]], 1)
        for j in range(len(s.b)):
            if j == i: continue
            d = dist.avg(y, s.b[j].seg, np.zeros((len(s.b[j].seg), 0, 4)))[0].T[:6]; m = np.flatnonzero(d[0] < s.DP)
            if len(m):
                I, T = tens(s.kr, (s.pr, s.pr), y[m, 0], y[m, 1]); c = jsm(d[:, m], s.DP)
                for k, L in enumerate(s.pose): put(I+b.nv*(1+s.still)+(jj*len(s.pose)+k)*s.nroom, jpush((xy[0][:, m], xy[1][:, m]), jmul(jmul(s.lay(d[:, m], L), c), T)), m)
            jj += 1
    def plain(s, f, x, r):
        """rows (value, slope x, slope y) of a plain field at points of stuff r"""
        rr, cc, vv = [], [], []; n = len(x); o = s.off[f]; oS = s.off[f, 'S']
        def add(I, T, p): rr.append(np.repeat(p, I.shape[1])); cc.append(I.ravel()); vv.append(T[:3].reshape(3, -1))
        if r:
            b = s.b[r-1]; J = b.mp.inv(x); s.Sval(r-1, *J, lambda I, T, p: add(I+oS[r-1], T, p), s.own(b, J) if b.ext else None); s.pressed(r-1, (jx(x, 0), jx(x, 1)), lambda I, T, p: add(I+oS[r-1], T, p))
            if s.still: fac = inv2(x, b.seg); s.Sval(r-1, *J, lambda I, T, p: add(I+oS[r-1]+b.nv, jmul(fac[:, p], T), p), s.own(b, J) if b.ext else None)
        else:
            xj = (jx(x, 0), jx(x, 1)); av = [dist.avg(x, g, C) for _, g, C in s.prt]; W = []
            for d in (0, 1):
                for sg, L in ((1., 0.), (-1., s.room[d])): w = np.zeros((6, n)); w[0] = sg*(x[:, d]-L); w[1+d] = sg; W.append(w)
            ds = [a[0].T[:6] for a in av]+W; inv = [jfun(d, 1/d[0], -1/d[0]**2, 2/d[0]**3) for d in ds]; T_ = sum(inv); U = jone(n); V = [np.zeros((6, n)), np.zeros((6, n))]; I, T = tens(s.kr, (s.pr, s.pr), x[:, 0], x[:, 1])
            for k, (i, _, _) in enumerate(s.prt):
                w = s.b[i].w; m = np.flatnonzero(ds[k][0] < w)
                if not len(m): continue
                H = -s.gap(k, ds, m, 1e6); H[0] += 1; d = ds[k][:, m]; e = d[0]/w; q = 1-e*e; H = jmul(H, jfun(d, q*q, -4*e*q/w, (-4*q+8*e*e)/w**2)); U[:, m] -= H; A = av[k][1].transpose(1, 2, 0)[:, :, m]
                for c in (0, 1): V[c][:, m] += jmul(H, xj[c][:, m]-A[c])
                s.Sval(i, A[2], A[3], lambda I_, T2, p, m=m, H=H, i=i: add(I_+oS[i], jmul(H[:, p], T2), m[p]), dist.avg(x[m], *s.mark[k])[1].transpose(2, 0, 1) if s.mark[k] else None); s.pressed(i, (A[0], A[1]), lambda I_, T2, p, m=m, H=H, i=i: add(I_+oS[i], jmul(H[:, p], T2), m[p]))
            al = np.arange(n); add(I+o, jmul(U, T), al); m = np.flatnonzero(U[0] < 1)
            for c in (0, 1):
                if len(m): add(I[m]+o+(1+c)*s.nroom, jmul(V[c][:, m], T[:, m]), m)
            for k in range(s.npart):
                m = np.flatnonzero(ds[k][0] < s.D); d = ds[k][:, m]
                if not len(m): continue
                Tm = jmul(jmul(jdiv(inv[k][:, m], T_[:, m]), jsm(d, s.D)), T[:, m])
                for l, L in enumerate(s.Ls): add(I[m]+o+(3+k*len(s.Ls)+l)*s.nroom, jmul(s.lay(d, L), Tm), m)
        rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv, 1); g = [sp.csr_matrix((v, (rr, cc)), (n, s.M)) for v in vv]; return g[0], [g[1], g[2]]
    def vec(s, r, x, o, fac):
        """rest splines x fac x room directions: rows of value and slope, columns o, o + nv"""
        b = s.b[r-1]; J = b.mp.inv(x); rr, cc, vv = [], [], []
        def add(I, T, p): T = T if fac is None else jmul(fac[:, p], T); rr.append(np.repeat(p, I.shape[1])); cc.append(I.ravel()); vv.append(T.reshape(6, -1))
        s.Sval(r-1, *J, add, s.own(b, J) if b.ext else None); rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv, 1); g = lambda k, d: sp.csr_matrix((vv[k], (rr, cc+o+d*b.nv)), (len(x), s.M)); return g
    def motion(s, f, r, x, o, fac):
        """speeds and slopes: curls of the coat's own functions + (o given) rest splines x fac x room directions"""
        g = [sp.csr_matrix((a.data, a.indices+s.off[f], a.indptr), (len(x), s.M)) for a in s.rows(x, np.full(len(x), r))]; v = [g[1], -g[0]]; D = {(0, 0): g[3], (0, 1): g[4], (1, 0): -g[2], (1, 1): -g[3]}
        if o is not None:
            h = s.vec(r, x, o, fac)
            for c in (0, 1):
                v[c] = v[c]+h(0, c)
                for d in (0, 1): D[c, d] = D[c, d]+h(1+d, c)
        return v, D
    def basis(s, r, x):
        B = {}
        for f, k, *i in s.fields:
            if k == 'plain': B[f] = s.plain(f, x, r)
            elif k == 'flow':
                b = s.b[r-1]; B[f] = s.motion(f, r, x, s.off.get((f, r)), None if (f, r) not in s.off else inv2(x, b.seg))
            elif i[0] == r:
                B[f] = s.motion(f, r, x, s.off[f]+s.N, None)
        return B
    def assemble(s, x, w, lab, loads, chunk=5000):
        """loads: (field, stuff, f(points) -> amount per volume; two columns for a motion)"""
        R = len(s.b)+1; s.Ks = [np.zeros((s.M, s.M)) for _ in range(R)]; s.Fs = np.zeros((R, s.M, len(loads))); s.nf = 0
        for r in range(R):
            t = np.flatnonzero(lab == r)
            for q in np.array_split(t, max(1, len(t)//chunk)):
                B = s.basis(r, x[q]); at = At(B); A = [sp.diags(np.sqrt(w[q]*row.w))@sum(row.A.values()) for l in s.laws[r] for row in l.rows(at)]; A = sp.vstack(A).tocsr(); s.nf = max(s.nf, int(np.diff(A.indptr).max())); G = (A.T@A).tocoo(); np.add.at(s.Ks[r], (G.row, G.col), G.data)
                for j, (f, r_, g) in enumerate(loads):
                    if r_ != r: continue
                    v = g(x[q]); V = B[f][0]
                    if isinstance(V, list):
                        for c in (0, 1): s.Fs[r, :, j] += V[c].T@(v[:, c]*w[q])
                    else: s.Fs[r, :, j] += V.T@(v*w[q])
        s.dead_f = s.dd; s.K = sum(s.Ks); s.F = s.Fs.sum(0); return s
    def solve(s, reg=1e-13, it=10):
        k = s.dead_; s.dead_ = s.dd; super().solve(reg, it); s.dead_ = k; return s
    def at(s, r, x, f):
        """value and slopes of the answers at points of stuff r"""
        v, D = s.basis(r, x)[f]
        if isinstance(v, list): return np.stack([a@s.c for a in v], 1), np.stack([np.stack([D[i, j]@s.c for j in (0, 1)], 1) for i in (0, 1)], 1)
        return v@s.c, np.stack([a@s.c for a in D], 1)
    def pull(s, f, i, phi, side=1):
        """flux out of body i weighed by phi (function of the REST place, in the body's splines): the body's own half of the sums; side = 0: the same from the others' halves"""
        b = s.b[i-1]; g = [np.linspace(b.lo[d]+1e-6, b.hi[d]-1e-6, 25) for d in (0, 1)]; X = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 2); I, T = tens(b.ks, (b.p, b.p), X[:, 0], X[:, 1]); A = np.zeros((len(X), b.n1)); np.put_along_axis(A, I, T[0], 1); c = np.linalg.lstsq(A, phi(X[:, 0], X[:, 1]), rcond=None)[0]; o = s.off[f, 'S'][i-1]; q = np.arange(o, o+b.n1); K = s.Ks[i] if side else s.K-s.Ks[i]; F = s.Fs[i] if side else s.F-s.Fs[i]; z = c@(F[q]-K[q]@s.c); return z if side else -z
    def pressure(s, f, r, others, loads, x, w, lab, coarse=1, chunk=5000):
        """pressure in stuff r READ BY PULL: whatever the other laws of the stuff leave unbalanced on every function that is still on the face is the pressure's push on it.
        No stiffness enters. Read as rest splines (degree 2, spacing of the body's grid x coarse), least misfit measured in the strain energy of those functions; mean over the body 0"""
        o = s.off[f, r]; b = s.b[r-1]; q = np.arange(o, o+2*b.nv); t = np.flatnonzero(lab == r); lo, hi = b.sh.box; g = [knots(np.linspace(a, c, max(1, round((c-a)/(coarse*(k[-1]-k[0])/(len(k)-2*b.p-1))))+1), 2) for a, c, k in zip(lo, hi, b.ks)]; m = (len(g[0])-3)*(len(g[1])-3); A = 0; B = 0; R = 0; M = 0; one = 0
        def P(y): J = b.mp.inv(y); I, T = tens(g, (2, 2), *[np.clip(J[d][0], lo[d]+1e-9, hi[d]-1e-9) for d in (0, 1)]); return sp.csr_matrix((T[0].ravel(), (np.repeat(np.arange(len(y)), 9), I.ravel())), (len(y), m))
        for c in np.array_split(t, max(1, len(t)//chunk)):
            Bs = s.basis(r, x[c]); at = At(Bs); W = sp.diags(w[c]); D = Bs[f][1]; dv = (D[0, 0]+D[1, 1]).tocsc()[:, q].tocsr(); p_ = P(x[c]); B = B+(dv.T@W@p_).toarray(); M = M+(p_.T@W@p_).toarray(); one = one+p_.T@w[c]
            for l in others:
                for row in l.rows(at): a = sum(row.A.values()).tocsc(); a_ = a[:, q].tocsr(); e = sp.diags(w[c]*row.w); A = A+(a_.T@e@a_).toarray(); R = R-a_.T@(e@(a@s.c))
            for j, (f_, r_, h) in enumerate(loads):
                if r_ == r and f_ == f:
                    v = h(x[c]); y = np.zeros((len(q), len(loads)))
                    for d in (0, 1): y[:, j] += Bs[f][0][d].tocsc()[:, q].T@(v[:, d]*w[c])
                    R = R+y
        k = np.flatnonzero(np.diag(A) > 1e-26*np.diag(A).max()); d = 1/np.sqrt(np.diag(A)[k]); L = la.cho_factor(A[np.ix_(k, k)]*d[:, None]*d+1e-11*np.eye(len(k))); B_, R_ = B[k]*d[:, None], R[k]*d[:, None]; S = B_.T@la.cho_solve(L, B_); y = B_.T@la.cho_solve(L, R_); h = 1/np.sqrt(np.diag(M)+1e-30); live = np.diag(M) > 1e-12*np.diag(M).max(); S = S[np.ix_(live, live)]; y = y[live]; h = h[live]; n_ = one[live]*h; ev, U = la.eigh(S*h[:, None]*h/1.+np.outer(n_, n_)/(n_@n_)*np.trace(S*h*h[:, None])/len(h)); z = h[:, None]*(U@((U.T@(h[:, None]*y))/np.maximum(ev, 1e-10*ev.max())[:, None])); a = np.zeros((m, z.shape[1])); a[live] = z; a -= (one@a)/one.sum(); return lambda y: -(P(y)@a), ev.min()/ev.max()
