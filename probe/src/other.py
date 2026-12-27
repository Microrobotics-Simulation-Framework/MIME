"""The other side of the second form's energy: a stress field gives a number the true energy cannot pass. Plane, all materials of IFACE (n = 1)."""
import math, numpy as np, scipy.sparse as sp, scipy.linalg as sl, mscene as ms, mref
TH = 1e-3
def bs(p, t):
    """cardinal B-spline of degree p on [0, p+1], and slope"""
    if p == 0: return ((t >= 0) & (t < 1))*1.
    return (t*bs(p-1, t)+(p+1-t)*bs(p-1, t-1))/p
def one(p, x, i0, h):
    """values, slopes and numbers of the p+1 functions alive at x"""
    y = x/h; k = np.floor(y).astype(int); V, D, I = [], [], []
    for j in range(p+1):
        i = k-j; t = y-i; V.append(bs(p, t)); D.append((bs(p-1, t)-bs(p-1, t-1))/h); I.append(i-i0)
    return np.array(V), np.array(D), np.array(I)
def cut(P, T, tag, h, off):
    """triangles cut along the lattice lines"""
    e = P[T]
    for ax in (0, 1):
        lo, hi = e[..., ax].min(), e[..., ax].max()
        for k in range(int(math.floor((lo-off[ax])/h)), int(math.ceil((hi-off[ax])/h))+1):
            c = off[ax]+k*h; d = e[..., ax]-c; d[abs(d) < 1e-12] = 0; x = (d.min(1) < 0) & (d.max(1) > 0)
            if not x.any(): continue
            a, dd, tt = e[x], d[x], tag[x]; s = np.sign(dd); pos = (s > 0).sum(1); neg = (s < 0).sum(1)
            lone = np.where((pos == 1) & (neg == 2), s.argmax(1), np.where((neg == 1) & (pos == 2), s.argmin(1), np.abs(s).argmin(1))); r = np.arange(len(a)); A, B, C = (a[r, (lone+j) % 3] for j in range(3)); dA, dB, dC = (dd[r, (lone+j) % 3] for j in range(3)); mid = dA == 0; new, nt = [], []
            z = ~mid
            if z.any():
                AB = A[z]+(dA/(dA-dB+1e-300))[z, None]*(B-A)[z]; AC = A[z]+(dA/(dA-dC+1e-300))[z, None]*(C-A)[z]; new += [np.stack([A[z], AB, AC], 1), np.stack([AB, B[z], C[z]], 1), np.stack([AB, C[z], AC], 1)]; nt += [tt[z]]*3
            if mid.any(): BC = B[mid]+(dB/(dB-dC))[mid, None]*(C-B)[mid]; new += [np.stack([A[mid], B[mid], BC], 1), np.stack([A[mid], BC, C[mid]], 1)]; nt += [tt[mid]]*2
            e = np.concatenate([e[~x]]+new); tag = np.concatenate([tag[~x]]+nt)
    return e, tag
def kern(X, a, b, kmax):
    """integrals along a..b of s^k/(z-t) and s^k (conj z - conj t)/(z-t)^2 ds, k = 0..kmax"""
    z = X[:, 0]+1j*X[:, 1]; t0 = complex(*a); e = complex(*b)-t0; L = abs(e); e /= L; y = (z-t0)/e; et = y.imag; J = [np.log(y/(y-L))]; K = [1/(y-L)-1/y]
    for k in range(1, kmax+1): K.append(y*K[-1]-J[-1]); J.append(y*J[-1]-L**k/k)
    return [j/e for j in J], [(j-2j*et*k)*e.conjugate()/e**2 for j, k in zip(J, K)]
def stress(I1, I2, F, slip):
    """xx, yy, xy of a line source of density F: force, or slip (no net force)"""
    c = 1/(4*math.pi); g = -F*c; p1 = g*I1; s = (-np.conj(g) if not slip else np.conj(g))*I1-g*I2          # s = conj z phi'' + psi'
    m = 2*p1.real; return m-s.real, m+s.real, s.imag
def arcs(P, L):
    """outline cut at corners into chains of sides, each chain in panels of length about L: list of (sides, arc positions, number of panels, chain length)"""
    n = len(P); e = np.roll(P, -1, 0)-P; l = np.hypot(*e.T); d = e/l[:, None]; q = np.roll(d, 1, 0); turn = np.abs(np.arctan2(q[:, 0]*d[:, 1]-q[:, 1]*d[:, 0], (q*d).sum(1))); c = np.flatnonzero(turn > .3); o = []
    if not len(c): c = np.array([0])
    for i, s in enumerate(c):
        f = c[(i+1) % len(c)]; m = (f-s) % n or n; ix = (s+np.arange(m)) % n; w = l[ix]; o.append((ix, np.r_[0, np.cumsum(w)], max(1, int(math.ceil(w.sum()/L-1e-9)))))
    return o, len(c) == 1 and turn[c[0]] < .3
def lat(X, h, off, deg, box):
    """the five sparse tables of one lattice: columns (part, i, j) numbered over the whole box"""
    x, y = X[:, 0]-off[0], X[:, 1]-off[1]; i0 = [int(math.floor((box[0][d]-off[d])/h))-deg-1 for d in (0, 1)]; n0 = [int(math.floor((box[1][d]-off[d])/h))-i0[d]+2 for d in (0, 1)]; N = len(X); at = 0; C = {}; m = n0[0]*n0[1]; mid = []
    for nm, (p, r) in dict(xx=(deg, deg-2), yy=(deg-2, deg), xy=(deg-1, deg-1)).items():
        Vx, Dx, Ix = one(p, x, i0[0], h); Vy, Dy, Iy = one(r, y, i0[1], h); col = np.array([at+Ix[i]*n0[1]+Iy[j] for i in range(p+1) for j in range(r+1)]).T.ravel(); rw = np.repeat(np.arange(N), (p+1)*(r+1))
        C[nm] = [sp.csr_matrix((np.array([A[i]*B[j] for i in range(p+1) for j in range(r+1)]).T.ravel(), (rw, col)), (N, 3*m)) for A, B in ((Vx, Vy), (Dx, Vy), (Vx, Dy))]; at += m
        I, J = np.meshgrid(np.arange(n0[0]), np.arange(n0[1]), indexing='ij'); mid.append(np.stack([off[0]+(I.ravel()+i0[0]+(p+1)/2)*h, off[1]+(J.ravel()+i0[1]+(r+1)/2)*h, 0*I.ravel()+(p+1)/2*h, 0*J.ravel()+(r+1)/2*h], 1))
    return [C['xx'][0], C['yy'][0], C['xy'][0], C['xx'][1]+C['xy'][2], C['xy'][1]+C['yy'][2]], np.concatenate(mid)
MODES = [([1, 0], np.zeros((2, 2))), ([0, 1], np.zeros((2, 2))), ([0, 0], np.eye(2)), ([0, 0], np.diag([1., -1])), ([0, 0], np.array([[0, 1.], [1, 0]])), ([0, 0], np.array([[0, -1.], [1, 0]]))]
def korn(room, open_):
    """smallest of (int 2 D:D) / (int v^2 + int over open sides v^2), v = 0 on the closed sides; halved because the mesh gives it from above"""
    if not open_: Q = np.asarray(room); return None
    from scipy.sparse.linalg import eigsh
    R = np.array(room); sc = dict(room=room, bodies=[], fluid=ms.mat(), a=0.); P, T, _ = mref.mesh(sc, 1.); E = np.sort(np.concatenate([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]]), 1); u, inv = np.unique(E, axis=0, return_inverse=True); n = len(P); D = np.hstack([T, n+inv.ravel().reshape(3, -1).T]); xy = np.vstack([P, P[u].mean(1)]); nv = len(xy); e = P[T]; M = np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 1); dt = abs(np.linalg.det(M)); Mi = np.linalg.inv(M); gl = np.stack([-Mi.sum(2), Mi[:, :, 0], Mi[:, :, 1]], 2)
    G = np.einsum('qab,tdb->tqad', np.asarray(mref.DN).transpose(0, 1, 2) if mref.DN.shape[0] == 16 else mref.DN.transpose(2, 0, 1), gl); w = dt[:, None]*mref.WQ/mref.WQ.sum()/2; r, c = np.repeat(D, 6, 1).ravel(), np.tile(D, (1, 6)).ravel(); A = lambda a, b: sp.csr_matrix((np.einsum('tq,tqi,tqj->tij', w, G[..., a], G[..., b]).ravel(), (r, c)), (nv, nv)); xx, yy, xy_ = A(0, 0), A(1, 1), A(0, 1)
    K = sp.bmat([[2*xx+yy, xy_.T], [xy_, xx+2*yy]]).tocsr(); m = sp.csr_matrix((np.einsum('tq,qi,qj->tij', w, mref.N, mref.N).ravel(), (r, c)), (nv, nv)).tolil(); on = lambda i: ms.segd(xy, np.array([R[i], R[(i+1) % len(R)]])) < 1e-9; fx = np.zeros(nv, bool)
    for i in range(len(R)):
        if i not in open_: fx |= on(i)
    for i in open_:
        k = np.flatnonzero(on(i)[u].all(1) & on(i)[n:]) if False else [q for q in range(len(u)) if on_(xy, u[q], R, i)]
        for q in k:
            I = [u[q][0], u[q][1], n+q]; L = np.hypot(*(xy[I[0]]-xy[I[1]])); m[np.ix_(I, I)] += L/30*np.array([[4, -1, 2], [-1, 4, 2], [2, 2, 16]])
    m = m.tocsr(); f = np.flatnonzero(~np.r_[fx, fx]); return .5*float(eigsh(K[f][:, f].tocsc(), 1, sp.block_diag([m, m]).tocsr()[f][:, f].tocsc(), sigma=0)[0][0])
def on_(xy, e, R, i): a, b = R[i], R[(i+1) % len(R)]; t = (b-a)/np.hypot(*(b-a)); return all(abs(np.cross2(xy[k]-a, t)) < 1e-9 if False else abs((xy[k]-a)[0]*t[1]-(xy[k]-a)[1]*t[0]) < 1e-9 for k in e)
class Other:
    def __init__(s, sc, hd=.5, off=(.17, .29), q=1., layers=True, pan=None, w=None, share=TH, deg=3, act=None, step=.7, room=1500):
        """act: {level: numbers of the finer functions in use}"""
        s.sc = sc; F, B = sc['fluid'], sc['bodies']; s.mats = mats = [F]+[b['mat'] for b in B]; a = sc['a']; act = s.act = act or {}; R = np.array(sc['room']); s.box = (R.min(0), R.max(0)); P, T, tag = mref.mesh(sc, q); e, tag = cut(P, T, tag, hd, off); s.hd, s.off, s.deg = hd, off, deg
        for l in sorted(act):
            mid = lat(np.zeros((1, 2))+R[0], hd/2**l, off, deg, s.box)[1][act[l]]; c, r = (e.max(1)+e.min(1))/2, (e.max(1)-e.min(1))/2; hit = np.zeros(len(e), bool)
            for z in mid: hit |= (abs(c-z[:2]) < r+z[2:]).all(1)
            v = e[hit].reshape(-1, 2); e1, t1 = cut(v, np.arange(len(v)).reshape(-1, 3), tag[hit], hd/2**l, off); e, tag = np.concatenate([e[~hit], e1]), np.concatenate([tag[~hit], t1])
        J = abs((e[:, 1, 0]-e[:, 0, 0])*(e[:, 2, 1]-e[:, 0, 1])-(e[:, 2, 0]-e[:, 0, 0])*(e[:, 1, 1]-e[:, 0, 1])); ok = J > 1e-16; e, tag, J = e[ok], tag[ok], J[ok]
        X = np.einsum('qa,tad->tqd', mref.LAM, e).reshape(-1, 2); W = (J[:, None]*mref.WQ/mref.WQ.sum()/2).ravel(); tg = np.repeat(tag, len(mref.WQ)); s.m = m = len(sc['loads']); rig = np.array([x['mu'] is None for x in mats]); mumin = min(x['mu'] for x in mats if x['mu'] is not None); soft = ~rig[tg]; N0 = len(X)
        # the room's own constant; open sides get points of their own
        Q = ms.rot(R, -sc['frame'][0]); kp = korn(sc['room'], sc['open']) or math.pi**2*(1/np.ptp(Q[:, 0])**2+1/np.ptp(Q[:, 1])**2); lam1 = share*mumin*kp; mu = np.array([(x['mu'] or 1)*(1-share) for x in mats]); cc = np.array([x['k']+a*x['rho']+lam1 for x in mats]); ar = np.array([a*x['rho'] for x in mats])
        xs, ws, no, ps = [], [], [], []; gx_, gw_ = np.polynomial.legendre.leggauss(8)
        for i in sc['open']:
            p0, p1 = R[i], R[(i+1) % len(R)]; L = np.hypot(*(p1-p0)); k = 60; t = ((np.arange(k)[:, None]+(gx_+1)/2)/k).ravel(); xs.append(p0+t[:, None]*(p1-p0)); ws.append(np.tile(gw_/2, k)*L/k); no.append(np.tile([(p1-p0)[1]/L, -(p1-p0)[0]/L], (len(t), 1))); ps.append(np.stack([np.full(len(t), sum(l['p'] for l in ls if l.get('side') == i)) for ls in [[l] for l in sc['loads']]+[list(sc['drive'])]]))
        X = np.concatenate([X]+xs); side = np.arange(len(X)) >= N0; W = np.concatenate([W]+ws); tg = np.r_[tg, np.zeros(len(X)-N0, int)]; soft = np.r_[soft, np.ones(len(X)-N0, bool)]; s.X, s.W, s.tg, s.pts = X, W, tg, len(X); s.lam1 = lam1; s.kap = mumin*kp; vol = ~side
        # lattice, all levels
        Tb, use = lat(X, hd, off, deg, s.box); s.mid = {0: use}; u0 = np.unique(np.concatenate([Tb[0].indices, Tb[1].indices, Tb[2].indices])); act[0] = u0; tabs = [[t[:, u0] for t in Tb]]
        for l in sorted(act):
            if l: Tb, s.mid[l] = lat(X, hd/2**l, off, deg, s.box); tabs.append([t[:, act[l]] for t in Tb])
        s.lev = np.concatenate([np.full(len(act[l]), l) for l in sorted(act)]); sxx, syy, sxy, gx, gy = [sp.hstack([t[i] for t in tabs]).tocsr() for i in range(5)]; ns = s.ns = sxx.shape[1]
        # layers in pieces of points
        cols = [[l] for l in sc['loads']]+[list(sc['drive'])]; parts = []; ch = max(2000, int(3e6/max(1, sum(len(b['poly']) for b in B)))); 
        for i in range(0, len(X), ch): parts.append(s.lay(X[i:i+ch], np.where(side, 0, tg)[i:i+ch], rig, cc, cols, layers, pan or hd))
        t0 = np.concatenate([p[0] for p in parts], 2); Dn = np.concatenate([p[1] for p in parts], 2); Dv = np.concatenate([p[2] for p in parts], 2); Rn = parts[0][3]; nd = s.nd = len(Dn); n = s.n = ns+nd
        H = np.zeros((n, n)); g = np.zeros((n, m+1)); c0 = np.zeros(m+1); terms = []
        def sq(wt, As, Ad, b0):
            Aw = As.multiply(wt[:, None]).tocsr(); H[:ns, :ns] += (As.T@Aw).toarray(); terms.append((wt, As, Ad, b0))
            if nd: Z = Aw.T@Ad.T; H[:ns, ns:] += Z; H[ns:, :ns] += Z.T; H[ns:, ns:] += (Ad*wt)@Ad.T
            g[:ns] += Aw.T@b0.T; g[ns:] += (Ad*wt)@b0.T; c0[:] += .5*(wt*b0**2).sum(1)
        w0 = W*soft*vol; sq(w0/mu[tg], (sxx-syy)*.5, (Dn[:, 0]-Dn[:, 1])*.5, (t0[:, 0]-t0[:, 1])*.5); sq(w0/mu[tg], sxy, Dn[:, 2], t0[:, 2])
        lm = np.array([x['lam'] or 0. for x in mats]); has = np.array([x['lam'] is not None and x['mu'] is not None for x in mats]); rt = np.array([x['rate'] or 0. for x in mats]); S_, D_ = (sxx+syy)*.5, (Dn[:, 0]+Dn[:, 1])*.5; b0 = (t0[:, 0]+t0[:, 1])*.5
        if has.any(): bb = b0.copy(); bb[m] += (lm*rt)[tg]; sq(w0*has[tg]/(mu+lm)[tg], S_, D_, bb); c0[m] -= .5*(w0*(has*lm*rt**2)[tg]).sum()
        if rt.any(): wr = w0*(~has*rt)[tg]; g[:ns, m] += S_.T@wr; g[ns:, m] += D_@wr; c0[m] += (b0[m]*wr).sum()-.5*(w0*(~has*mu*rt**2)[tg]).sum(); s.wr = wr
        old = np.zeros((m+1, 2, len(X)))
        if w is not None: old[m] = w(X).T
        for d, G in enumerate((gx, gy)): sq(w0/cc[tg], G, Dv[:, d], ar[tg]*old[:, d])
        free = np.array([False]+[b is None for b in sc['given']], bool); c0[m] -= .5*(W*vol*ar[tg]*(old[m]**2).sum(0)*(soft | free[tg])).sum()
        if side.any():                                                # an open side: the stress there against the pressure told
            nn = np.zeros((len(X), 2)); nn[N0:] = np.concatenate(no); pp = np.zeros((m+1, len(X))); pp[:, N0:] = np.concatenate(ps, 1); dg = sp.diags_array
            for (A1, A2, i1, i2, d) in ((sxx, sxy, 0, 2, 0), (sxy, syy, 2, 1, 1)): sq(W*side/lam1, dg(nn[:, 0])@A1+dg(nn[:, 1])@A2, Dn[:, i1]*nn[:, 0]+Dn[:, i2]*nn[:, 1], t0[:, i1]*nn[:, 0]+t0[:, i2]*nn[:, 1]+pp*nn[:, d])
        for b, body in enumerate(B, 1):
            if not rig[b]: continue
            me = np.flatnonzero((tg == b) & vol); y = X[me]-ms.cen(np.array(body['poly'])); w_ = W[me]; Nb = [np.stack([1+0*w_, 0*w_]), np.stack([0*w_, 1+0*w_]), np.stack([-y[:, 1], y[:, 0]])]; Ga = np.zeros((3, n)); Gb = np.zeros((3, m+1))
            for i, v in enumerate(Nb): Ga[i, :ns] = gx[me].T@(w_*v[0])+gy[me].T@(w_*v[1]); Ga[i, ns:] = -Rn[:, b, i]; Gb[i, m] = ar[b]*(w_*(v*old[m][:, me]).sum(0)).sum()
            U = sc['given'][b-1]
            if U is None: M = cc[b]*np.array([[(w_*(p*r).sum(0)).sum() for r in Nb] for p in Nb]); Mi = np.linalg.inv(M); H += Ga.T@Mi@Ga; g += Ga.T@Mi@Gb; c0 += .5*(Gb*(Mi@Gb)).sum(0)
            else: g[:, m] += np.array(U, float)@Ga
        d = np.sqrt(np.maximum(np.diag(H), 1e-14*np.diag(H).max())); K = H/d/d[:, None]; K[np.diag_indices(n)] += 1e-12; c = sl.cho_factor(K, overwrite_a=True); r = -g/d[:, None]; x = sl.cho_solve(c, r); H /= d; H /= d[:, None]
        for _ in range(3): x += sl.cho_solve(c, r-H@x)
        s.C = .5*(x*(H@x)).sum(0)-(r*x).sum(0)+c0; x = x/d[:, None]; s.x = x; s.P = 2*s.C[:m]; s.J = -s.C[m]; s.T = [t0[:, i]+(np.stack([sxx, syy, sxy][i:i+1])[0]@x[:ns]).T+x[ns:].T@Dn[:, i] for i in range(3)] if False else None
        s.rs = [(wt, k, (As@x[:ns]).T+x[ns:].T@Ad+b) for k, (wt, As, Ad, b) in enumerate(terms)]; s.kind = [0, 1]+([2] if has.any() else [])+[3, 4]; s.gain_room = room; s.stp = step; s.rig = rig; s.vol = vol
    def lay(s, X, tg, rig, cc, cols, layers, pan):
        B = s.sc['bodies']; m = s.m; N = len(X); nm = len(s.mats); t0 = np.zeros((m+1, 3, N)); dense, dv, res = [], [], []
        for b, body in enumerate(B, 1):
            Po = np.array(body['poly']); ce = ms.cen(Po); nn = len(Po); side = [kern(X, Po[i], Po[(i+1) % nn], 2) for i in range(nn)]; E = np.roll(Po, -1, 0)-Po; ln = np.hypot(*E.T); E = E/ln[:, None]; me = tg == b
            def carried(f0, Am, c):                                   # stress with div = -f inside the body, 0 outside
                f0, Am, c = np.array(f0, float), np.array(Am, float), np.array(c, float); sy = (Am+Am.T)/2; om = (Am[1, 0]-Am[0, 1])/2; T_ = np.zeros((3, N))
                def tp(Y): z = Y-c; qv = z@f0+.5*(z@sy*z).sum(1); return np.stack([-qv, -qv, om*(z[:, 1]**2-z[:, 0]**2)/2])
                T_[:, me] = tp(X[me])
                for i in range(nn):
                    no = E[i, 1], -E[i, 0]; t = tp(Po[i]+np.array([0, .5, 1])[:, None]*ln[i]*E[i]); d = -(t[0]*no[0]+t[2]*no[1]+1j*(t[2]*no[0]+t[1]*no[1]))
                    for z, k in enumerate([d[0], (-3*d[0]+4*d[1]-d[2])/ln[i], (2*d[0]-4*d[1]+2*d[2])/ln[i]**2]): T_ += np.array(stress(side[i][0][z], side[i][1][z], k, False))
                return T_
            for j, ls in enumerate(cols):
                for l in ls:
                    if l.get('body') == b-1: t0[j] += carried(l['f0'], l['A'], l['c'])
            if not layers: continue
            if not rig[b] and abs(cc[b]-cc[0]) > 1e-9*cc.max():
                for f0, Am in MODES: dense.append(carried(f0, Am/math.sqrt(ms.area(Po)), ce)); v = np.zeros((2, N)); v[:, me] = -(np.array(f0)+(X[me]-ce)@Am.T/math.sqrt(ms.area(Po))).T; dv.append(v); res.append(np.zeros((nm, 3)))
            ch, loop = arcs(Po, pan)
            for ix, z, k in ch:
                Lc = z[-1]/k; nh = k if loop else k+1; H = np.zeros((nh, 4, N)); V = np.zeros((nh, 2, 3))
                for i, z0, z1 in zip(ix, z[:-1], z[1:]):
                    pa = np.unique(np.r_[z0, z1, [Lc*v for v in range(k+1) if z0+1e-9 < Lc*v < z1-1e-9]])
                    for u0, u1 in zip(pa[:-1], pa[1:]):
                        I1, I2 = side[i] if len(pa) == 2 else kern(X, Po[i]+(u0-z0)*E[i], Po[i]+(u1-z0)*E[i], 1); p = min(k-1, int((u0+u1)/2/Lc)); wd = u1-u0
                        for v, (c0, c1) in ((p, (1-(u0/Lc-p), -1/Lc)), (p+1, (u0/Lc-p, 1/Lc))):
                            a1, a2 = c0*I1[0]+c1*I1[1], c0*I2[0]+c1*I2[1]; H[v % nh] += [a1.real, a1.imag, a2.real, a2.imag]
                            M0 = c0*wd+c1*wd**2/2; M1 = c0*wd**2/2+c1*wd**3/3; pt = Po[i]+(u0-z0)*E[i]-ce; V[v % nh] += [[M0, 0, -(pt[1]*M0+E[i, 1]*M1)], [0, M0, pt[0]*M0+E[i, 0]*M1]]
                for h_, v_ in zip(H, V):
                    for d, Fd in enumerate((1., 1j)): dense.append(np.array(stress(h_[0]+1j*h_[1], h_[2]+1j*h_[3], Fd, not rig[b]))); dv.append(np.zeros((2, N))); r = np.zeros((nm, 3)); r[b] = v_[d] if rig[b] else 0; res.append(r)
        return t0, np.array(dense).reshape(-1, 3, N), np.array(dv).reshape(-1, 2, N), np.array(res).reshape(-1, nm, 3)
    def finer(s, top):
        """which finer functions gain most: each alone, energy it would take off, against the present number, summed over the loads"""
        o = []; m1 = [j for j in range(s.m+1) if abs(s.C[j]) > 1e-300]
        for l in range(0, max(s.act)+1):
            if l+1 > top: continue
            h = s.hd/2**(l+1); Tb, mid = lat(s.X, h, s.off, s.deg, s.box); s.mid[l+1] = mid; cand = np.unique(np.concatenate([Tb[i].indices for i in range(3)]))
            if l: q = s.mid[l][s.act[l]]; tr = __import__('scipy.spatial', fromlist=['cKDTree']).cKDTree(q[:, :2]); cand = cand[tr.query(mid[cand, :2], p=np.inf)[0] < 1.01*2*h]
            if l+1 in s.act: cand = np.setdiff1d(cand, s.act[l+1])
            if not len(cand): continue
            t = [x[:, cand] for x in Tb]; A = {0: (t[0]-t[1])*.5, 1: t[2], 2: (t[0]+t[1])*.5, 3: t[3], 4: t[4]}; r = np.zeros((len(cand), s.m+1)); d = np.zeros(len(cand))
            for (wt, k, v), kd in zip(s.rs, s.kind): a = A[kd]; r += a.T@(v*wt).T; d += a.multiply(a).T@wt
            if hasattr(s, 'wr'): r[:, s.m] += A[2].T@s.wr
            ok = d > 1e-10*d.max(); gn = np.where(ok[:, None], .5*r**2/np.where(ok, d, 1)[:, None], 0)[:, m1]/abs(s.C[m1]); o += [(gn[i].sum(), l+1, cand[i]) for i in range(len(cand))]
        o.sort(reverse=True); tot = sum(x[0] for x in o); c = 0; new = {l: list(v) for l, v in s.act.items() if l}; k = 0
        for g, l, i in o:
            new.setdefault(l, []).append(i); c += g; k += 1
            if c > s.stp*tot or k >= s.gain_room: break
        return {l: np.unique(v) for l, v in new.items()}, tot
def climb(sc, asked=.05, start=.5, rounds=8, most=2500, top=7, log=None, ph=None, **kw):
    """finer cells where they gain most, until two rounds in a row move no number by more than asked/4 and the other side is asked: ph = the answer's own numbers"""
    act = None; o = None; hist = []
    for r in range(rounds):
        o = Other(sc, start, act=act, **kw); hist.append(dict(n=o.n, pts=o.pts, P=o.P.tolist(), J=float(o.J)))
        if log: log(r, o)
        if o.n > most or r == rounds-1 or (ph is not None and ph(o)): break
        act, _ = o.finer(top)
        if sum(map(len, act.values()))+len(o.act[0])+o.nd > most: break
    o.hist = hist; return o
def windows(sc, hd, off, deg, wide=2.5, top=9, cg=1.):
    """finer cells round every outline corner (bodies and room), down to its distance from the next outline (free corner: to 1/8 cell); round outlines: at places nearer than a cell, down to the length over which the gap doubles"""
    R = np.array(sc['room']); outs = [R]+[np.array(b['poly']) for b in sc['bodies']]; box = (R.min(0), R.max(0)); W = {}
    for k, P in enumerate(outs):
        oth = [Q for j, Q in enumerate(outs) if j != k]; ch, loop = arcs(P, 1e9); C = [] if loop else [P[c[0][0]] for c in ch]
        for c in C:
            d = min([ms.segd(c[None], Q)[0] for Q in oth]+[9.]); d = max(d, 1e-9); o = min(hd/8, cg*d) if k else (hd/4 if d > hd else hd/8); l = 1
            while hd/2**(l-1) > o*1.001 and l <= top: W.setdefault(l, []).append((c, wide)); l += 1
        if loop and oth:                                              # smooth outline: nearest points to each other outline
            for Q in oth:
                g = ms.segd(P, Q); i = g.argmin(); g0 = max(g[i], 1e-9)
                if g0 > hd: continue
                near = g < 2*g0+1e-12; ell = max(np.hypot(*(P[near]-P[i]).T).max(), g0); o = cg*ell/2; l = 1
                while hd/2**(l-1) > o*1.001 and l <= top: W.setdefault(l, []).append((P[i], max(wide, 2.5*ell/(hd/2**l)))); l += 1
    act = {}
    for l, cs in W.items():
        h = hd/2**l; mid = lat(R[:1], h, off, deg, box)[1]; on = np.zeros(len(mid), bool)
        for c, w in cs: on |= abs(mid[:, :2]-c).max(1) < w*h
        for b in sc['bodies']:                                        # functions wholly inside a rigid body do nothing
            pass
        act[l] = np.flatnonzero(on)
    return act
