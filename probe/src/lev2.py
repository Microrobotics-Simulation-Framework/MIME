"""2-D moving patch of split cells round a moving smooth porous disc. Own code.
Coarse cells of size 1 (density 1, speed 1, viscosity 1/Re). Velocity: second-order functions on the lattice split once,
written as coarse part + detail. Rows: linear divergence moments, 3 a parent (hard) and 9 more a split cell (strength theta).
Step: implicit Euler; optional skew transport by the old field in the same solve."""
import numpy as np, scipy.sparse as sp, sys, json, time
from pypardiso import PyPardisoSolver

G4x, G4w = np.polynomial.legendre.leggauss(4)

def q2(t):
    return np.array([(1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)]), np.array([4*t-3, 4-8*t, 4*t-1])

def hier1(x):
    """5 functions on [0,1]: coarse at nodes 0,2,4; detail (fine nodal) at nodes 1,3."""
    v = np.zeros((5, len(x))); d = np.zeros((5, len(x)))
    a, b = q2(x); v[[0, 2, 4]] = a; d[[0, 2, 4]] = b
    for k, n in ((0, 1), (1, 3)):
        t = 2*x-k; m = (t >= 0) & (t <= 1); a, b = q2(np.clip(t, 0, 1)); v[n] = a[1]*m; d[n] = 2*b[1]*m
    return v, d

def ramp(s, kind):
    s = np.clip(s, 0., 1.)
    if kind == 'snap': return (s > 0.5)*1.0
    if kind == 'lin': return s
    if kind == 'c1': return s*s*(3-2*s)
    o = np.zeros_like(s); m = (s > 1e-3) & (s < 1-1e-3); o[s >= 1-1e-3] = 1
    o[m] = 1/(1+np.exp(np.clip(1/s[m]-1/(1-s[m]), -700, 700))); return o
def coramp(s, kind):
    """1 - ramp, without cancellation"""
    return ramp(1-np.clip(s, 0., 1.), kind) if kind != 'snap' else 1-ramp(s, kind)

class Rig:
    def __init__(s, Nc=12, Re=1., a=.8, dl=.4, beta=100., transport=False):
        s.Nc, s.nu, s.a, s.dl, s.tr = Nc, 1./Re, a, dl, transport
        s.beta = beta*(s.nu+a)/a**2
        g = np.concatenate([(G4x+1)/4, (G4x+1)/4+.5]); w = np.concatenate([G4w/4, G4w/4])
        s.g = g; v, d = hier1(g); X, Y = np.meshgrid(g, g, indexing='ij')
        s.qx, s.qy = X.ravel(), Y.ravel(); s.w = np.outer(w, w).ravel()
        s.P = np.einsum('ia,jb->ijab', v, v).reshape(25, -1).T
        s.Px = np.einsum('ia,jb->ijab', d, v).reshape(25, -1).T
        s.Py = np.einsum('ia,jb->ijab', v, d).reshape(25, -1).T
        P, Px, Py, W = s.P, s.Px, s.Py, s.w[:, None]
        s.m = P.T@(W*P); xx, yy, xy = Px.T@(W*Px), Py.T@(W*Py), Px.T@(W*Py)
        A = np.block([[2*xx+yy, xy.T], [xy, xx+2*yy]])      # 2 eps:eps ; x-test,y-trial = int d_y v_x d_x u_y
        s.Ae = A*s.nu; s.Me = np.kron(np.eye(2), s.m)
        q = []
        for i in (0, 1):
            for j in (0, 1):
                on = (X.ravel()//.5 == i) & (Y.ravel()//.5 == j)
                xc, yc = X.ravel()-(.25+.5*i), Y.ravel()-(.25+.5*j)
                q += [2.*on, 2*12**.5*2*xc*on, 2*12**.5*2*yc*on]
        q = np.array(q); par = np.array([1+0*s.qx, 12**.5*(s.qx-.5), 12**.5*(s.qy-.5)])
        c = par@(s.w[:, None]*q.T); U, S, V = np.linalg.svd(c); s.Q = np.vstack([c, V[3:]])@q
        s.Be = -np.hstack([(s.Q*s.w)@Px, (s.Q*s.w)@Py])
        # numbering
        n1 = 4*Nc+1; s.n1 = n1; s.nn = n1*n1
        ci, cj = np.meshgrid(np.arange(Nc), np.arange(Nc), indexing='ij'); s.ci, s.cj = ci.ravel(), cj.ravel(); s.nc = Nc*Nc
        li, lj = np.meshgrid(np.arange(5), np.arange(5), indexing='ij')
        s.en = (4*s.ci[:, None]+li.ravel())*n1+4*s.cj[:, None]+lj.ravel()
        I, J = np.meshgrid(np.arange(n1), np.arange(n1), indexing='ij')
        s.det = ((I % 2 == 1) | (J % 2 == 1)).ravel(); bd = ((I == 0) | (J == 0) | (I == n1-1) | (J == n1-1)).ravel()
        # cells that hold each detail node (up to two)
        s.own = np.full((s.nn, 2), -1)
        for k in range(25):
            for c in range(s.nc):
                n = s.en[c, k]
                if s.det[n]: s.own[n, 0 if s.own[n, 0] < 0 else 1] = c
        free = np.concatenate([~bd, ~bd]); s.nf = int(free.sum()); s.fmap = np.full(2*s.nn, -1); s.fmap[free] = np.arange(s.nf)
        s.free = np.flatnonzero(free); s.N = s.nf+12*s.nc
        ev = np.hstack([s.fmap[s.en], s.fmap[s.en+s.nn]]); er = s.nf+np.arange(12*s.nc).reshape(-1, 12); s.ev, s.er = ev, er
        # pattern
        Ed = np.hstack([ev, er]); r = np.repeat(Ed, 62, 1).ravel(); c = np.tile(Ed, (1, 62)).ravel()
        ok = (r >= 0) & (c >= 0); pat = sp.csr_matrix((np.ones(ok.sum()), (r[ok], c[ok])), (s.N, s.N)); pat.sort_indices()
        s.ip, s.ix = pat.indptr, pat.indices; s.row = np.repeat(np.arange(s.N), np.diff(s.ip)); key = s.row*s.N+s.ix
        s.pos = np.full(len(r), len(key)); s.pos[ok] = np.searchsorted(key, r[ok]*s.N+c[ok]); s.pos = s.pos.reshape(s.nc, 62, 62)
        s.nz = len(key); s.dg = np.searchsorted(key, np.arange(s.N)*(s.N+1))
        def glob(E):
            E = np.broadcast_to(E, (s.nc, 62, 62)); return np.bincount(s.pos.ravel(), E.ravel(), s.nz+1)[:-1]
        Z = np.zeros((62, 62)); Z[:50, :50] = s.Me; s.dM = glob(Z); Z = np.zeros((62, 62)); Z[:50, :50] = s.Ae; s.dA = glob(Z)
        Z = np.zeros((62, 62)); Z[50:, :50] = s.Be; Z[:50, 50:] = s.Be.T; s.dB = glob(Z)
        s.M = sp.csr_matrix((s.dM, s.ix, s.ip), (s.N, s.N))[:s.nf, :s.nf]; s.B = sp.csr_matrix((s.dB, s.ix, s.ip), (s.N, s.N))[s.nf:, :s.nf]
        s.mjj = s.M.diagonal(); s.ajj = s.dA[s.dg][:s.nf]
        lu = sp.linalg.splu(s.M.tocsc()); c0 = (Nc//2)*Nc+Nc//2; b = s.B[12*c0+3:12*c0+12].toarray().T; s.sd = (b*lu.solve(b)).sum(0)
        s.nofr = s.free % s.nn; s.drop = s.nf    # first parent mean row is dependent
        s.pv = s.pos[:, :50, :50]; s.ps = None
    def nodeth(s, th):
        o = np.ones(s.nn); d = s.det; a, b = s.own[d].T; o[d] = th[a]*np.where(b >= 0, th[b], 1.); return o[s.nofr]
    def nodeco(s, th, co):
        o = np.zeros(s.nn); d = s.det; a, b = s.own[d].T; tb = np.where(b >= 0, th[b], 1.); cb = np.where(b >= 0, co[b], 0.)
        o[d] = co[a]+cb-co[a]*cb; return o[s.nofr]
    def strength(s, X, Rp, Wd, kind):
        r = np.hypot(s.ci+.5-X[0], s.cj+.5-X[1]); q = (Rp+Wd-r)/Wd; return ramp(q, kind), coramp(q, kind)
    def mask(s, X):
        near = np.flatnonzero(np.hypot(s.ci+.5-X[0], s.cj+.5-X[1]) < s.a+s.dl+.75)
        r = np.hypot(s.ci[near][:, None]+s.qx-X[0], s.cj[near][:, None]+s.qy-X[1])
        t = np.clip((s.a+s.dl-r)/(2*s.dl), 0, 1); return near, s.beta*s.w*t**4*(35-84*t+70*t*t-20*t**3)
    def solve(s, data, rhs):
        A = sp.csr_matrix((data, s.ix, s.ip), (s.N, s.N)); 
        if s.ps is None: s.ps = PyPardisoSolver(mtype=11); s.ps.set_iparm(8, 3); s.new = True
        for tr in range(2):
            if s.new: s.ps.set_phase(11); s.ps._call_pardiso(A, rhs); s.new = False
            s.ps.set_phase(23); x = s.ps._call_pardiso(A, rhs).ravel(); res = np.abs(A@x-rhs).max()/np.abs(rhs).max()
            for more in range(4):         # further refinement by hand
                if res < 1e-13: break
                r = rhs-A@x; s.ps.set_phase(33); y = x+s.ps._call_pardiso(A, r).ravel(); r2 = np.abs(A@y-rhs).max()/np.abs(rhs).max()
                if r2 >= res: break
                x, res = y, r2
            if res < 1e-11: break
            s.new = True
        return x, res
    def step(s, u, X, U, dt, thn, con, tho, coo, rate=1., coef=False, soft=True):
        """u: unscaled coefficients (coarse and detail) of the old field. Returns the new ones, force on the fluid, residual."""
        nf = s.nf; tn, to = s.nodeth(thn), s.nodeth(tho); cn = s.nodeco(thn, con)
        rt = np.sqrt(tn); sc = np.concatenate([rt, np.ones(12*s.nc)]); rs = np.sqrt(thn)
        rr = np.repeat(rs[:, None], 9, 1); sr = np.ones((s.nc, 12)); sr[:, 3:] = rr; sc[nf:] = sr.ravel()
        base = s.dM/dt+s.dA+s.dB
        near, wt = s.mask(X); E = np.einsum('cq,qi,qj->cij', wt, s.P, s.P)
        F = np.zeros((len(near), 50, 50)); F[:, :25, :25] = E; F[:, 25:, 25:] = E
        base = base+np.bincount(s.pv[near].ravel(), F.ravel(), s.nz+1)[:-1]
        if s.tr:
            uu = np.zeros(2*s.nn); uu[s.free] = u; wx = uu[s.en]@s.P.T; wy = uu[s.en+s.nn]@s.P.T
            T = s.P.T@((s.w*wx)[:, :, None]*s.Px+(s.w*wy)[:, :, None]*s.Py); T = .5*(T-T.transpose(0, 2, 1))
            F = np.zeros((s.nc, 50, 50)); F[:, :25, :25] = T; F[:, 25:, 25:] = T
            base = base+np.bincount(s.pv.ravel(), F.ravel(), s.nz+1)[:-1]
        data = base*sc[s.row]*sc[s.ix]
        dv = cn*s.ajj+rate/dt*np.maximum(to-tn, 0)*s.mjj
        up = np.where(thn > 0, 1-tho/np.where(thn > 0, thn, 1), 0.); up = np.maximum(up, 0)[:, None]
        cc = np.zeros((s.nc, 12)); cc[:, 3:] = con[:, None]/(s.nu+rate/dt*up/s.sd)
        dv = np.concatenate([dv, -cc.ravel()]); data[s.dg] += dv
        uo = u*rt/np.where(to > 0, np.sqrt(to), 1) if coef else u
        rhs = np.zeros(s.N); fb = np.zeros(2*s.nn)
        np.add.at(fb, s.en[near], (wt@s.P)*U[0]); np.add.at(fb, s.en[near]+s.nn, (wt@s.P)*U[1])
        rhs[:nf] = rt*(s.M@uo/dt+fb[s.free])
        k = s.ip[s.drop]; data[k:s.ip[s.drop+1]] = 0; data[s.ix == s.drop] = 0; data[s.dg[s.drop]] = 1
        x, res = s.solve(data, rhs); un = rt*x[:nf]
        uu = np.zeros(2*s.nn); uu[s.free] = un
        f = [(wt*(U[0]-uu[s.en[near]]@s.P.T)).sum(), (wt*(U[1]-uu[s.en[near]+s.nn]@s.P.T)).sum()]
        s.lastrow = np.abs((s.B@un).reshape(-1, 12)[:, :3]).max()
        return un, f, res

FORMS = {'full': None, 'coarse': None, 'snap': ('snap', 0.), 'fade': ('flat', 0.), 'klin': ('lin', 1.), 'klin2': ('lin', 2.), 'kc1': ('c1', 1.),
         'kflat': ('flat', 1.), 'kflat4': ('flat', .25), 'nodal': ('snap', 0.), 'coef': ('flat', 1.)}

def run(rig, form, n, path=2.5, Rp=2.6, Wd=1., Rfun=None, X0=(4.63, 6.13), stop=None):
    dt = 1./n; S = int(round(path*n)); u = np.zeros(rig.nf); one = np.ones(rig.nc); zer = 0*one; F = []; En = []; mx = 0; pr = 0; thold = None
    for i in range(1, S+1):
        t = i*dt; r = np.clip(t/.5, 0, 1); X = (X0[0]+t, X0[1]); U = (r*r*(3-2*r), 0.)
        if stop is not None and t > stop+1e-12: U = (0., 0.)
        rp = Rp if Rfun is None else Rfun(t)
        if form == 'full': th = (one, zer); rate = 0
        elif form == 'coarse': th = (zer, one); rate = 0
        else: kind, rate = FORMS[form]; th = rig.strength(X, rp, Wd, kind)
        if thold is None: thold = th
        if form == 'nodal': u = u*(rig.nodeth(th[0]) > 0)
        e0 = u@(rig.M@u)
        u, f, res = rig.step(u, X, U, dt, th[0], th[1], thold[0], thold[1], rate, coef=(form == 'coef')); thold = th
        F.append(f); En.append((.5*(u@(rig.M@u)))); mx = max(mx, res); pr = max(pr, rig.lastrow)
    return np.array(F), np.array(En), mx, pr

def stats(F, F0, n, t0=.75, t1=9.):
    D = F-F0; t = np.arange(1, len(F)+1)/n; m = (t[1:] > t0) & (t[1:] <= t1); f = np.hypot(*F0[np.r_[False, m]].T).mean()
    d1 = np.hypot(*np.diff(D, axis=0).T); own = np.hypot(*np.diff(F0, axis=0).T); k = np.argmax(d1*m)
    return dict(spike=float(d1[k]/f), at=float(t[k+1]), own=float((own*m).max()/f), err=float(np.hypot(*D[1:][m].T).max()/f),
                med=float(np.median(np.hypot(*D[1:][m].T))/f), errx=float(abs(D[1:, 0][m].mean())/f), force=float(f))

def one(rig, form, n, F0=None, **kw):
    t0 = time.time(); F, E, mx, pr = run(rig, form, n, **kw); o = dict(form=form, n=n, res=float(mx), row=float(pr), sec=round(time.time()-t0, 1))
    if F0 is not None: o.update(stats(F, F0, n))
    return F, E, o
