"""Stokes drag by a weighted vector potential on a cut uniform lattice (independent test code).
u = curl A,  A = sum_b B_b a_b(U) + B_b grad(chi_b) + W^2 Phi.  Phi: three C2 cubic lattice splines.
Energy 2*mu*int |strain|^2 over the fluid, mu = 1.  Geometry is given by weights w_k > 0 in the fluid.
Quadrature: lines along each axis, blended by the fourth powers of the normal's components."""
import sys, json, time
import numpy as np

# ---------------- second-order jets in three variables ----------------
class J:
    __slots__ = ('v', 'g', 'h')
    def __init__(s, v, g=None, h=None): s.v, s.g, s.h = v, g, h
    def u(s, f, f1, f2):
        if s.g is None: return J(f)
        return J(f, f1[:, None]*s.g, f1[:, None, None]*s.h + f2[:, None, None]*s.g[:, :, None]*s.g[:, None, :])
    def __add__(s, o):
        if isinstance(o, J):
            return J(s.v+o.v) if s.g is None else J(s.v+o.v, s.g+o.g, s.h+o.h)
        return J(s.v+o, s.g, s.h)
    __radd__ = __add__
    def __neg__(s): return J(-s.v) if s.g is None else J(-s.v, -s.g, -s.h)
    def __sub__(s, o): return s+(-o)
    def __rsub__(s, o): return (-s)+o
    def __mul__(s, o):
        if isinstance(o, J):
            if s.g is None: return J(s.v*o.v)
            c = s.g[:, :, None]*o.g[:, None, :]
            return J(s.v*o.v, s.v[:, None]*o.g+o.v[:, None]*s.g,
                     s.v[:, None, None]*o.h+o.v[:, None, None]*s.h+c+c.transpose(0, 2, 1))
        return J(s.v*o) if s.g is None else J(s.v*o, s.g*o, s.h*o)
    __rmul__ = __mul__
    def rec(s): f = 1.0/s.v; return s.u(f, -f*f, 2*f**3)
    def __truediv__(s, o): return s*o.rec() if isinstance(o, J) else s*(1.0/o)
    def __rtruediv__(s, o): return s.rec()*o
    def sqrt(s): f = np.sqrt(s.v); return s.u(f, 0.5/f, -0.25/f**3)
    def pw(s, p):
        if p == 0: return J(np.ones_like(s.v)) if s.g is None else J(np.ones_like(s.v), 0*s.g, 0*s.h)
        return s.u(s.v**p, p*s.v**(p-1), p*(p-1)*s.v**(p-2) if p != 1 else 0*s.v)
    def clip(s, lo, hi):
        ins = ((s.v > lo) & (s.v < hi))*1.0
        return s.u(np.clip(s.v, lo, hi), ins, 0*s.v)
    def sin(s): return s.u(np.sin(s.v), np.cos(s.v), -np.sin(s.v))
    def cos(s): return s.u(np.cos(s.v), -np.sin(s.v), -np.cos(s.v))

def coords(X, jets=True):
    n = len(X); out = []
    for i in range(3):
        if jets:
            g = np.zeros((n, 3)); g[:, i] = 1.0
            out.append(J(X[:, i].copy(), g, np.zeros((n, 3, 3))))
        else: out.append(J(X[:, i].copy()))
    return out

def rot(axis, ang):
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3)+np.sin(ang)*Kx+(1-np.cos(ang))*Kx@Kx

def local(x, c, Q):
    d = [x[i]-c[i] for i in range(3)]
    return [d[0]*Q[0, i]+d[1]*Q[1, i]+d[2]*Q[2, i] for i in range(3)]

# ---------------- weights: positive in the fluid, zero with slope 1 on the surface ----------------
def w_sph_body(c, a, alg=False):
    def f(x):
        r2 = (x[0]-c[0])*(x[0]-c[0])+(x[1]-c[1])*(x[1]-c[1])+(x[2]-c[2])*(x[2]-c[2])
        return (r2-a*a)/(2*a) if alg else (r2+1e-300).sqrt()-a
    return f
def w_sph_wall(c, R, alg=False):
    def f(x):
        r2 = (x[0]-c[0])*(x[0]-c[0])+(x[1]-c[1])*(x[1]-c[1])+(x[2]-c[2])*(x[2]-c[2])
        return (R*R-r2)/(2*R) if alg else R-(r2+1e-300).sqrt()
    return f
def w_ell_body(c, ax, Q):
    def f(x):
        y = local(x, c, Q)
        q = sum(y[i]*y[i]*(1/ax[i]**2) for i in range(3))
        n2 = sum(y[i]*y[i]*(1/ax[i]**4) for i in range(3))
        return (q-1.0)/((n2+1e-300).sqrt()*2.0)
    return f
def w_cap_body(c, hl, a, Q):
    def f(x):
        y = local(x, c, Q)
        t = y[0].clip(-hl, hl)
        d = y[0]-t
        return (d*d+y[1]*y[1]+y[2]*y[2]+1e-300).sqrt()-a
    return f
def w_box_body(c, hs, Q):
    def f(x):
        y = local(x, c, Q)
        w = None
        for i in range(3):
            for sg in (1.0, -1.0):
                fi = y[i]*sg-hs[i]
                w = fi if w is None else w+fi+(w*w+fi*fi+1e-300).sqrt()
        return w
    return f
def w_plane(z0, amp=0.0, k=1.0):
    def f(x):
        if amp == 0.0: return x[2]-z0
        return (x[2]-z0-amp*(x[0]*k).sin())/((x[0]*k).cos().pw(2)*(amp*k)**2+1.0).sqrt()
    return f

# ---------------- quadrature ----------------
def gauss(q):
    x, w = np.polynomial.legendre.leggauss(q); return 0.5*(x+1), 0.5*w

def quad(surfs, org, h, nc, sub, q, qz, msamp=8):
    """Points, weights and cell numbers in the fluid part of the box."""
    gx, gw = gauss(q); zx, zw = gauss(qz)
    bx = ((np.arange(sub)[:, None]+gx[None, :])/sub).ravel(); bw = np.tile(gw/sub, sub)
    b1 = ((np.arange(nc)[:, None]+bx[None, :])*h).ravel(); w1 = np.tile(bw*h, nc)
    c1 = np.repeat(np.arange(nc), sub*q)
    P, Wt, C = [], [], []
    for d in range(3):
        o = [i for i in range(3) if i != d]
        U, V = np.meshgrid(b1, b1, indexing='ij'); WU, WV = np.meshgrid(w1, w1, indexing='ij')
        CU, CV = np.meshgrid(c1, c1, indexing='ij')
        U, V, WB, CU, CV = U.ravel(), V.ravel(), (WU*WV).ravel(), CU.ravel(), CV.ravel()
        nl = len(U); nt = nc*msamp+1; ts = np.linspace(0, nc*h, nt)
        def pts(li, t):
            X = np.empty((len(li), 3)); X[:, o[0]] = org[o[0]]+U[li]; X[:, o[1]] = org[o[1]]+V[li]; X[:, d] = org[d]+t
            return X
        LI = np.repeat(np.arange(nl), nt); TT = np.tile(ts, nl)
        bl = [np.repeat(np.arange(nl), nc+1)]; bt = [np.tile(np.arange(nc+1)*h, nl)]
        Xs = coords(pts(LI, TT), False)
        for wk in surfs:
            v = wk(Xs).v.reshape(nl, nt)
            i, j = np.nonzero(v[:, :-1]*v[:, 1:] < 0)
            lo, hi = ts[j].copy(), ts[j+1].copy(); slo = np.sign(v[i, j])
            for _ in range(52):
                m = 0.5*(lo+hi); s = np.sign(wk(coords(pts(i, m), False)).v)
                same = s == slo; lo = np.where(same, m, lo); hi = np.where(same, hi, m)
            bl.append(i); bt.append(0.5*(lo+hi))
        bl = np.concatenate(bl); bt = np.concatenate(bt)
        k = np.lexsort((bt, bl)); bl, bt = bl[k], bt[k]
        ok = (bl[1:] == bl[:-1]) & (bt[1:]-bt[:-1] > 0)
        li, t0, t1 = bl[:-1][ok], bt[:-1][ok], bt[1:][ok]
        Xm = coords(pts(li, 0.5*(t0+t1)), False)
        fl = np.ones(len(li), bool)
        for wk in surfs: fl &= wk(Xm).v > 0
        li, t0, t1 = li[fl], t0[fl], t1[fl]
        cd = np.minimum(np.floor(0.5*(t0+t1)/h).astype(int), nc-1)
        T = (t0[:, None]+(t1-t0)[:, None]*zx[None, :]).ravel()
        Wq = (WB[li][:, None]*(t1-t0)[:, None]*zw[None, :]).ravel()
        Lq = np.repeat(li, qz); X = pts(Lq, T)
        cc = np.empty((len(Lq), 3), int); cc[:, o[0]] = CU[Lq]; cc[:, o[1]] = CV[Lq]; cc[:, d] = np.repeat(cd, qz)
        # blend: theta_d = sum_k s_k n_kd^4 / sum_e n_ke^4
        xs = coords(X, True); ws = [wk(xs) for wk in surfs]
        inv = np.array([1.0/np.maximum(w.v, 1e-300) for w in ws]); sk = inv/inv.sum(0)
        th = np.zeros(len(X))
        for s_, w in zip(sk, ws):
            n4 = w.g**4; th += s_*n4[:, d]/n4.sum(1)
        P.append(X); Wt.append(Wq*th); C.append((cc[:, 0]*nc+cc[:, 1])*nc+cc[:, 2])
    P, Wt, C = np.concatenate(P), np.concatenate(Wt), np.concatenate(C)
    k = np.argsort(C, kind='stable')
    return P[k], Wt[k], C[k]

# ---------------- fields ----------------
EPS = np.zeros((3, 3, 3))
for i_, j_, k_ in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): EPS[i_, j_, k_] = 1; EPS[i_, k_, j_] = -1
R2 = np.sqrt(0.5)
def voigt(G):
    """G[..., l, j] = d_l u_j  ->  6 strain components with e:e = sum of squares."""
    return np.stack([G[..., 0, 0], G[..., 1, 1], G[..., 2, 2], R2*(G[..., 0, 1]+G[..., 1, 0]),
                     R2*(G[..., 0, 2]+G[..., 2, 0]), R2*(G[..., 1, 2]+G[..., 2, 1])], -1)

def monos(L):
    return [(p, q, r) for dg in range(1, L+1) for r in (0, 1) for q in range(dg-r+1) for p in [dg-r-q]]

def geom(sc, X):
    """Jets of W^2 and of each body's blend at the points."""
    x = coords(X, True); ws = [wk(x) for wk in sc['surfs']]
    tot = None
    for w in ws: tot = w.rec() if tot is None else tot+w.rec()
    W = tot.rec()
    Bs = []; tot = None
    if sc.get('norm'):  # divide each blend by the sum of the blends of all surfaces
        for w in ws:
            s = w.rec()*W; bl = s*s*3.0-s*s*s*2.0; tot = bl if tot is None else tot+bl
    for b in sc['bodies']:
        s = ws[b['k']].rec()*W; bl = s*s*3.0-s*s*s*2.0
        Bs.append(bl/tot if tot is not None else bl)
    return x, W*W, Bs

def fixed_strain(sc, x, Bs, modes, L, velw=False):
    """Strain (Q, 6, F) of the fixed fields: rigid lifts, then the film functions of each body."""
    out = []
    def strainA(A):
        Hs = np.stack([a.h for a in A], 1)
        return voigt(np.einsum('jki,nilk->nlj', EPS, Hs))
    def strainU(u):
        return voigt(np.stack([a.g for a in u], 2))
    for ib, m in modes:
        tot = None
        for jb in (range(len(sc['bodies'])) if sc.get('both') else [ib]):   # 'both': all bodies move with the same twist
            c = sc['bodies'][jb]['c']; B = Bs[jb]
            r = [x[i]-c[i] for i in range(3)]
            if velw:
                U = [r[0]*0.0, r[0]*0.0, r[0]*0.0]
                if m < 3: U[m] = U[m]+1.0
                else:
                    e = m-3
                    for i in range(3):
                        for k in range(3):
                            if EPS[i, e, k] != 0: U[i] = U[i]+r[k]*EPS[i, e, k]
                out.append(strainU([B*ui for ui in U])); continue
            if m < 3:
                a = [None]*3
                for i in range(3):
                    for k in range(3):
                        if EPS[i, m, k] != 0: a[i] = r[k]*(0.5*EPS[i, m, k])
                a[m] = r[0]*0.0
            else:
                rr = r[0]*r[0]+r[1]*r[1]+r[2]*r[2]
                a = [r[0]*0.0, r[0]*0.0, r[0]*0.0]; a[m-3] = rr*(-0.5)
            st = strainA([B*ai for ai in a]); tot = st if tot is None else tot+st
        if not velw: out.append(tot)
    if L > 0:
        for ib, b in enumerate(sc['bodies']):
            c = b['c']; B = Bs[ib]
            r = [x[i]-c[i] for i in range(3)]
            irho = (r[0]*r[0]+r[1]*r[1]+r[2]*r[2]).sqrt().rec()
            xi = [ri*irho for ri in r]
            pws = [[xi[i].pw(p) for p in range(L+1)] for i in range(3)]
            for (p, q, s) in monos(L):
                e = (p, q, s); dP = []
                for i in range(3):
                    if e[i] == 0: dP.append(xi[0]*0.0); continue
                    ee = list(e); ee[i] -= 1
                    dP.append(pws[0][ee[0]]*pws[1][ee[1]]*pws[2][ee[2]]*float(e[i]))
                rad = xi[0]*dP[0]+xi[1]*dP[1]+xi[2]*dP[2]
                out.append(strainA([B*((dP[i]-xi[i]*rad)*irho) for i in range(3)]))
    return np.stack(out, 2)

def bsp(t, h):
    b = np.stack([(1-t)**3/6, (3*t**3-6*t**2+4)/6, (-3*t**3+3*t**2+3*t+1)/6, t**3/6], 1)
    d = np.stack([-(1-t)**2/2, (9*t**2-12*t)/6, (-9*t**2+6*t+3)/6, t**2/2], 1)/h
    dd = np.stack([1-t, 3*t-2, -3*t+1, t], 1)/h**2
    return b, d, dd

def lattice_strain(X, cell3, org, h, g, velw=False):
    """Strain (Q, 6, 192) of the lattice functions; order (function, component)."""
    T = (X-org)/h-cell3; Q = len(X)
    b = [bsp(T[:, i], h) for i in range(3)]
    def tp(a, bb, c): return (a[:, :, None, None]*bb[:, None, :, None]*c[:, None, None, :]).reshape(Q, 64)
    N = tp(b[0][0], b[1][0], b[2][0])
    dN = np.stack([tp(b[0][1], b[1][0], b[2][0]), tp(b[0][0], b[1][1], b[2][0]), tp(b[0][0], b[1][0], b[2][1])], 2)
    dd = np.empty((Q, 64, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            o = [0, 0, 0]; o[i] += 1; o[j] += 1
            dd[:, :, i, j] = dd[:, :, j, i] = tp(b[0][o[0]], b[1][o[1]], b[2][o[2]])
    if velw:  # control: u = W v, plain lattice vector v (W = sqrt of the stored W^2)
        Wv = np.sqrt(g.v); Wg = g.g/(2*Wv[:, None])
        Gs = Wv[:, None, None]*dN+N[:, :, None]*Wg[:, None, :]            # d_l (W N)
        G = np.zeros((Q, 64, 3, 3, 3))
        for c in range(3): G[:, :, c, :, c] = Gs
    else:
        HM = (N[:, :, None, None]*g.h[:, None]+g.g[:, None, :, None]*dN[:, :, None, :]
              + dN[:, :, :, None]*g.g[:, None, None, :]+g.v[:, None, None, None]*dd)
        G = np.einsum('jkc,qalk->qaclj', EPS, HM)
    return voigt(G).reshape(Q, 192, 6).transpose(0, 2, 1)

# ---------------- scenes ----------------
def scene(name, p):
    QG = rot([1.0, 2.0, 3.0], 0.7)
    alg = p.get('wt', 'dist') == 'alg'
    if name == 'sph':      # unit sphere at 0 inside a sphere of radius 1+gap centred at off
        off = np.array(p.get('off', [0, 0, 0]), float); R = 1+p['gap']
        return dict(surfs=[w_sph_body([0, 0, 0], 1.0, alg), w_sph_wall(off, R, alg)], bodies=[dict(k=0, c=np.zeros(3))],
                    lo=off-R, hi=off+R)
    if name == 'two':      # unit ball at 0, a second ball of radius rb at cb held still, ball wall of radius R at 0
        cb = np.array(p.get('cb', [1.6, 0, 0]), float); rb = p.get('rb', 0.5); R = p.get('R', 2.2)
        return dict(surfs=[w_sph_body([0, 0, 0], 1.0), w_sph_wall([0, 0, 0], R), w_sph_body(cb, rb)],
                    bodies=[dict(k=0, c=np.zeros(3)), dict(k=2, c=cb)], lo=-R*np.ones(3), hi=R*np.ones(3), norm=p.get('norm', 0), both=p.get('both', 0))
    if name == 'gen':      # bodies given in numbers inside a ball wall of radius R at 0 (smooth wall weight)
        R = p['R']; surfs = [w_sph_wall([0, 0, 0], R, True)]; bodies = []
        for b in p['bodies']:
            if b['kind'] == 'ell': wb = w_ell_body(b['c'], b['ax'], np.eye(3)); cc = b['c']
            elif b['kind'] == 'ball': wb = w_sph_body(b['c'], b['r']); cc = b['c']
            elif b['kind'] == 'box': wb = w_box_body(b['c'], b['half'], np.eye(3)); cc = b['c']
            else:
                p0, p1 = np.array(b['p'], float), np.array(b['q'], float); e = (p1-p0)/np.linalg.norm(p1-p0)
                t = np.cross(e, [1.0, 0.3, 0.2]); t /= np.linalg.norm(t); cc = 0.5*(p0+p1)
                wb = w_cap_body(cc, 0.5*np.linalg.norm(p1-p0), b['r'], np.stack([e, t, np.cross(e, t)], 1))
            bodies.append(dict(k=len(surfs), c=np.array(cc, float))); surfs.append(wb)
        return dict(surfs=surfs, bodies=bodies, lo=-R*np.ones(3), hi=R*np.ones(3), norm=p.get('norm', 0), both=p.get('both', 0))
    c = np.array(p.get('c', [0, 0, 0]), float); R = p.get('R', 2.0)
    Q = QG if p.get('tilt', 1) else np.eye(3)
    if name == 'ell': wb = w_ell_body(c, p.get('ax', [1.0, 0.6, 0.6]), Q)
    elif name == 'cap': wb = w_cap_body(c, p.get('hl', 0.5), p.get('a', 0.6), Q)
    elif name == 'box': wb = w_box_body(c, p.get('hs', [0.6, 0.6, 0.6]), Q)
    else: raise ValueError(name)
    surfs = [wb, w_sph_wall([0, 0, 0], R, alg)]
    if 'plane' in p: surfs.append(w_plane(p['plane'], p.get('amp', 0.0), p.get('k', 1.0)))
    return dict(surfs=surfs, bodies=[dict(k=0, c=c)], lo=-R*np.ones(3), hi=R*np.ones(3))

# ---------------- assembly and solve ----------------
def run(name, p):
    t0 = time.time(); n = p['n']; h = 1.0/n; sc = scene(name, p)
    sh = np.array([0.1371, 0.2913, 0.4187])*h
    org = sc['lo']-h-sh; nc = int(np.ceil((sc['hi']-org).max()/h+1e-9))+1
    modes = [(0, m) for m in p.get('modes', [0])]; L = p.get('L', 0); velw = p.get('velw', 0)
    X, Wq, C = quad(sc['surfs'], org, h, nc, p.get('sub', 2), p.get('q', 4), p.get('qz', 4), p.get('msamp', 8))
    res = dict(case=name, p=p, nc=nc, npts=len(X), vol=float(Wq.sum()))
    if p.get('quadonly'): return res
    cells, start = np.unique(C, return_index=True); ne = len(cells); end = np.append(start[1:], len(C))
    c3 = np.stack([cells//(nc*nc), (cells//nc) % nc, cells % nc], 1)
    nn = nc+3; a = np.arange(4)
    loc = (a[:, None, None]*nn+a[None, :, None])*nn+a[None, None, :]
    node = ((c3[:, 0]*nn+c3[:, 1])*nn+c3[:, 2])[:, None]+loc.ravel()[None, :]
    gd = (node[:, :, None]*3+np.arange(3)[None, None, :]).reshape(ne, 192)
    act, idx = np.unique(gd, return_inverse=True); idx = idx.reshape(ne, 192); nd = len(act)
    nr = len(modes); F = nr+(len(monos(L))*len(sc['bodies']) if L > 0 and not velw else 0)
    import scipy.sparse as sp
    Klf = np.zeros((nd, F)); Kff = np.zeros((F, F)); Ksp = sp.csr_matrix((nd, nd)); blk = []; bid = []
    def flush():
        nonlocal Ksp, blk, bid
        if blk:
            ii = np.concatenate(bid); rows = np.repeat(ii, 192, axis=1).ravel(); cols = np.tile(ii, (1, 192)).ravel()
            Ksp = Ksp+sp.csr_matrix((np.concatenate(blk).ravel(), (rows, cols)), shape=(nd, nd)); blk = []; bid = []
    e0 = 0
    while e0 < ne:
        e1 = e0+1
        while e1 < ne and end[e1]-start[e0] < 3000: e1 += 1
        sl = slice(start[e0], end[e1-1]); Xc = X[sl]
        x, g, Bs = geom(sc, Xc)
        Ef = fixed_strain(sc, x, Bs, modes, 0 if velw else L, velw)
        El = lattice_strain(Xc, np.repeat(c3[e0:e1], end[e0:e1]-start[e0:e1], axis=0), org, h, g, velw)
        sw = np.sqrt(np.abs(Wq[sl]))[:, None, None]; El *= sw; Ef = Ef*sw
        Kff += np.einsum('qsf,qsg->fg', Ef, Ef)
        for e in range(e0, e1):
            s2 = slice(start[e]-start[e0], end[e]-start[e0])
            A = El[s2].reshape(-1, 192); Bf = Ef[s2].reshape(-1, F)
            blk.append((A.T@A)[None]); bid.append(idx[e][None]); np.add.at(Klf, idx[e], A.T@Bf)
        if len(blk) > 150: flush()
        e0 = e1
    flush()
    res.update(ne=ne, nd=nd, F=F, t_asm=time.time()-t0)
    dg = Ksp.diagonal()
    nx = F-nr; nz = nd+nx
    dz = np.concatenate([dg, np.diag(Kff)[nr:]]); keep = dz > 0; res['zero_diag'] = int((~keep).sum())
    dz = np.where(keep, dz, 1.0)
    def mv(z):
        zl = z[:nd]; y = Ksp@zl
        if nx: return np.concatenate([y+Klf[:, nr:]@z[nd:], Klf[:, nr:].T@zl+Kff[nr:, nr:]@z[nd:]])
        return y
    if p.get('nnz'):
        res['nnz_row'] = float(Ksp.nnz/nd)
    Bz = np.concatenate([Klf[:, :nr], Kff[nr:, :nr]], 0)
    drag = {}; hist = {}
    if p.get('dense'):
        K = np.zeros((nz, nz)); K[:nd, :nd] = Ksp.toarray()
        if nx: K[:nd, nd:] = Klf[:, nr:]; K[nd:, :nd] = Klf[:, nr:].T; K[nd:, nd:] = Kff[nr:, nr:]
        s = 1/np.sqrt(dz); Ks = K*s[:, None]*s[None, :]
        lam, V = np.linalg.eigh(Ks); lm = lam.max()
        res['spec'] = dict(max=float(lm), counts={str(t): int((lam < t*lm).sum()) for t in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14)},
                           min=float(lam.min()), nz=nz, low=[float(v) for v in lam[:12]])
        c = V.T@(s[:, None]*Bz)
        for im, (ib, m) in enumerate(modes):
            drag[m] = {}
            for cut in (1e-6, 1e-8, 1e-9, 1e-10, 1e-12, 1e-14):
                ok = lam > cut*lm
                drag[m]['%g' % cut] = float(2*(Kff[im, im]-(c[ok, im]**2/lam[ok]).sum())/(6*np.pi))
            l32, V32 = np.linalg.eigh(Ks.astype(np.float32)); c32 = V32.T@(s[:, None]*Bz).astype(np.float32)
            for cut in (1e-4, 1e-5, 1e-6):
                ok = l32 > cut*l32.max()
                drag[m]['f32_%g' % cut] = float(2*(Kff[im, im]-(c32[ok, im].astype(float)**2/l32[ok]).sum())/(6*np.pi))
            res.setdefault('rhs_low', {})[m] = [float((c[(lam < t*lm), im]**2/np.maximum(lam[lam < t*lm], 1e-300)).sum()/Kff[im, im]) for t in (1e-6, 1e-8, 1e-10)]
    else:
        maxit = p.get('maxit', 20000); tol = p.get('tol', 1e-11)
        for im, (ib, m) in enumerate(modes):
            b = -Bz[:, im]*keep; z = np.zeros(nz); r = b.copy(); y = r/dz; d = y.copy(); ry = r@y; hs = []; last = None
            for it in range(1, maxit+1):
                Ad = mv(d)*keep; al = ry/(d@Ad); z += al*d; r -= al*Ad; y = r/dz; ry2 = r@y; d = y+(ry2/ry)*d; ry = ry2
                if it % 50 == 0:
                    S = 2*(Kff[im, im]-z@b-z@r)/(6*np.pi); hs.append((it, float(S)))
                    if last is not None and abs(S-last) < tol*abs(S): break
                    last = S
            S = 2*(Kff[im, im]-z@b-z@r)/(6*np.pi); drag[m] = float(S); hist[m] = hs[-8:]; res.setdefault('its', {})[m] = it
    res.update(drag=drag, hist=hist, lift_only={m: float(2*Kff[i, i]/(6*np.pi)) for i, (ib, m) in enumerate(modes)}, t=time.time()-t0)
    return res

def exact_conc(gap):
    l = 1/(1+gap); return 4*(1-l**5)/(4-9*l+10*l**3-9*l**5+4*l**6)

if __name__ == '__main__':
    name = sys.argv[1]; p = json.loads(sys.argv[2]); tag = sys.argv[3]
    r = run(name, p)
    if name == 'sph' and not p.get('off'): r['exact'] = exact_conc(p['gap'])
    import os; os.makedirs('out', exist_ok=True)
    json.dump(r, open('out/%s.json' % tag, 'w'))
    print(json.dumps({k: v for k, v in r.items() if k not in ('hist',)}))
