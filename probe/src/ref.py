"""Fitted reference: Stokes at rest, Q2 velocity, discontinuous P1 pressure, mapped quads; soft body = second fluid of its own viscosity. Own code."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
R = np.array([7., 4.])
gx, gw = np.polynomial.legendre.leggauss(4)
def _s(x): return np.stack([x*(x-1)/2, 1-x*x, x*(x+1)/2], -1), np.stack([x-.5, -2*x, x+.5], -1)
A, dA = _s(gx); N = np.einsum('ai,bj->abij', A, A).reshape(16, 9); DX = np.einsum('ai,bj->abij', dA, A).reshape(16, 9); DY = np.einsum('ai,bj->abij', A, dA).reshape(16, 9); GW = np.outer(gw, gw).ravel(); GXI = np.stack([np.repeat(gx, 4), np.tile(gx, 4)], 1)


def grade(pts, n0, q=1.45, big=.35):
    """breakpoints graded towards the points in pts (finest n0)"""
    P = sorted(pts); out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        L = b-a; s = []; d = min(n0, L/6); x = 0.
        while x < L/2: s.append(x); x += d; d = min(d*q, big)
        s = np.array(s); s = s*(.5*L/(s[-1]+min(d/q, big))) if len(s) > 1 else s; m = np.r_[a+s, a+L/2, (b-s)[::-1]]; out += list(m[1:])
    return np.array(out)


def solve(P, tag, mu, load, dirich=None, src=None):
    """P (I, J, 2) node grid (2m+1 x 2n+1), tag (m, n) viscosity index, load(k, X) -> (cases, 2, pts) in body; first index may be periodic (P[0] == P[-1]).
    dirich(X) -> (cases, 2, pts) on outer nodes; src: volume rate density per tag (cases, ntag)"""
    I, Jn = P.shape[:2]; per = np.allclose(P[0], P[-1]); ni = I-1 if per else I; idx = (np.arange(I) % ni)[:, None]*Jn+np.arange(Jn); m, n = tag.shape
    # merge a collapsed row (centre) to one node
    if np.allclose(P[:, 0], P[0, 0]) and per: idx[:, 0] = idx[0, 0]
    e = np.stack([idx[2*np.arange(m)[:, None]+a, 2*np.arange(n)+b] for a in range(3) for b in range(3)], -1).reshape(-1, 9); xy = np.stack([P[2*np.arange(m)[:, None]+a, 2*np.arange(n)+b] for a in range(3) for b in range(3)], -2).reshape(-1, 9, 2)
    t = tag.ravel(); jx = np.einsum('qn,enk->eqk', DX, xy); jy = np.einsum('qn,enk->eqk', DY, xy); det = jx[..., 0]*jy[..., 1]-jx[..., 1]*jy[..., 0]; assert det.min() > 0, det.min(); w = det*GW
    g = np.stack([(DX[None]*jy[..., 1:2]-DY[None]*jx[..., 1:2]), (-DX[None]*jy[..., 0:1]+DY[None]*jx[..., 0:1])], -1)/det[..., None, None]
    mv = np.asarray(mu)[t]; k0 = np.einsum('eqnk,eqmk,eq,e->enm', g, g, w, mv); K = np.zeros((len(e), 9, 2, 9, 2))
    for a in (0, 1): K[:, :, a, :, a] += k0
    K += np.einsum('eqnb,eqma,eq,e->enamb', g, g, w, mv)
    nn = ni*Jn; de = (2*e[:, :, None]+np.arange(2)).reshape(-1, 18); K = K.reshape(-1, 18, 18); q = np.stack([np.ones(16), GXI[:, 0], GXI[:, 1]], 0); B = np.einsum('rq,eqnk,eq->ernk', q, g, w).reshape(-1, 3, 18)
    KK = sp.csr_matrix((K.ravel(), (np.repeat(de, 18, 1).ravel(), np.tile(de, (1, 18)).ravel())), (2*nn, 2*nn)); pi = (3*np.arange(len(e))[:, None]+np.arange(3)); BB = sp.csr_matrix((B.ravel(), (np.repeat(pi, 18, 1).ravel(), np.tile(de, (1, 3)).ravel())), (3*len(e), 2*nn))
    X = np.einsum('qn,enk->eqk', N, xy); f = load(X.reshape(-1, 2)); nc = len(f); f = f.reshape(nc, 2, len(e), 16)*(t == 1)[:, None]; F = np.zeros((2*nn, nc))
    for c in range(nc): np.add.at(F[:, c], de, np.einsum('keq,qn,eq->enk', f[c], N, w).reshape(-1, 18))
    G = np.zeros((3*len(e), nc))
    if src is not None: G = np.einsum('rq,eq,ce->erc', q, w, np.asarray(src)[:, t]).reshape(-1, nc)
    x = np.zeros((nn, 2)); x[idx.ravel()] = P.reshape(-1, 2); used = np.zeros(nn, bool); used[idx.ravel()] = True; out = (np.minimum(x, R-x).min(1) < 1e-10) & used; fix = np.repeat(out | ~used, 2); fr = np.flatnonzero(~fix); u = np.zeros((2*nn, nc))
    if dirich is not None: d = dirich(x[out]); o = np.flatnonzero(out); u[2*o], u[2*o+1] = d[:, 0].T, d[:, 1].T
    rf = F-KK@u; rg = G-BB@u; pp = np.arange(1, 3*len(e)); bs = 1/np.sqrt(np.asarray(BB[pp][:, fr].multiply(BB[pp][:, fr]).sum(1)).ravel()+1e-300); Bf = sp.diags(bs)@BB[pp][:, fr]; dk = 1/np.sqrt(KK.diagonal()[fr]); Bf = Bf@sp.diags(dk)
    M = sp.bmat([[sp.diags(dk)@KK[fr][:, fr]@sp.diags(dk), Bf.T], [Bf, -1e-11*sp.eye(len(pp))]]).tocsc(); lu = sl.splu(M); b = np.r_[dk[:, None]*rf[fr], bs[:, None]*rg[pp]]; z = np.zeros_like(b)
    M0 = sp.bmat([[sp.diags(dk)@KK[fr][:, fr]@sp.diags(dk), Bf.T], [Bf, None]]).tocsr()
    for _ in range(4): z += lu.solve(b-M0@z)
    u[fr] = dk[:, None]*z[:len(fr)]; H = np.einsum('eqnb,enak->keqab', g, u.reshape(nn, 2, nc)[e]); H = (H+H.swapaxes(3, 4)); return dict(P=F.T@u, D=u.T@(KK@u), u=u, x=x, F=F, X=X.reshape(-1, 2), dens=(np.einsum('keqab,eq,e->keq', H**2, w, mv)/2).reshape(nc, -1))


def tensor(xs, ys, body, fine):
    """bodies: list of (x0, y0, x1, y1)"""
    x = grade(sorted({0., R[0], *xs}), fine); y = grade(sorted({0., R[1], *ys}), fine); mid = lambda t: np.sort(np.r_[t, (t[1:]+t[:-1])/2]); X, Y = np.meshgrid(mid(x), mid(y), indexing='ij'); cx, cy = (x[1:]+x[:-1])/2, (y[1:]+y[:-1])/2; tag = np.zeros((len(cx), len(cy)), int)
    for b in body: tag |= ((cx[:, None] > b[0]) & (cx[:, None] < b[2]) & (cy > b[1]) & (cy < b[3])).astype(int)
    return np.stack([X, Y], -1), tag
def star(c, rad, phi0, nf, nin, nout, kinks=(), pw=2.):
    """body star shaped about c: rad(phi). Rays graded towards phi0 and kinks and room corners"""
    cor = [np.arctan2(y-c[1], x-c[0]) for x in (0, R[0]) for y in (0, R[1])]; br = sorted({round(a % (2*np.pi), 13) for a in [*cor, phi0, *kinks]}); br = br+[br[0]+2*np.pi]; f = [np.array([br[0]])]; near = [phi0 % (2*np.pi), (phi0 % (2*np.pi))+2*np.pi]
    for a, b in zip(br[:-1], br[1:]):
        L = b-a; ga = min(abs(a-q) for q in near) < 1e-9; gb = min(abs(b-q) for q in near) < 1e-9; m = max(2, int(np.ceil(nf*L/2/np.pi*(1+ga+gb)))); t = np.arange(1, 2*m+1)/(2*m)
        t = t**pw if ga and not gb else 1-(1-t)**pw if gb and not ga else t; 
        f.append(a+L*t)
    f = np.concatenate(f); 
    f[2::2] = f[2::2]; f[1::2] = (f[:-1:2]+f[2::2])/2; d = np.stack([np.cos(f), np.sin(f)], 1); rb = rad(f); ro = np.min([np.where(d[:, 0] > 0, (R[0]-c[0])/np.where(d[:, 0] > 0, d[:, 0], 1), np.where(d[:, 0] < 0, c[0]/np.where(d[:, 0] < 0, -d[:, 0], 1), 1e9)), np.where(d[:, 1] > 0, (R[1]-c[1])/np.where(d[:, 1] > 0, d[:, 1], 1), np.where(d[:, 1] < 0, c[1]/np.where(d[:, 1] < 0, -d[:, 1], 1), 1e9))], 0)
    s = np.linspace(0, 1, nin+1); s = 1-(1-s)**1.5; t = np.linspace(0, 1, nout+1); t = t*t*(3-2*t); mid = lambda t: np.sort(np.r_[t, (t[1:]+t[:-1])/2]); s, t = mid(s), mid(t); rr = np.concatenate([rb[:, None]*s, rb[:, None]+(ro-rb)[:, None]*t[1:]], 1)
    P = np.asarray(c)+rr[:, :, None]*d[:, None, :]; P[-1] = P[0]; P = P[::-1] if False else P; tag = np.zeros((len(f)//2, nin+nout), int); tag[:, :nin] = 1; P = np.swapaxes(P, 0, 0); return P[::-1].copy(), tag[::-1].copy()
def loads(c, L):
    """push, slide, bend (zero net), stretch (zero net) about c, half length L"""
    def f(X): x = (X[:, 0]-c[0])/L; o = 0*x; return np.stack([np.stack([o, o-1]), np.stack([o+1, o]), np.stack([o, 1-3*x*x]), np.stack([x, o])])
    return f
