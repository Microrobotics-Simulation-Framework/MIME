"""Reference by another method: body-fitted spectral elements for velocity and pressure (mixed, exact volume law in the weak sense)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from numpy.polynomial.legendre import leggauss, legvander, Legendre
def gll(p):
    x = np.r_[-1, np.sort(Legendre.basis(p).deriv().roots().real), 1]; return x
def lag(xn, x):
    V = legvander(xn, len(xn)-1); L = legvander(x, len(xn)-1)@np.linalg.inv(V)
    dL = np.stack([Legendre.basis(k).deriv()(x) if k else 0*x for k in range(len(xn))], 1)@np.linalg.inv(V); return L, dL
def geo(s, top, r=2.5):
    b = [s]
    while b[-1]*r < top: b.append(b[-1]*r)
    return b
def blocks(cv, box, film=None, nr=3, m=3, tau0=.8, side=None, ang0=None):
    """elements (region flag inside, map (xi, eta) -> x) for a rectangle box=(xl, xr, yb, yt) with one body; film = gap at the bottom side"""
    xl, xr, yb, yt = box; cen = cv.cen; tt = cv.T; ph = lambda z: np.angle(z-cen)
    cor = [xl+1j*yb, xr+1j*yb, xr+1j*yt, xl+1j*yt]; tb = []
    for c in cor:
        f = ((ph(cv.Z)-ph(c)+np.pi) % (2*np.pi))-np.pi; tb.append(tt[np.argmin(abs(f))])
    sec = []     # (ta, tb, box function of t)
    seg = lambda a, b, P, Q: sec.append((a, b, lambda t, a=a, b=b, P=P, Q=Q: P+(Q-P)*(t-a)/(b-a)))
    up = lambda a, b: b if b > a else b+2*np.pi
    ta = tb[0]; te = up(ta, tb[1])
    if film is None:
        e = np.linspace(0, 1, m+1); [seg(ta+(te-ta)*p, ta+(te-ta)*q, cor[0]+(cor[1]-cor[0])*p, cor[0]+(cor[1]-cor[0])*q) for p, q in zip(e[:-1], e[1:])]
        rho = [0, .5, 1.]
    else:
        tf = up(ta, tt[np.argmin(cv.Z.imag)]); R = abs(cv.z(np.array([tf]), 1))[0]; s0 = np.sqrt(film/R)
        g = np.r_[0, geo(1.0*min(s0, .4), .7*tau0), tau0]; g = np.r_[-g[::-1], g[1:]]+tf; vb = lambda t: cv.z(t).real+1j*yb
        P, Q = vb(np.array([g[0], g[-1]])); seg(ta, g[0], cor[0], P)
        for p, q in zip(g[:-1], g[1:]): sec.append((p, q, vb))
        seg(g[-1], te, Q, cor[1]); rho = np.r_[0, 1-np.array(geo(1.0*min(s0, .4), .4))[::-1], 1.]
        if rho[1] > .5: rho = np.insert(rho, 1, .4)
    for i in (1, 2, 3):
        a = up(ta, tb[i]); b = up(a, tb[(i+1) % 4]); e = np.linspace(0, 1, m+1); P, Q = cor[i], cor[(i+1) % 4]
        for p, q in zip(e[:-1], e[1:]): seg(a+(b-a)*p, a+(b-a)*q, P+(Q-P)*p, P+(Q-P)*q)
    el = []
    for a, b, f in sec:
        T = lambda eta, a=a, b=b: a+(b-a)*(eta+1)/2
        for k in range(nr): el.append((0, lambda xi, eta, k=k, f=f, T=T: (lambda l, t: cv.z(t)*(1-l)+f(t)*l)((k+(xi+1)/2)/nr, T(eta))))
        for r0, r1 in zip(rho[:-1], rho[1:]): el.append((1, lambda xi, eta, r0=r0, r1=r1, T=T: cen+(r0+(r1-r0)*(xi+1)/2)*(cv.z(T(eta))-cen)))
    return el
def mesh(curves, split=None, film=None, **k):
    if len(curves) == 1: return blocks(curves[0], (0, 1, 0, 1), film, **k)
    a = blocks(curves[0], (0, split, 0, 1), film, **k); b = blocks(curves[1], (split, 1, 0, 1), None, **k)
    return a+[(2*r, f) for r, f in b]
def tensor(xb, yb, reg):
    """rectangular elements, reg(xm, ym) -> region"""
    el = []
    for a, b in zip(xb[:-1], xb[1:]):
        for c, d in zip(yb[:-1], yb[1:]): el.append((reg((a+b)/2, (c+d)/2), lambda xi, eta, a=a, b=b, c=c, d=d: (a+b+(b-a)*xi)/2+1j*(c+d+(d-c)*eta)/2))
    return el
class Sem:
    def __init__(s, el, p):
        s.el = el; s.p = p; xn = gll(p); g, w = leggauss(p+2); s.L, s.D = lag(xn, g); s.w = w; q = legvander(g, p-2); s.Pq = q
        N = p+1; XI, ET = np.meshgrid(xn, xn, indexing="ij"); s.reg = np.array([r for r, _ in el])
        s.X = np.array([f(XI.ravel(), ET.ravel()) for _, f in el])           # nodes
        from scipy.spatial import cKDTree
        pts = np.c_[s.X.real.ravel(), s.X.imag.ravel()]; tr = cKDTree(pts); pr = tr.query_pairs(2e-11, output_type="ndarray")
        from scipy.sparse.csgraph import connected_components
        n = len(pts); _, lab = connected_components(sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), (n, n)), False)
        s.gl = lab.reshape(len(el), N*N); s.ng = lab.max()+1; s.xg = np.zeros((s.ng, 2)); s.xg[lab] = pts
        s.B = np.einsum("ai,bj->abij", s.L, s.L).reshape(len(g)**2, -1); s.B1 = np.einsum("ai,bj->abij", s.D, s.L).reshape(len(g)**2, -1); s.B2 = np.einsum("ai,bj->abij", s.L, s.D).reshape(len(g)**2, -1)
        s.W = np.outer(w, w).ravel(); s.Q = np.einsum("ai,bj->abij", q, q).reshape(len(g)**2, -1)
        s.xq = s.X@s.B.T; x1 = s.X@s.B1.T; x2 = s.X@s.B2.T; s.J = (x1.real*x2.imag-x1.imag*x2.real); assert (s.J*np.sign(s.J[:, :1]) > 0).all(), "folded element"
        s.dx = (x2.imag[:, :, None]*s.B1-x1.imag[:, :, None]*s.B2)/s.J[:, :, None]; s.dy = (-x2.real[:, :, None]*s.B1+x1.real[:, :, None]*s.B2)/s.J[:, :, None]; s.wq = abs(s.J)*s.W
    def solve(s, mu, stiff, rdt, force=None, pin=None, uold=None, SF=1e6, its=6):
        """fluid (r = 0, or stiffness over SF): volume kept exactly by repeated penalty with a carried pressure; others: storage stiff[r]"""
        nv = s.ng; nq = s.Q.shape[1]; b = np.zeros(2*nv); nb = s.gl.shape[1]; ne = len(s.el)
        Ke = np.zeros((ne, 2*nb, 2*nb)); Be = np.zeros((ne, nq, 2*nb)); Mi = np.zeros((ne, nq, nq)); hard = np.array([r == 0 or stiff[r] > SF for r in s.reg])
        for e, r in enumerate(s.reg):
            w = s.wq[e]; X, Y = s.dx[e], s.dy[e]; g = s.gl[e]; M = rdt*(s.B.T*w)@s.B; m = mu[r]
            xx, yy, xy = (X.T*w)@X, (Y.T*w)@Y, (Y.T*w)@X
            Ke[e] = np.block([[M+m*(2*xx+yy), m*xy], [m*xy.T, M+m*(2*yy+xx)]]); Be[e] = np.c_[(s.Q.T*w)@X, (s.Q.T*w)@Y]; Mi[e] = np.linalg.inv((s.Q.T*w)@s.Q)
            Ke[e] += (SF if hard[e] else stiff[r])*Be[e].T@Mi[e]@Be[e]
            P = np.c_[s.xq[e].real, s.xq[e].imag]; f = np.zeros((len(P), 2)) if force is None else force(P, r)
            if uold is not None: f = f+rdt*uold(r, P)
            l = [s.B.T@(w*f[:, 0]), s.B.T@(w*f[:, 1])]
            if pin is not None and pin[r] is not None: q = pin[r](P) if callable(pin[r]) else pin[r]; l[0] = l[0]+X.T@(w*q); l[1] = l[1]+Y.T@(w*q)
            np.add.at(b, g, l[0]); np.add.at(b, g+nv, l[1])
        G = np.c_[s.gl, s.gl+nv]; A = sp.coo_matrix((Ke.ravel(), (np.repeat(G, 2*nb, 1).ravel(), np.tile(G, (1, 2*nb)).ravel())), (2*nv, 2*nv)).tocsr()
        x, y = s.xg.T; wall = (x < 1e-13) | (x > 1-1e-13) | (y < 1e-13) | (y > 1-1e-13); k = np.nonzero(np.r_[~wall, ~wall])[0]
        lu = sla.splu(A[k][:, k].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); pr = np.zeros((ne, nq)); s.hist = []
        for it in range(its):
            r_ = b.copy(); np.subtract.at(r_, G, np.einsum("eqi,eq->ei", Be, pr)); u = np.zeros(2*nv); u[k] = lu.solve(r_[k]); u[k] += lu.solve(r_[k]-(A@u)[k])
            pr[hard] += SF*np.einsum("eqr,eri,ei->eq", Mi[hard], Be[hard], u[G[hard]]); s.hist.append(float(b@u))
        s.u = u; s.nv = nv; s.b = b; s.flux = {int(r): float(sum((s.wq[e]*(s.dx[e]@u[s.gl[e]]+s.dy[e]@u[s.gl[e]+nv])).sum() for e in np.nonzero(s.reg == r)[0])) for r in set(s.reg)}
        return s.hist[-1]
    def at(s, z, tol=1e-9):
        """velocity at mesh nodes nearest to z"""
        from scipy.spatial import cKDTree
        d, i = cKDTree(s.xg).query(np.c_[z.real, z.imag]); return i, d
