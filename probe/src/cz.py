"""second form with a swelling motion: a stream potential that turns by a full circle round the disc, with its cut led to the other disc or out of an open side"""
import math, numpy as np
import zpot_kern as kn, zpot_space as pot, iface, mf
from zpot_space import OPT, Geo, Level, alive, terms, tri, GL, direct
from mf import J
from scn import back, star, inner, L, H, AL, UP
IMAGE = DISC = False              # how a wall's data are continued into the fluid: straight on, or by the image in that wall
def seen(X, a, b): return mf.seen(J.lin(X[:, 0]-a[0], 1, 0), J.lin(X[:, 1]-a[1], 0, 1), J.lin(X[:, 0]-b[0], 1, 0), J.lin(X[:, 1]-b[1], 0, 1))
def foot(X, c, R, o):
    """angle seen from the other source o, continued straight outwards from the disc"""
    x, y, r, d = mf.disc(X, c, R); z = R/r if DISC else 1.; fx, fy = x/r*R*z, y/r*R*z; e = np.array(c)-o; e = e/np.hypot(*e); u, v = fx+(c[0]-o[0]), fy+(c[1]-o[1]); p, q = u*e[0]+v*e[1], v*e[0]-u*e[1]; nx, ny = x/r, y/r; a, b = nx*e[0]+ny*e[1], ny*e[0]-nx*e[1]; return mf.atan2(q, p)+((1-z*z)*R if DISC else d)*((p*b-q*a)/(p*p+q*q))
def swell(X, cs, c, R, Hd, Hw):
    """unit volume a time out of disc 0; into disc 1, or out of the right open side (shared with the left one by the walls' own numbers)"""
    if cs.kind == 'r':                                          # the exact potential itself; with cs.rough a false part that has no value and no slope on any wall, for the solver to take away
        x, y, _, _ = mf.disc(X, c[0], R[0]); t = mf.curl(mf.atan2(y, x)); b = mf.curl(Hd[0]*(1-Hd[0])*.3*J.lin(X[:, 0]-c[0][0]+.5*(X[:, 1]-c[0][1])+.4, 1, .5)) if cs.rough else (0*t[0], 0*t[1]); return (t[0]+b[0])/(2*math.pi), (t[1]+b[1])/(2*math.pi)
    o = c[1] if cs.kind == 'x' else back(L+1.5, H/2); p = seen(X, c[0], o)+Hd[0]*foot(X, c[0], R[0], o)
    if cs.kind == 'x': p = p-Hd[1]*foot(X, c[1], R[1], c[0])
    W = mf.SIDE if cs.kind == 'x' else mf.SIDE[2:]; D = []; E = []
    for a, n in W:
        d = J.lin((X-a)@n, *n)
        if IMAGE:                                               # value and slope on the side met by the mirror image, which stays bounded far from it
            q = X-2*((X-a)@n)[:, None]*n; fx = J.lin(q[:, 0], 1-2*n[0]*n[0], -2*n[0]*n[1]); fy = J.lin(q[:, 1], -2*n[0]*n[1], 1-2*n[1]*n[1]); g = 2
        else: q = X-((X-a)@n)[:, None]*n; fx = J.lin(q[:, 0], 1-n[0]*n[0], -n[0]*n[1]); fy = J.lin(q[:, 1], -n[0]*n[1], 1-n[1]*n[1]); g = 1
        A = [(fx-z[0], fy-z[1]) for z in (c[0], o)]; k = [(x*n[1]-y*n[0])/(x*x+y*y) for x, y in A]; E.append(mf.seen(*A[0], *A[1])+d*(k[0]-k[1])*g); D.append(1/(d*d*d*d))
    T = sum(D[1:], D[0])
    for z, e in zip(D, E): p = p-Hw*(z/T)*e
    u, e = mf.curl(p); return u/(2*math.pi), e/(2*math.pi)
def free(A):
    """give the factors' memory back (the direct solver keeps it otherwise, step after step)"""
    if hasattr(A, 'ps'): A.ps.free_memory(everything=True); A.solve = A.ps = None
class Step:
    def __init__(s, cs, c, R, h, off, al, dt, prev, bad=1.):
        s.cs, s.c, s.R, s.h, s.off, s.badl = cs, c.copy(), R.copy(), h, np.asarray(off, float), bad; sc = cs.scene(c, R); S = iface.placed(sc, np.zeros((cs.nb, 3))); G = s.Ge = Geo(sc, pot.bits(sc)[0], S, h); s.sel, s.tf, s.ta, s.tb = terms(OPT['set']); s.nt = nt = len(s.tf); s.nz = G.nz; q = s.qc = h/4; lo = np.floor((G.lo-s.off)/q+1e-9).astype(int); hi = np.ceil((G.hi-s.off)/q-1e-9).astype(int); acc = {}; cid = {}; s.np = 0; v = math.sqrt(al); s.memo = []
        for i in range(lo[0], hi[0]):
            for j in range(lo[1], hi[1]):
                x0 = s.off+q*np.array([i, j]); X = kn.fill_box(x0[0], x0[1], q, G.seg, G.wall, G.nbr, G.circ, G.corn, G.segT, G.circT, OPT['beta'], OPT['cq'], OPT['small'], OPT['wmin'], 40, *GL, OPT['nq'], OPT['nqo'], OPT['nlow'], OPT['slope'], q)
                if not len(X): continue
                s.np += len(X); uo = prev.vel(X[:, :2]) if al else None
                for a in range(0, len(X), 1200):
                    P = X[a:a+1200, :2]; w = X[a:a+1200, 2]; r = np.sqrt(w)[:, None]; k, U, E = s.cols(P, i, j); rows = [np.hstack([2*E[0]*r, 0*r]), np.hstack([E[2]*r, 0*r])]
                    if al: rows += [np.hstack([U[d]*r*v, -uo[a:a+1200, d:d+1]*r*v]) for d in (0, 1)]
                    e = acc.setdefault(tuple(k), []); e.append(np.vstack(rows)); s.memo.append((k, w, P, U[:, :, :]))
                    if sum(len(z) for z in e) > 4000: acc[tuple(k)] = [tri(np.vstack(e))]
        s.box = [(None, None, [cid.setdefault(z, len(cid)) for z in k], tri(np.vstack(Rw))) for k, Rw in acc.items()]; s.cid = cid; m = cs.m; I = np.eye(m+1); A = Level(list(cid), s.box, nt, s.nz); X = direct(A, I); g, _ = A.pair(X, I); s.G = g[:m, :m]; s.g0 = g[:m, m]; s.nun = A.n; s.nadd = 1; s.sol = s.un(A, X, np.arange(nt)); free(A)
        k = pot.sub_terms(OPT['set'], OPT['sub']); o = lambda q, w: np.concatenate([a*nt+k for a in range(q)]+[np.arange(q*nt, w)]); B = Level(list(cid), [(None, None, z, tri(Rw[:, o(len(z), Rw.shape[1])])) for _, _, z, Rw in s.box], len(k), s.nz); s.low = s.un(B, direct(B, I), k); free(B)
    def un(s, A, X, k): n = A.nc*A.nt; raw = np.zeros((A.nc, s.nt, X.shape[1])); raw[:, k] = np.einsum('zij,zjk->zik', A.B, X[:n].reshape(A.nc, A.nt, -1)); return raw, X[n:]/A.dz[:, None]
    def cols(s, P, i, j):
        G = s.Ge; n = len(P); Hs, B, _, _ = G.shapes(P, s.sel); c, N = alive(P-s.off, s.h, i, j); cc = s.off+s.h*(np.array(c, float)+.5); A = kn.columns(Hs, B, G.bod, G.cen, G.num, G.nz+3*len(G.cen), N, P, cc, s.h, s.tf, s.ta, s.tb, 1., np.ones(n)); E = np.stack([A[:n]/2, -A[:n]/2, A[n:2*n]]); U = np.stack([A[2*n:3*n], A[3*n:]])
        Hd = {int(b): J(np.asarray(Hs[k])) for k, b in enumerate(G.bod) if b >= 0}; Hw = J(sum(np.asarray(Hs[k]) for k, b in enumerate(G.bod) if b < 0)); u, e = swell(P, s.cs, s.c, s.R, Hd, Hw); return [tuple(z) for z in c], np.concatenate([U, u[:, :, None]*s.badl], 2), np.concatenate([E, e[:, :, None]*s.badl], 2)
    def full(s, sol, c, z): raw, num = sol; return np.r_[np.concatenate([raw[s.cid[a]]@z if a in s.cid else np.zeros(s.nt) for a in c]), num@z, z[:-1]]
    def finish(s, q):
        s.q = q; z = s.z = np.r_[q, 1.]; s.num = s.sol[1]@z; s.Q = s.Ge.Qz@s.num if len(s.Ge.Qz) else np.zeros(0)
        if len(s.Q): s.Q = s.Q-np.array([0, q[-1]*s.badl])
        D = {}; T = np.zeros(2)
        for c, w, P, U in s.memo:
            f = U@s.full(s.sol, c, z); d = f-U@s.full(s.low, c, z); a = D.setdefault(tuple(np.floor((P.mean(0)-s.off)/s.h).astype(int)), np.zeros(5)); a += np.r_[w.sum(), d@w, f@w]; T += [w@(f**2).sum(0), w.sum()]
        sc = math.sqrt(T[0]/T[1]); m = max(np.hypot(*a[1:3])/max(np.hypot(*a[3:]), sc*a[0]) for a in D.values() if a[0] > .02*s.h**2); s.marks = dict(speed=float(m)); s.warn = bool(m > OPT['tell']); s.memo = []
    def vel(s, X):
        G = s.Ge; X = np.asarray(X, float); o = np.zeros((len(X), 2)); inn = kn.where(X, G.seg, G.circ); f = np.flatnonzero(inn); q = np.floor((X[f]-s.off)/s.qc).astype(int); k = q[:, 0]*1000003+q[:, 1]
        for z in np.unique(k):
            m = f[k == z]; i, j = q[k == z][0]
            for a in range(0, len(m), 1200): b = m[a:a+1200]; c, U, _ = s.cols(X[b], i, j); o[b] = (U@s.full(s.sol, c, s.z)).T
        for k in range(s.cs.nb): m = ~inn & (np.hypot(*(X-s.c[k]).T) <= s.R[k]*(1+1e-9)); o[m] = inner(X[m], s.c[k], s.R[k], s.q[3*k:3*k+3], s.q[-1]*s.cs.sgn[k])
        return o
