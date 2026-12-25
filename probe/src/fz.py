"""second form (one potential): its own functions, points and solver class; laws, extra functions and the exact answer come from outside"""
import math
import numpy as np, scipy.sparse as sp
import zpot_kern as kn, zpot_space as pot, mf, iface
from zpot_space import OPT, Geo, Level, alive, terms, tri, GL, direct
from mf import J
def scene(discs=()):
    n = max(len(discs), 1); return dict(name='g', group='g', rho=0., wall=dict(hull=mf.ROOM, blocks=[], rooms=[mf.ROOM], ends=[]), solids=[dict(body=k, ref=list(map(float, c)), disc=[*map(float, c), R], rim=[], conv=[]) for k, (c, R) in enumerate(discs)], paths=[dict(v=[0]*3, a=[0]*3, om=0., ph=0.)]*n, probe=[], travel=1.)
def clip(P, n, c):
    Q = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        x, y = a@n-c, b@n-c
        if x >= 0: Q.append(a)
        if x*y < 0: Q.append(a+(b-a)*x/(x-y))
    return np.array(Q).reshape(-1, 2)
def fan(P, m=12):
    g, w = GL[0][m, :m], GL[1][m, :m]; o = []
    for k in range(1, len(P)-1):
        b, c = P[k]-P[0], P[k+1]-P[k]; Jc = abs(b[0]*c[1]-b[1]*c[0]); s, t = np.repeat(g, m), np.tile(g, m); o.append(np.column_stack([P[0]+s[:, None]*(b+t[:, None]*c), Jc*s*np.repeat(w, m)*np.tile(w, m)]))
    return np.concatenate(o) if o else np.zeros((0, 3))
def monos(N, P, cc, h, deg):
    x = J.lin((P[:, 0]-cc[0])/h, 1/h, 0); y = J.lin((P[:, 1]-cc[1])/h, 0, 1/h); o = []
    for i in range(deg+1):
        for j in range(deg+1-i):
            z = N
            for _ in range(i): z = z*x
            for _ in range(j): z = z*y
            o.append(z)
    return o
class Z:
    """law: mu(X, rate) -> viscosity; drag(X) -> drag number; lam -> volume number. vol: extra potential for materials that change volume. kink: depth of a layer function at the slab's face. pas: earlier answer for a law that depends on it"""
    def __init__(s, h, off, exact, discs=(), mu=None, drag=None, lam=None, vol=False, kink=None, cut=None, soft=None, link=True, prev=None, fault=1.):
        sc = scene(discs); S = iface.placed(sc, iface.pose(sc, 0.)) if discs else []; bit = (('r', 0), list(range(len(discs)))); G = s.G = Geo(sc, bit, S, h); sel, tf, ta, tb = terms(OPT['set']); s.h = h; nt = len(tf); nb = len(discs); off = np.asarray(off, float); s.discs = discs
        wx = list(sel).index(0) if 0 in sel else len(sel); sel = np.array(sel) if wx < len(sel) else np.r_[sel, 0]; nk = 3 if kink else 0; nv = 10 if vol else 0; ne = nk+nv; nmo = (3 if soft else 0)*nb; nex = 3*nb+(nmo if nmo else 0); s.nk = nex
        q = h/4; lo = np.floor((G.lo-off)/q+1e-9).astype(int); hi = np.ceil((G.hi-off)/q-1e-9).astype(int); acc = {}; cid = {}; vac = {}; s.np = 0; s.work = 0.; s.true = np.zeros(4); s.chg = np.zeros(2); s.ar = {}
        ln = None
        if cut is not None: a, b = np.array(cut[0]), np.array(cut[1]); d = (b-a)/np.hypot(*(b-a)); nr = np.array([-d[1], d[0]]); ln = nr, float(nr@a)     # normal points out of the lower layer
        nn = 0
        for i in range(lo[0], hi[0]):
            for j in range(lo[1], hi[1]):
                x0 = off+q*np.array([i, j]); co = x0+q*np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]); z = None if ln is None else co@ln[0]-ln[1]
                if z is not None and z.min() < -1e-12 and z.max() > 1e-12:
                    for k in range(4): p = np.array(mf.ROOM[k]); t = np.array(mf.ROOM[(k+1) % 4])-p; m = np.array([-t[1], t[0]]); co = clip(co, m, m@p) if len(co) else co
                    X = np.concatenate([fan(clip(co, sg*ln[0], sg*ln[1])) for sg in (1, -1)]) if len(co) > 2 else np.zeros((0, 3))
                else: X = kn.fill_box(x0[0], x0[1], q, G.seg, G.wall, G.nbr, G.circ, G.corn, G.segT, G.circT, OPT['beta'], OPT['cq'], OPT['small'], OPT['wmin'], 40, *GL, OPT['nq'], OPT['nqo'], OPT['nlow'], OPT['slope'], q)
                if not len(X): continue
                s.np += len(X)
                for a in range(0, len(X), 1500):
                    P = X[a:a+1500, :2]; w = X[a:a+1500, 2]; n = len(P); Hs, B, _, _ = G.shapes(P, sel); c, N = alive(P-off, h, i, j); cc = off+h*(np.array(c, float)+.5); m = len(c)
                    A = kn.columns(Hs, B, G.bod, G.cen, G.num, G.nz+3*len(G.cen), N, P, cc, h, tf, ta, tb, 1., np.ones(n)); A = A[:, :m*nt+G.nz+3*nb]; E = np.stack([A[:n]/2, -A[:n]/2, A[n:2*n]]); V = np.stack([A[2*n:3*n], A[3*n:]])
                    ex = []                                     # functions beyond the form's own, cell by cell
                    if ne:
                        w2 = J(B[wx]); Wv = np.sqrt(w2.a[0]); Wx, Wy = w2.a[1]/(2*Wv), w2.a[2]/(2*Wv)
                        if nk: d = J.lin(np.maximum(ln[1]-P@ln[0], 0), *(-ln[0])); d.a[1:3] *= (d.a[0] > 0); e = np.exp(-d.a[0]/kink) if np.isfinite(kink) else 1.; ins = d.a[0] > 0; La = d.f(d.a[0]-kink*(1-e), 1-e, e/kink*ins)*w2 if np.isfinite(kink) else (d*d)*.5*w2
                        for k in range(m):
                            Nk = J(N[k]); o = []
                            if nk:
                                z = (off+h*(np.array(c[k])+.5))@ln[0]-ln[1]; near = abs(z) < h*.75*np.abs(ln[0]).sum()
                                for f in monos(Nk, P, cc[k], h, 1): o.append(mf.curl(f*La) if near else (np.zeros((2, n)), np.zeros((3, n))))
                            if nv:
                                for f in monos(Nk, P, cc[k], h, 3): a_ = f.a; o.append((np.stack([Wv*a_[1], Wv*a_[2]]), np.stack([Wx*a_[1]+2*Wv*a_[3], Wy*a_[2]+2*Wv*a_[5], Wy*a_[1]+Wx*a_[2]+2*Wv*a_[4]])))
                            ex.append((np.stack([z[0] for z in o], -1), np.stack([z[1] for z in o], -1)))
                    pc = lambda F, k, D: np.concatenate([F[:, :, k*nt:(k+1)*nt]]+([ex[k][D]] if ne else []), 2)
                    mo = lambda F, D: [F[:, :, m*nt+G.nz:]]+([np.stack([z[D] for z in sf], -1)] if soft else [])
                    if soft:
                        sf = []; Hj = {int(b): J(Hs[k]) for k, b in enumerate(G.bod) if b >= 0}
                        for k in range(nb): x, y, _, _ = mf.disc(P, *discs[k]); M = mf.modes(x, y, discs[k][1]); sf += [mf.curl(Hj[k]*M[3]), mf.curl(Hj[k]*M[4]), (np.zeros((2, n)), np.zeros((3, n)))]
                        if link: sd = [1/(d*d*d*d) for d, _ in mf.sides(P)]; T = sum(sd[1:], sd[0]); Hr = J(sum(Hs[k] for k, b in enumerate(G.bod) if b < 0)); z = mf.curl(mf.swell(P, [Hj[0], Hj[1]], [Hr*(q_/T) for q_ in sd])); sf[2] = mf.curl(mf.cutoff(P, [Hj[0], Hj[1]])) if link == 'cut' else z
                    # order: cells' terms | numbers | motions, stretches (unknown here) | target
                    V = np.concatenate([pc(V, k, 0) for k in range(m)]+[V[:, :, m*nt:m*nt+G.nz]]+mo(V, 0), 2); E = np.concatenate([pc(E, k, 1) for k in range(m)]+[E[:, :, m*nt:m*nt+G.nz]]+mo(E, 1), 2)
                    ut, Et = exact(P); r2 = lambda E: 2*E[0]**2+2*E[1]**2+E[2]**2; mt = mu(P, r2(Et)) if mu else np.ones(n)
                    if prev is not None: e1, e0 = prev(E, c, m); mk = mu(P, r2(e1))*1.; s.chg += [w@r2(e1-e0), w@r2(e1)]
                    else: mk = mt
                    mk = mk*fault; ws = np.sqrt(w*mk); g = mt/mk; f2 = np.sqrt(2.); R = [np.hstack([E[0]*(f2*ws)[:, None], -(Et[0]*g*f2*ws)[:, None]]), np.hstack([E[1]*(f2*ws)[:, None], -(Et[1]*g*f2*ws)[:, None]]), np.hstack([E[2]*ws[:, None], -(Et[2]*g*ws)[:, None]])]
                    if lam is not None: wl = np.sqrt(w*lam*fault); R.append(np.hstack([(E[0]+E[1])*wl[:, None], -((Et[0]+Et[1])*wl/fault)[:, None]]))
                    if drag is not None: kd = drag(P); wd = np.sqrt(w*kd*fault); R += [np.hstack([V[k]*wd[:, None], -(ut[k]*wd/fault)[:, None]]) for k in (0, 1)]
                    ar = s.ar; ar[tuple(c)] = ar.get(tuple(c), 0.)+w.sum(); Y = np.vstack([np.hstack([V[k]*np.sqrt(w)[:, None], -(ut[k]*np.sqrt(w))[:, None]]) for k in (0, 1)]); pw = w@(mt*r2(Et))+(lam or 0)*(w@(Et[0]+Et[1])**2)+(0 if drag is None else w@(kd*(ut**2).sum(0))); s.true += [w@(ut**2).sum(0), pw, w@r2(Et), 0]
                    for D, M in ((acc, R), (vac, [Y])):
                        e = D.setdefault(tuple(c), []); e += M
                        if sum(len(z) for z in e) > 6000: D[tuple(c)] = [tri(np.vstack(e))]
                    s.work += n*float(m*(nt+ne)+G.nz+nex)**2
        s.nt = nt+ne; s.nz = G.nz+nex; box = [(None, None, [cid.setdefault(z, len(cid)) for z in c], tri(np.vstack(R))) for c, R in acc.items()]; s.vac = [([cid[z] for z in c], tri(np.vstack(R))) for c, R in vac.items()]; s.cid = cid; s.keys = list(vac)
        if soft:                                                 # the discs' own energy, known in closed form
            lnk = [z for z in range(3*nb+3*nb)]; Eb = np.zeros((nmo+3*nb, nmo+3*nb)); c0 = np.zeros(nmo+3*nb)
            for k in range(nb):
                D = mf.inner(k, *soft); ix = np.r_[3*k:3*k+3, 3*nb+3*k:3*nb+3*k+3]; Eb[np.ix_(ix, ix)] += D; c0[ix] = mf.MOD[k]
            T = np.eye(len(c0)); j1, j2 = 3*nb+2, 3*nb+5; T[j2, j1] = -1.; T[j2, j2] = 0.        # one number for the volume that passes
            Eb = T.T@Eb@T; w_, U_ = np.linalg.eigh(Eb); sq = np.sqrt(np.maximum(w_, 0))[:, None]*U_.T; row = np.zeros((len(sq), s.nt+s.nz+1)); row[:, s.nt+G.nz:-1] = sq*math.sqrt(fault); row[:, -1] = -sq@c0/math.sqrt(fault); c = box[0][2]; box.append((None, None, [c[0]], row)); s.true[1] += c0@Eb@c0
        s.A = Level(list(cid), box, s.nt, s.nz); s.x = direct(s.A, np.ones((1, 1))); A = s.A; n = A.nc*A.nt; s.raw = np.einsum('zij,zj->zi', A.B, s.x[:n, 0].reshape(A.nc, -1)); s.num = s.x[n:, 0]/A.dz; s.res = np.abs(A.resid(s.x, np.ones((1, 1)))).max()
        s.nun = A.n; s.held = sum(R.size if R.shape[0] > R.shape[1] else R.shape[0]*R.shape[1]-R.shape[0]*(R.shape[0]-1)/2 for R in A.R)+A.nc*A.nt*(A.nt+1)/2; pw = A.pair(s.x, np.ones((1, 1)))[1][0]; s.gap = pw
        ev = sum(((R@np.r_[np.concatenate([s.raw[z] for z in c]), s.num, 1.])**2).sum() for c, R in s.vac); s.errs = dict(vel=math.sqrt(ev/s.true[0]), strain=math.sqrt(pw/s.true[1]))
        b = s.num[G.nz:]; s.body = b; s.mark(box, nt, ne)
    def mark(s, box, nt, ne):
        """the form's own mark: the answer with fewer functions a cell; largest local change of the speed"""
        k = np.r_[pot.sub_terms(OPT['set'], OPT['sub']), nt+np.arange(ne)]; o = lambda m, w: np.concatenate([q*s.nt+k for q in range(m)]+[np.arange(m*s.nt, w)]); L = Level(list(s.cid), [(None, None, c, tri(R[:, o(len(c), R.shape[1])])) for _, _, c, R in box], len(k), s.nz); x = direct(L, np.ones((1, 1))); n = L.nc*L.nt; raw = np.zeros((L.nc, s.nt)); raw[:, k] = np.einsum('zij,zj->zi', L.B, x[:n, 0].reshape(L.nc, -1)); num = x[n:, 0]/L.dz; g = math.sqrt(s.true[0]/sum(s.ar.values())); m = 0.
        for (c, R), a in zip(s.vac, [s.ar[c] for c in s.keys]):
            if a < .02*s.h**2: continue
            f = np.r_[np.concatenate([s.raw[z] for z in c]), s.num, 1.]; e = np.r_[np.concatenate([raw[z] for z in c]), num, 1.]; m = max(m, np.linalg.norm(R@(f-e))/math.sqrt(a)/max(np.linalg.norm(R[:, :-1]@f[:-1])/math.sqrt(a), g))
        s.speed = m; s.warn = bool(m > OPT['tell'])
    def rates(s, last=None):
        """strain of the answer, for the next pass"""
        def f(E, c, m): y = E@np.r_[np.concatenate([s.raw[s.cid[z]] for z in c]), s.num]; return y, (y*0 if last is None else E@np.r_[np.concatenate([last.raw[last.cid[z]] for z in c]), last.num])
        return f
    def bodies(s, true):
        nb = len(s.discs)
        if not nb: return 0.
        c = s.body.copy(); t = np.asarray(true, float)
        if t.shape[1] == 3: return float(abs(c-t.ravel()).max()/abs(t).max())
        c = np.array([np.r_[c[3*k:3*k+3], c[3*nb+3*k:3*nb+3*k+3]] for k in range(nb)]); c[1, 5] = -c[0, 5]; s.c = c; return float(abs(c-t).max()/abs(t).max())
