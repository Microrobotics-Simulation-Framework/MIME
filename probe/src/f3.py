"""3-D wall lift + lattice velocity + corner rows, with one scalar per body for the film's flux.
Level box in a cubic room, Stokes flow, viscosity 1. u = T curl(P + H grad phi) + m (share V + chi v)."""
import numpy as np, scipy.sparse as sp, itertools

class J:  # value, gradient, second derivatives
    __slots__ = ("v", "g", "h")
    def __init__(s, v, g, h): s.v, s.g, s.h = v, g, h
    def __add__(s, o):
        if isinstance(o, J): return J(s.v + o.v, s.g + o.g, s.h + o.h)
        return J(s.v + o, s.g, s.h)
    __radd__ = __add__
    def __neg__(s): return J(-s.v, -s.g, -s.h)
    def __sub__(s, o): return s + (-o)
    def __rsub__(s, o): return (-s) + o
    def __mul__(s, o):
        if isinstance(o, J):
            x = s.g[:, :, None] * o.g[:, None, :]
            return J(s.v * o.v, s.v[:, None] * o.g + o.v[:, None] * s.g,
                     s.v[:, None, None] * o.h + o.v[:, None, None] * s.h + x + x.transpose(0, 2, 1))
        return J(s.v * o, s.g * o, s.h * o)
    __rmul__ = __mul__
    def f(s, a, b, c):
        return J(a, b[:, None] * s.g, b[:, None, None] * s.h + c[:, None, None] * s.g[:, :, None] * s.g[:, None, :])
    def inv(s): return s.f(1 / s.v, -1 / s.v**2, 2 / s.v**3)

def const(N, c): return J(np.full(N, float(c)), np.zeros((N, 3)), np.zeros((N, 3, 3)))
def coord(X, k, c=0.):
    g = np.zeros_like(X); g[:, k] = 1
    return J(X[:, k] - c, g, np.zeros((len(X), 3, 3)))
def boxdist(X, c, s):
    y = X - c; q = np.abs(y) - s; on = q > 0; q = np.where(on, q, 0.); d = np.sqrt((q * q).sum(1))
    g = q * np.sign(y) / d[:, None]
    h = -g[:, :, None] * g[:, None, :]; h[:, range(3), range(3)] += on
    return J(d, g, h / d[:, None, None])

EPS = np.zeros((3, 3, 3))
for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): EPS[a, b, c] = 1; EPS[a, c, b] = -1

def potential(X, k, j, org):
    """vector potential of motion j (0..2 speed, 3..5 spin) with no component k; list of 3 jets."""
    N = len(X); r = [coord(X, i, org[i]) for i in range(3)]; A = [const(N, 0) for _ in range(3)]
    a, b = (k + 1) % 3, (k + 2) % 3   # a, b, k cyclic
    if j < 3:
        if j == a: A[b] = -1. * r[k]
        elif j == b: A[a] = r[k]
        else: A[a] = -.5 * r[b]; A[b] = .5 * r[a]
    else:
        o = j - 3
        if o != k: A[o] = -.5 * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
        else:   # spin about the wall's normal: V = (-r_b, r_a, 0) in (a, b, k)
            A[a] = r[k] * r[a]; A[b] = r[k] * r[b]
    return A
def rigid(X, j, org):
    N = len(X); V = np.zeros((N, 3)); G = np.zeros((N, 3, 3))
    if j < 3: V[:, j] = 1
    else:
        o = np.zeros(3); o[j - 3] = 1; V = np.cross(o, X - org); G[:] = np.einsum('aib,i->ab', EPS, o)
    return V, G

def share_S(d, h):     # (1 - t)^2 / t, t = d / 2 h, nothing beyond
    t = np.minimum(d.v / (2 * h), 1.); on = t < 1
    return d.f((1 - t)**2 / t, np.where(on, 1 - 1 / t**2, 0) / (2 * h), np.where(on, 2 / t**3, 0) / (2 * h)**2)
def dshare(d, h):      # its slope
    t = np.minimum(d.v / (2 * h), 1.); on = t < 1
    return d.f(np.where(on, 1 - 1 / t**2, 0) / (2 * h), np.where(on, 2 / t**3, 0) / (2 * h)**2, np.where(on, -6 / t**4, 0) / (2 * h)**3)

class Fields:
    def __init__(s, L, c, half, h, law="S", tau=True, org=None):
        s.L, s.c, s.half, s.h, s.law, s.tau = L, np.array(c, float), np.array(half, float), h, law, tau
        s.org = s.c if org is None else np.array(org, float)
    def at(s, X, mot):
        """w (value, grad) of the lattice functions; W (value, grad) for the scalar; known flow and gradient; m"""
        N = len(X); h = s.h; db = boxdist(X, s.c, s.half); de = []
        for k in range(3):
            x = coord(X, k); de += [(k, 1., x), (k, -1., s.L - x)]
        def share(d):
            if s.law == "H": return d.inv()
            return share_S(d, h)
        ab = share(db); tot = ab
        for _, _, d in de: tot = tot + share(d)
        chi = (tot + 1.).inv() if s.law == "S" else tot.inv()
        sh = ab * chi
        # one lift a body: the other walls together, joint distance R from their added shares (one wall: R = its distance;
        # walls beyond the shares' reach of 2 h do not count), n = grad R its direction
        A0 = const(N, 0)
        for _, _, d in de: A0 = A0 + share_S(d, h)
        q = 2 + A0.v; rt = np.sqrt(np.maximum(q * q - 4, 1e-300)); tR = np.maximum((q - rt) / 2, 1e-300); tR = 1 / ((q + rt) / 2)
        inn = tR < 1 - 1e-7; g1 = np.where(inn, 2 * h / (1 - 1 / np.minimum(tR, .9999999)**2), 0); R = A0.f(2 * h * tR, g1, -g1**3 * 2 / tR**3 / (2 * h)**2)
        D = R + db; q = np.clip(D.v / h - 1, 0, 1)
        t = D.f(1 - q * q * (3 - 2 * q), -6 * q * (1 - q) / h, np.where((q > 0) & (q < 1), -(6 - 12 * q), 0) / h**2)
        if not s.tau: t = const(N, 0)
        m = 1. - t; W = np.zeros((N, 3)); dW = np.zeros((N, 3, 3)); U = np.zeros((len(mot), N, 3)); G = np.zeros((len(mot), N, 3, 3))
        on = np.flatnonzero(t.v > 0)
        if len(on):
            cut = lambda j: J(j.v[on], j.g[on], j.h[on])
            t = cut(t); R = cut(R); e = R * cut(D).inv(); H = e * e * (3. - 2. * e); Y = X[on]
            z = 2. * (e * e * (1. - e)) * cut(db); nr = [const(len(on), 0) for _ in range(3)]
            ia = dshare(R, h).inv()
            for k, sg, d in de: nr[k] = nr[k] + sg * (dshare(cut(d), h) * ia)
            W[on] = t.v[:, None] * H.g
            dW[on] = H.g[:, :, None] * t.g[:, None, :] + t.v[:, None, None] * H.h
            for i, j in enumerate(mot):
                A = potential(Y, 2, j, s.org); V, GV = rigid(Y, j, s.org); V = [J(V[:, a], GV[:, a], np.zeros((len(on), 3, 3))) for a in range(3)]
                P = []
                for a in range(3):
                    b, c = (a + 1) % 3, (a + 2) % 3
                    P.append(H * A[a] - z * (nr[b] * V[c] - nr[c] * V[b]))
                dP = np.stack([p.g for p in P], 1); hP = np.stack([p.h for p in P], 1)
                u = np.einsum('acd,ndc->na', EPS, dP); gu = np.einsum('acd,ndcb->nab', EPS, hP)
                U[i][on] = t.v[:, None] * u; G[i][on] = u[:, :, None] * t.g[:, None, :] + t.v[:, None, None] * gu
        ms = m * sh
        for i, j in enumerate(mot):
            V, GV = rigid(X, j, s.org)
            U[i] += ms.v[:, None] * V; G[i] += V[:, :, None] * ms.g[:, None, :] + ms.v[:, None, None] * GV
        w = m * chi
        return w.v, w.g, W, dW, U, G, m.v

def facqr(G):
    s = np.sqrt((G * G).sum(0)); s[s == 0] = 1; return np.linalg.qr(G / s, mode='r') * s   # columns scaled first
def lag2(x):   # quadratic lattice functions on [0,1], nodes 0, 1/2, 1
    return (np.stack([(1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)], 1),
            np.stack([4 * x - 3, 4 - 8 * x, 4 * x - 1], 1))
def spl2(x):   # quadratic splines on one cell
    return (np.stack([(1 - x)**2 / 2, .5 + x * (1 - x), x * x / 2], 1), np.stack([x - 1, 1 - 2 * x, x], 1),
            np.stack([np.ones_like(x), -2 * np.ones_like(x), np.ones_like(x)], 1))

def breaks(L, planes, h, o1, o2, hs, fine, ext):
    """break places of one direction: lattice planes, scalar's planes, walls, graded beside the body's faces"""
    P = [0., L] + list(planes)
    for o, s in ((o1, h), (o2, hs)): P += list(o + s * np.arange(np.floor(-o / s), np.ceil((L - o) / s) + 1))
    for p in planes:
        r = fine
        while r < ext: P += [p - r, p + r]; r *= 3
    for p in (0., L): P += [p + h / 4, p - h / 4]
    P = np.unique(np.round([p for p in P if 0 <= p <= L], 12)); Q = [P[0]]
    for p in P[1:]:
        if p - Q[-1] > 1e-9: Q.append(p)
    Q = np.array(Q); out = [Q[0]]
    for a, b in zip(Q[:-1], Q[1:]):
        n = int(np.ceil((b - a) / (.51 * h))); out += list(a + (b - a) * np.arange(1, n + 1) / n)
    return np.array(out)

def assemble(L=4., size=(1., 1., .5), gap=.1, lev=1, off=(.37, .21, .13), law="S", tau=True, scalar="body", mot=(2, 0, 4),
             n=4, H=1., cxy=(2., 2.), log=print, sref=0, org=None, keep=False):
    h = H / 2**lev; half = np.array(size) / 2; c = np.array([cxy[0], cxy[1], gap + half[2]])
    F = Fields(L, c, half, h, law, tau, org=(c[0], c[1], gap / 2) if org is None else org)
    o = np.array(off, float) - H * np.ceil(np.array(off) / H)      # lattice corner at or below 0
    nc = np.ceil((L - o) / H - 1e-12).astype(int) * 2**lev         # cells a direction
    if scalar == "room": os, ns = o.copy(), nc.copy()
    else:
        k0 = np.ceil(c / H).astype(int); os = c - H * k0; ns = np.ceil((L - os) / H - 1e-12).astype(int) * 2**lev
    ns = ns * 2**sref; hs = h / 2**sref
    nn = 2 * nc + 1; NV = int(np.prod(nn)) * 3; mm = ns + 2; NS = int(np.prod(mm)); npz = nc + 1; NP = int(np.prod(npz))
    gx, gw = np.polynomial.legendre.leggauss(n); gx = (gx + 1) / 2; gw = gw / 2
    ax = []
    for k in range(3):
        B = breaks(L, (c[k] - half[k], c[k] + half[k]), h, o[k], os[k], hs, min(gap, h), 1.5 * h)
        a, b = B[:-1], B[1:]; x = (a[:, None] + (b - a)[:, None] * gx).ravel(); wt = ((b - a)[:, None] * gw).ravel()
        ax.append((x, wt, np.repeat(np.floor(((a + b) / 2 - o[k]) / h).astype(int), n)))
    log("points a direction", [len(a[0]) for a in ax], "cells", nc, "h", h)
    M = len(mot); NT = NV + NS
    K = sp.csr_matrix((NT, NT)); Bm = sp.csr_matrix((NP, NT)); MpI = []; MpJ = []; MpV = []; MpW = []
    b = np.zeros((NT, M)); g = np.zeros((NP, M)); E0 = np.zeros((M, M)); mass = 0.
    cells = []; buf = [[], [], []]; bb = [[], [], []]; cnt = 0; pts = 0
    def flush():
        nonlocal K, Bm, cnt
        if buf[0]:
            K = K + sp.coo_matrix((np.concatenate(buf[2]), (np.concatenate(buf[0]), np.concatenate(buf[1]))), (NT, NT)).tocsr()
            Bm = Bm + sp.coo_matrix((np.concatenate(bb[2]), (np.concatenate(bb[0]), np.concatenate(bb[1]))), (NP, NT)).tocsr()
        for z in buf + bb: z.clear()
        cnt = 0
    for cell in itertools.product(*[range(v) for v in nc]):
        ix = [np.flatnonzero(ax[k][2] == cell[k]) for k in range(3)]
        if min(map(len, ix)) == 0: continue
        x1 = [ax[k][0][ix[k]] for k in range(3)]; w1 = [ax[k][1][ix[k]] for k in range(3)]
        G3 = np.stack(np.meshgrid(*x1, indexing='ij'), -1).reshape(-1, 3); wt = np.einsum('i,j,k->ijk', *w1).ravel()
        fl = (np.abs(G3 - c) > half).any(1)
        if not fl.any(): continue
        X = G3[fl]; wt = wt[fl]; pts += len(X)
        w, dw, W, dW, U, GU, m = F.at(X, mot)
        xi = (X - o) / h - np.array(cell)
        N, dN = zip(*[lag2(xi[:, k]) for k in range(3)])
        f = np.einsum('ni,nj,nk->nijk', *N).reshape(len(X), 27)
        df = np.stack([np.einsum('ni,nj,nk->nijk', *[(dN if a == k else N)[k] for k in range(3)]).reshape(len(X), 27) for a in range(3)], 2) / h
        gf = w[:, None, None] * df + f[:, :, None] * dw[:, None, :]        # gradient of w N_i
        nd = np.stack(np.meshgrid(*[2 * cell[k] + np.arange(3) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
        nid = (nd[:, 0] * nn[1] + nd[:, 1]) * nn[2] + nd[:, 2]; dv = (nid[:, None] * 3 + np.arange(3)).ravel()
        g1 = gf * wt[:, None, None]; Q = np.einsum('nia,njb->iajb', g1, gf, optimize=True)
        Kv = np.einsum('iajb->ibja', Q).copy(); tr = np.einsum('iaja->ij', Q)
        for a in range(3): Kv[:, a, :, a] += tr
        Kv = Kv.reshape(81, 81)
        S = GU + GU.transpose(0, 1, 3, 2)        # 2 D(known)
        dU = np.einsum('jnaa->jn', GU)
        hat = np.einsum('ni,nj,nk->nijk', *[np.stack([1 - xi[:, k], xi[:, k]], 1) for k in range(3)]).reshape(len(X), 8)
        cd = np.stack(np.meshgrid(*[cell[k] + np.arange(2) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
        rid = (cd[:, 0] * npz[1] + cd[:, 1]) * npz[2] + cd[:, 2]
        hw = hat * wt[:, None]
        E0 += .5 * np.einsum('inab,jnab,n->ij', S, S, wt)
        bv = np.einsum('nia,jnca,n->icj', gf, S, wt, optimize=True).reshape(81, M)
        Bv = np.einsum('nr,nia->ria', hw, gf).reshape(8, 81)
        np.add.at(b, dv, -bv); np.add.at(g, rid, -hw.T @ dU.T)
        MpI.append(np.repeat(rid, 8)); MpJ.append(np.tile(rid, 8))
        MpV.append((hw.T @ hat).ravel()); MpW.append((hw.T @ (hat * (m > 0)[:, None])).ravel())
        ids = dv; Ke = Kv; Be = Bv
        if keep:      # strain of each function at the points, root weight: K = G'G without squaring
            sq = np.sqrt(wt / 2); Gl = np.zeros((len(X), 9, 27, 3))
            for a in range(3):
                for e in range(3): Gl[:, 3 * a + e, :, a] += gf[:, :, e] * sq[:, None]; Gl[:, 3 * a + e, :, e] += gf[:, :, a] * sq[:, None]
            Gl = Gl.reshape(9 * len(X), 81)
        on = np.flatnonzero(np.abs(W).sum(1) > 0)
        if scalar != "none" and len(on):
            y = (X[on] - os) / hs; cs = np.clip(np.floor(y + 1e-9).astype(int), 0, ns - 1); lo = cs.min(0); nl = cs.max(0) - lo + 3
            s1 = []
            for k in range(3):
                v = spl2(y[:, k] - cs[:, k]); full = []
                for q in range(3):
                    z = np.zeros((len(on), nl[k])); z[np.arange(len(on))[:, None], (cs[:, k] - lo[k])[:, None] + np.arange(3)] = v[q] / hs**q; full.append(z)
                s1.append(full)
            tp = lambda q: np.einsum('ni,nj,nk->nijk', *[s1[k][q[k]] for k in range(3)]).reshape(len(on), -1)
            ns3 = int(np.prod(nl)); d1 = np.stack([tp([int(a == k) for k in range(3)]) for a in range(3)], 2)
            d2 = np.empty((len(on), ns3, 3, 3))
            for a in range(3):
                for e in range(a, 3): d2[:, :, a, e] = d2[:, :, e, a] = tp([(a == k) + (e == k) for k in range(3)])
            gs = np.einsum('acd,ncb,nid->niab', EPS, dW[on], d1, optimize=True) + np.einsum('acd,nc,nidb->niab', EPS, W[on], d2, optimize=True)
            Ss = gs + gs.transpose(0, 1, 3, 2); wo = wt[on]
            R = (Ss * np.sqrt(wo / 2)[:, None, None, None]).transpose(1, 0, 2, 3).reshape(ns3, -1); Kss = R @ R.T
            Kvs = np.einsum('nia,njca,n->icj', gf[on], Ss, wo, optimize=True).reshape(81, ns3)
            bs = np.einsum('niab,jnab,n->ij', Ss, S[:, on], wo, optimize=True) / 2
            Bs = hw[on].T @ np.einsum('niaa->ni', gs)
            sd = np.stack(np.meshgrid(*[lo[k] + np.arange(nl[k]) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
            sid = NV + (sd[:, 0] * mm[1] + sd[:, 1]) * mm[2] + sd[:, 2]
            np.add.at(b, sid, -bs); ids = np.concatenate([dv, sid]); Ke = np.block([[Kv, Kvs], [Kvs.T, Kss]]); Be = np.hstack([Bv, Bs])
        if keep:
            if len(ids) > 81:
                Gs = np.zeros((len(X), 9, ns3)); Gs[on] = Ss.transpose(0, 2, 3, 1).reshape(len(on), 9, ns3) * np.sqrt(wo / 2)[:, None, None]; Gl = np.hstack([Gl, Gs.reshape(-1, ns3)])
            cells.append((ids.copy(), facqr(Gl), cell, float(wt.sum()), float((m > 0) @ wt), float(m.max())))
        q = len(ids); buf[0].append(np.repeat(ids, q)); buf[1].append(np.tile(ids, q)); buf[2].append(Ke.ravel())
        bb[0].append(np.repeat(rid, q)); bb[1].append(np.tile(ids, 8)); bb[2].append(Be.ravel()); cnt += q * q
        if cnt > 1.5e7: flush()
    flush()
    mk = lambda V: sp.coo_matrix((np.concatenate(V), (np.concatenate(MpI), np.concatenate(MpJ))), (NP, NP)).tocsr()
    log("points", pts, "nnz", K.nnz)
    return dict(K=K, B=Bm, Mp=mk(MpV), Mm=mk(MpW), b=b, g=g, E0=E0, NV=NV, NS=NS, NP=NP, nc=nc, nn=nn, ns=ns, mm=mm, npz=npz, o=o, os=os, h=h, sref=sref, lev=lev, F=F, pts=pts, cells=cells)
