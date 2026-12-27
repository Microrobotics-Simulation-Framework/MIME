"""As f3.py, for turned boxes and several bodies; scalars on the room's lattice, one field a body.
u = sum_e [T_e curl(P_e + H_e grad phi_e) + (1 - T_e) share_e V_e] + prod(1 - T_e) chi v.  Points: octree of the cell, points inside bodies dropped."""
import numpy as np, scipy.sparse as sp, itertools
from f3 import J, const, coord, EPS, potential, rigid, share_S, dshare, lag2, spl2

def turn(ay, az):
    c, s = np.cos(ay), np.sin(ay); C, S = np.cos(az), np.sin(az)
    return np.array([[C, -S, 0], [S, C, 0], [0, 0, 1.]]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def tbox(X, b, third=False):      # true distance to a turned box; J, and its slope as three J (needs third derivatives)
    c, half, Q = b; y = (X - c) @ Q; q = np.abs(y) - half; on = q > 0; q = np.where(on, q, 0.); d = np.maximum(np.sqrt((q * q).sum(1)), 1e-300)
    g = q * np.sign(y) / d[:, None]; H = -g[:, :, None] * g[:, None, :]; H[:, range(3), range(3)] += on; H = H / d[:, None, None]
    G = g @ Q.T; HH = np.einsum('ai,nij,bj->nab', Q, H, Q, optimize=True); out = J(d, G, HH)
    if not third: return out, None
    t = -(np.einsum('nac,nb->nabc', HH, G) + np.einsum('nbc,na->nabc', HH, G) + np.einsum('nab,nc->nabc', HH, G)) / d[:, None, None, None]
    return out, [J(G[:, a], HH[:, a], t[:, a]) for a in range(3)]

class Fields:
    def __init__(s, L, bodies, h, mot, edge=False, org=None): s.L, s.b, s.h, s.mot, s.edge, s.org = L, bodies, h, mot, edge, org
    def width(s, X):              # least D over bodies, and signed distance to the nearest body
        A = [share_S(J(d, np.zeros((len(X), 3)), np.zeros((len(X), 3, 3))), s.h).v for k in range(3) for d in (np.maximum(X[:, k], 1e-12), np.maximum(s.L - X[:, k], 1e-12))]
        W = sum(A); sd = []
        for c, half, Q in s.b:
            q = np.abs((X - c) @ Q) - half; sd.append(np.sqrt((np.maximum(q, 0)**2).sum(1)) + np.minimum(q.max(1), 0))
        sb = [share_S(J(np.maximum(d, 1e-12), np.zeros((len(X), 3)), np.zeros((len(X), 3, 3))), s.h).v for d in sd]; D = np.full(len(X), np.inf)
        for e in range(len(sd)):
            q = 2 + W + sum(sb[k] for k in range(len(sd)) if k != e); D = np.minimum(D, 4 * s.h / (q + np.sqrt(np.maximum(q * q - 4, 0))) + np.maximum(sd[e], 0))
        return D, np.min(sd, 0)
    def at(s, X):
        N = len(X); h = s.h; nb = len(s.b); walls = []
        for k in range(3):
            x = coord(X, k); n = lambda sg: [const(N, sg if a == k else 0) for a in range(3)]
            walls += [(x, n(1.)), (s.L - x, n(-1.))]
        for b in s.b: walls.append(tbox(X, b, True))
        sh = [share_S(d, h) for d, _ in walls]; tot = const(N, 1)
        for a in sh: tot = tot + a
        chi = tot.inv(); M = const(N, 1); U = np.zeros((len(s.mot), N, 3)); G = np.zeros((len(s.mot), N, 3, 3)); Ws = []
        for e in range(nb):
            me = 6 + e; db = walls[me][0]; A0 = const(N, 0)
            for i, a in enumerate(sh):
                if i != me: A0 = A0 + a
            q = 2 + A0.v; rt = np.sqrt(np.maximum(q * q - 4, 1e-300)); tR = 1 / ((q + rt) / 2)
            inn = tR < 1 - 1e-7; g1 = np.where(inn, 2 * h / (1 - 1 / np.minimum(tR, .9999999)**2), 0); R = A0.f(2 * h * tR, g1, -g1**3 * 2 / tR**3 / (2 * h)**2)
            D = R + db; q = np.clip(D.v / h - 1, 0, 1)
            t = D.f(1 - q * q * (3 - 2 * q), -6 * q * (1 - q) / h, np.where((q > 0) & (q < 1), -(6 - 12 * q), 0) / h**2)
            m = 1. - t; M = M * m; W = np.zeros((N, 3)); dW = np.zeros((N, 3, 3)); on = np.flatnonzero(t.v > 0); mine = [(i, j) for i, (bd, j) in enumerate(s.mot) if bd == e]; org = s.b[e][0] if s.org is None else np.array(s.org)
            if len(on):
                cut = lambda j: J(j.v[on], j.g[on], j.h[on])
                t = cut(t); Rc = cut(R); eta = Rc * cut(D).inv(); H = eta * eta * (3. - 2. * eta); W[on] = t.v[:, None] * H.g
                dW[on] = H.g[:, :, None] * t.g[:, None, :] + t.v[:, None, None] * H.h
                if mine:
                    z = 2. * (eta * eta * (1. - eta)) * cut(db); nr = [const(len(on), 0) for _ in range(3)]; ia = dshare(Rc, h).inv()
                    for i, (d, n) in enumerate(walls):
                        if i == me: continue
                        f = dshare(cut(d), h) * ia
                        for k in range(3): nr[k] = nr[k] + f * cut(n[k])
                for i, j in mine:
                    A = potential(X[on], 2, j, org); V, GV = rigid(X[on], j, org); V = [J(V[:, a], GV[:, a], np.zeros((len(on), 3, 3))) for a in range(3)]; P = []
                    for a in range(3): b, c = (a + 1) % 3, (a + 2) % 3; P.append(H * A[a] - z * (nr[b] * V[c] - nr[c] * V[b]))
                    dP = np.stack([p.g for p in P], 1); hP = np.stack([p.h for p in P], 1)
                    u = np.einsum('acd,ndc->na', EPS, dP); gu = np.einsum('acd,ndcb->nab', EPS, hP)
                    U[i][on] = t.v[:, None] * u; G[i][on] = u[:, :, None] * t.g[:, None, :] + t.v[:, None, None] * gu
            if s.edge: fac = 1. - m; fac = fac * chi * chi; s.fac = fac
            ms = m * sh[me] * chi
            for i, j in mine:
                V, GV = rigid(X, j, org); U[i] += ms.v[:, None] * V; G[i] += V[:, :, None] * ms.g[:, None, :] + ms.v[:, None, None] * GV
            Ws.append((W, dW))
        w = M * chi
        return w.v, w.g, Ws, U, G, M.v

def points(F, lo, h, n, smin):
    gx, gw = np.polynomial.legendre.leggauss(n); gx = (gx + 1) / 2; gw = gw / 2
    P = np.stack(np.meshgrid(gx, gx, gx, indexing='ij'), -1).reshape(-1, 3); w = np.einsum('i,j,k->ijk', gw, gw, gw).ravel()
    a = np.maximum(lo, 0); s = np.minimum(lo + h, F.L) - a; X, WT = [], []; K8 = np.array(list(itertools.product((0, 1), repeat=3)), float)     # the cell cut to the room
    if (s < 1e-12).any(): return np.zeros((0, 3)), np.zeros(0)
    box = a[None]
    while len(box):
        D, sd = F.width(box + s / 2); r = np.linalg.norm(s) / 2; M = s.max(); keep = sd > -r; box, D, sd = box[keep], D[keep], sd[keep]     # drops boxes all inside a body
        split = ((sd < r) & (M > smin * 1.01)) | ((M > D) & (M > smin * 1.01)) | (M > .51 * h)
        g = box[~split]
        if len(g): X.append((g[:, None] + s * P).reshape(-1, 3)); WT.append(np.tile(w * s.prod(), len(g)))
        s = s / 2; box = (box[split][:, None] + s * K8).reshape(-1, 3)
    if not X: return np.zeros((0, 3)), np.zeros(0)
    X = np.concatenate(X); WT = np.concatenate(WT); fl = F.width(X)[1] > 0; return X[fl], WT[fl]

def assemble(L, bodies, lev=1, off=(.37, .21, .13), mot=((0, 2), (0, 0), (0, 4)), n=3, H=1., smin=.05, log=print, room=None, edge=False, org=None):
    h = H / 2**lev; bodies = [(np.array(c, float), np.array(z, float) / 2, turn(*a)) for c, z, a in bodies]; F = Fields(L, bodies, h, mot, edge, org); nb = len(bodies) + 3 * edge     # edge: curl(T W^2 Phi), Phi three splines
    o = np.array(off, float) - H * np.ceil(np.array(off) / H); nc = np.ceil((L - o) / H - 1e-12).astype(int) * 2**lev
    nn = 2 * nc + 1; NV = int(np.prod(nn)) * 3; mm = nc + 2; NS = int(np.prod(mm)); npz = nc + 1; NP = int(np.prod(npz)); Mo = len(mot); NT = NV + nb * NS
    K = sp.csr_matrix((NT, NT)); Bm = sp.csr_matrix((NP, NT)); MpI, MpJ, MpV, MpW = [], [], [], []; b = np.zeros((NT, Mo)); g = np.zeros((NP, Mo)); E0 = np.zeros((Mo, Mo))
    buf = [[], [], []]; bb = [[], [], []]; cnt = 0; pts = 0; shares = []
    def flush():
        nonlocal K, Bm, cnt
        if buf[0]:
            K = K + sp.coo_matrix((np.concatenate(buf[2]), (np.concatenate(buf[0]), np.concatenate(buf[1]))), (NT, NT)).tocsr()
            Bm = Bm + sp.coo_matrix((np.concatenate(bb[2]), (np.concatenate(bb[0]), np.concatenate(bb[1]))), (NP, NT)).tocsr()
        for z in buf + bb: z.clear()
        cnt = 0
    for cell in itertools.product(*[range(v) for v in nc]):
        X, wt = points(F, o + h * np.array(cell), h, n, smin); ok = ((X > 0) & (X < L)).all(1); X, wt = X[ok], wt[ok]
        if len(X) == 0: continue
        pts += len(X); w, dw, Ws, U, GU, m = F.at(X); xi = (X - o) / h - np.array(cell); N, dN = zip(*[lag2(xi[:, k]) for k in range(3)])
        f = np.einsum('ni,nj,nk->nijk', *N).reshape(len(X), 27)
        df = np.stack([np.einsum('ni,nj,nk->nijk', *[(dN if a == k else N)[k] for k in range(3)]).reshape(len(X), 27) for a in range(3)], 2) / h
        gf = w[:, None, None] * df + f[:, :, None] * dw[:, None, :]; shares.append(((m > 0) @ wt) / h**3)
        nd = np.stack(np.meshgrid(*[2 * cell[k] + np.arange(3) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
        dv = (((nd[:, 0] * nn[1] + nd[:, 1]) * nn[2] + nd[:, 2])[:, None] * 3 + np.arange(3)).ravel(); Q = np.einsum('nia,njb->iajb', gf * wt[:, None, None], gf, optimize=True)
        Kv = np.einsum('iajb->ibja', Q).copy(); tr = np.einsum('iaja->ij', Q)
        for a in range(3): Kv[:, a, :, a] += tr
        Kv = Kv.reshape(81, 81); S = GU + GU.transpose(0, 1, 3, 2); dU = np.einsum('jnaa->jn', GU)
        hat = np.einsum('ni,nj,nk->nijk', *[np.stack([1 - xi[:, k], xi[:, k]], 1) for k in range(3)]).reshape(len(X), 8)
        cd = np.stack(np.meshgrid(*[cell[k] + np.arange(2) for k in range(3)], indexing='ij'), -1).reshape(-1, 3); rid = (cd[:, 0] * npz[1] + cd[:, 1]) * npz[2] + cd[:, 2]; hw = hat * wt[:, None]
        E0 += .5 * np.einsum('inab,jnab,n->ij', S, S, wt); np.add.at(b, dv, -np.einsum('nia,jnca,n->icj', gf, S, wt, optimize=True).reshape(81, Mo)); np.add.at(g, rid, -hw.T @ dU.T)
        MpI.append(np.repeat(rid, 8)); MpJ.append(np.tile(rid, 8)); MpV.append((hw.T @ hat).ravel()); MpW.append((hw.T @ (hat * (m > 0)[:, None])).ravel())
        ids = dv; Ke = Kv; Be = np.einsum('nr,nia->ria', hw, gf).reshape(8, 81); act = [(e, np.flatnonzero(np.abs(W).sum(1) > 0)) for e, (W, _) in enumerate(Ws)]; act = [(e, on) for e, on in act if len(on)]; ne = len(Ws)
        if act:
            s1 = [spl2(xi[:, k]) for k in range(3)]; tp = lambda q: np.einsum('ni,nj,nk->nijk', *[s1[k][q[k]] for k in range(3)]).reshape(len(X), 27) / h**sum(q)
            d1 = np.stack([tp([int(a == k) for k in range(3)]) for a in range(3)], 2); d2 = np.empty((len(X), 27, 3, 3)); SS, sid = [], []
            for a in range(3):
                for e in range(a, 3): d2[:, :, a, e] = d2[:, :, e, a] = tp([(a == k) + (e == k) for k in range(3)])
            sd = np.stack(np.meshgrid(*[cell[k] + np.arange(3) for k in range(3)], indexing='ij'), -1).reshape(-1, 3); sd = (sd[:, 0] * mm[1] + sd[:, 1]) * mm[2] + sd[:, 2]
            for e, on in act:
                W, dW = Ws[e]; x = np.einsum('acd,ncb,nid->niab', EPS, dW, d1, optimize=True) + np.einsum('acd,nc,nidb->niab', EPS, W, d2, optimize=True); SS.append(x); sid.append(NV + e * NS + sd)
            if edge and (F.fac.v > 0).any():
                fa = F.fac; v0 = tp([0, 0, 0]); H = fa.h[:, None] * v0[:, :, None, None] + fa.g[:, None, :, None] * d1[:, :, None, :] + fa.g[:, None, None, :] * d1[:, :, :, None] + fa.v[:, None, None, None] * d2
                for c in range(3): SS.append(np.einsum('ab,nibk->niak', EPS[:, :, c], H, optimize=True)); sid.append(NV + (ne + c) * NS + sd)
            gs = np.concatenate(SS, 1); sid = np.concatenate(sid); Ss = gs + gs.transpose(0, 1, 3, 2); k = len(sid)
            R = (Ss * np.sqrt(wt / 2)[:, None, None, None]).transpose(1, 0, 2, 3).reshape(k, -1); Kss = R @ R.T; Kvs = np.einsum('nia,njca,n->icj', gf, Ss, wt, optimize=True).reshape(81, k)
            np.add.at(b, sid, -np.einsum('niab,jnab,n->ij', Ss, S, wt, optimize=True) / 2); ids = np.concatenate([dv, sid]); Ke = np.block([[Kv, Kvs], [Kvs.T, Kss]]); Be = np.hstack([Be, hw.T @ np.einsum('niaa->ni', gs)])
        q = len(ids); buf[0].append(np.repeat(ids, q)); buf[1].append(np.tile(ids, q)); buf[2].append(Ke.ravel()); bb[0].append(np.repeat(rid, q)); bb[1].append(np.tile(ids, 8)); bb[2].append(Be.ravel()); cnt += q * q
        if cnt > 1.5e7: flush()
    flush(); mk = lambda V: sp.coo_matrix((np.concatenate(V), (np.concatenate(MpI), np.concatenate(MpJ))), (NP, NP)).tocsr(); log("points", pts, "nnz", K.nnz)
    shares = np.array(shares); return dict(K=K, B=Bm, Mp=mk(MpV), Mm=mk(MpW), b=b, g=g, E0=E0, NV=NV, NS=NS, nb=nb, NP=NP, nc=nc, nn=nn, ns=nc, mm=mm, npz=npz, o=o, os=o, h=h, sref=0, lev=lev, F=F, pts=pts, slv=float(shares[shares > 1e-14].min()) if (shares > 1e-14).any() else 0.)

if __name__ == "__main__":       # check: fields against differences, no slip, no divergence of the lift parts
    rng = np.random.default_rng(1); B = [((1., 1., .5), (.5, .5, .25), (.3, .2)), ((1.1, 1., .85), (.5, .4, .25), (-.1, 0))]
    F = Fields(2., [(np.array(c), np.array(z) / 2, turn(*a)) for c, z, a in B], .25, ((0, 2), (0, 4), (1, 0))); X = rng.random((60000, 3)) * 2; X = X[F.width(X)[1] > 1e-3]; e = 1e-6
    w, dw, Ws, U, G, m = F.at(X); print("points", len(X), "both films", ((np.abs(Ws[0][0]).sum(1) > 0) & (np.abs(Ws[1][0]).sum(1) > 0)).sum())
    for k in range(3):
        d = np.zeros(3); d[k] = e; p, q = F.at(X + d), F.at(X - d); qt = lambda a: [float(v) for v in np.quantile(np.abs(a), (.5, .99, .999))]
        print(k, "dw", qt((p[0] - q[0]) / 2 / e - dw[:, k]), "dU", qt((p[3] - q[3]) / 2 / e - G[..., k]), "dW", qt((p[2][1][0] - q[2][1][0]) / 2 / e - Ws[1][1][..., k]))
    for i, (e, j) in enumerate(F.mot):
        c, half, Q = F.b[e]; Y = rng.random((3000, 3)) * 2 - 1; k = rng.integers(0, 3, 3000); Y[np.arange(3000), k] = np.sign(Y[np.arange(3000), k]); P = c + (Y * half * (1 + 1e-9)) @ Q.T
        f = F.width(P)[1] > -1e-7; u = F.at(P)[3][i]; print("slip on own body", np.abs(u - rigid(P, j, c)[0])[f].max(), end="; ")
        c, half, Q = F.b[1 - e]; P = c + (Y * half * (1 + 1e-9)) @ Q.T; f = F.width(P)[1] > -1e-7; print("on the other", np.abs(F.at(P)[3][i])[f].max(), end="; "); P = X[:3000].copy(); P[:, 2] = 1e-9; print("on the floor", np.abs(F.at(P)[3][i]).max(), "net", )
