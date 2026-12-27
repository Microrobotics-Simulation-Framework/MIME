"""Two-sided enclosure of a plane flow on a fitted mesh. Above: true flows (4th-degree pieces, volume exact). Below: stresses in exact balance (cubic pieces, joined by edge speeds).
Mesh from mref.mesh; everything else is own code. Energy density as in the scene description:
 mu D:D + k/2 |v|^2 + lam/2 (div v - rate)^2 + a rho/2 |v-w|^2 - f.v"""
import math, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
import mscene as ms, mref
def gl(n): x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2
def tq(n): x, w = gl(n); s, t = np.repeat(x, n), np.tile(x, n); return np.stack([1-s, s*(1-t), s*t], 1), np.repeat(w, n)*np.tile(w, n)*s*2
def force(l, X): return np.array(l['f0'])+(X-np.array(l['c']))@np.array(l['A']).T
def lin(K, b, tol=1e-13):
    """symmetric system with possible (consistent) dependent rows: scaled, shifted by 1e-11, refined"""
    try: import pypardiso
    except ImportError: pypardiso = None
    A, B = K; n = A.shape[0]; m = B.shape[0]; d = 1/np.sqrt(np.maximum(A.diagonal(), 1e-300)); A = sp.diags(d)@A@sp.diags(d); B = B@sp.diags(d); t = 1/np.sqrt(np.maximum(np.asarray(B.multiply(B).sum(1)).ravel(), 1e-300)); B = sp.diags(t)@B
    M0 = sp.bmat([[A, B.T], [B, None]], format='csr') if m else A.tocsr(); S = (sp.bmat([[A+1e-13*sp.eye(n), B.T], [B, -1e-10*sp.eye(m)]], format='csr') if m else (A+1e-13*sp.eye(n)).tocsr()); r = np.r_[d, t][:, None]*b
    if pypardiso: ps = pypardiso.PyPardisoSolver(mtype=11); ps.factorize(S); f = lambda y: np.asarray(ps.solve(S, np.asfortranarray(y))).reshape(y.shape)
    else: lu = sla.splu(S.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=1e-3, options=dict(SymmetricMode=True)); f = lu.solve
    z = f(r)
    for _ in range(6): z = z+f(r-M0@z)
    res = abs(r-M0@z).max()/max(abs(r).max(), 1e-300)
    if pypardiso: ps.free_memory(everything=True)
    return np.r_[d, t][:, None]*z, res
class Enc:
    """columns: loads one by one | 'last' (rates, given speeds, drive, old flow) | unit pushes of the bodies whose speed is given.
    mu: optional function of points -> viscosity factor (n not 1); nq points a direction"""
    def __init__(s, sc, q=1., old=None, nq=6, units=True, factor=None, mesh=None, plant=None):
        s.sc, s.old, s.plant = sc, old, plant or {}; s.P, s.T, s.tag = mesh or mref.mesh(sc, q); T = s.T; e = s.P[T]
        A2 = (e[:, 1, 0]-e[:, 0, 0])*(e[:, 2, 1]-e[:, 0, 1])-(e[:, 2, 0]-e[:, 0, 0])*(e[:, 1, 1]-e[:, 0, 1]); f = A2 < 0; T[f] = T[f][:, [0, 2, 1]]; s.e = e = s.P[T]; s.A = abs(A2)/2; s.nt = len(T)
        s.mats = [sc['fluid']]+[b['mat'] for b in sc['bodies']]; s.giv = [None]+list(sc['given']); nb = len(sc['bodies'])
        s.rig = np.array([m['mu'] is None for m in s.mats]); s.told = np.array([g is not None for g in s.giv]); v = lambda g: np.array([g(m) for m in s.mats], float)[s.tag]
        s.mu = v(lambda m: m['mu'] or 1.); s.lam = v(lambda m: np.inf if m['lam'] is None else m['lam']); s.rate = v(lambda m: m['rate']); s.ar = v(lambda m: sc['a']*m['rho']); s.kap = v(lambda m: m['k'])+s.ar; s.soft = ~s.rig[s.tag]
        s.L, s.WQ = tq(nq); s.xq = np.einsum('qa,tad->tqd', s.L, e); s.wq = s.A[:, None]*s.WQ; s.fac = np.ones_like(s.wq) if factor is None else factor
        E = np.sort(np.concatenate([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]]), 1); s.E, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True); s.TE = inv.reshape(3, -1).T
        R = np.array(sc['room']); s.side = np.full(len(s.E), -1); bd = np.flatnonzero(cnt == 1); mid = s.P[s.E[bd]].mean(1)
        for i, (a, b) in enumerate(zip(R, np.roll(R, -1, 0))): t = b-a; l = np.hypot(*t); t = t/l; y = mid-a; s.side[bd[(abs(y[:, 0]*t[1]-y[:, 1]*t[0]) < 1e-8) & (y@t > 0) & (y@t < l)]] = i
        assert (s.side[bd] >= 0).all(); s.wallE = np.zeros(len(s.E), bool); s.wallE[bd] = ~np.isin(s.side[bd], sc['open']); s.erig = np.zeros(len(s.E), int)
        for k in np.flatnonzero(s.rig): s.erig[np.unique(s.TE[s.tag == k])] = k
        s.cen = [None]+[ms.cen(np.array(b['poly'])) for b in sc['bodies']]; L = sc['loads']; m = s.m = len(L); s.units = [(k, a) for k in range(1, nb+1) if s.told[k] for a in range(3)] if units else []; s.nc = m+1+len(s.units)
        s.free = [k for k in range(1, nb+1) if s.rig[k] and not s.told[k]]; s.V = np.zeros((nb+1, 3, s.nc))                                # speeds told, a column each
        for k in range(1, nb+1):
            if s.told[k]: s.V[k, :, m] = s.giv[k]
        for j, (k, a) in enumerate(s.units): s.V[k, a, m+1+j] = 1.
        s.w = np.zeros((*s.wq.shape, 2)) if old is None or not sc['a'] else old(s.xq.reshape(-1, 2)).reshape(*s.wq.shape, 2)
        s.fq = np.zeros((s.nt, s.wq.shape[1], 2, s.nc))
        for j, l in enumerate(L):
            if 'side' not in l: t = s.tag == l['body']+1; s.fq[t, ..., j] += force(l, s.xq[t])
        for l in sc['drive']:
            if 'side' not in l: t = s.tag == l['body']+1; s.fq[t, ..., m] += force(l, s.xq[t])
        s.press = [(j, l) for j, l in enumerate(L) if 'side' in l]+[(m, l) for l in sc['drive'] if 'side' in l]
        on = np.zeros(s.nc); on[m] = 1; s.on = on                                                    # rates and w act in the last column only
        s.rho_f = s.fq+(s.ar[:, None, None]*s.w)[..., None]*on; s.cw = float((s.wq*s.ar[:, None]*(s.w**2).sum(2))[s.soft].sum())/2     # what pushes; constant of the old flow
        s.rigid_terms()
    def rig_at(s, X, k): y = X-s.cen[k]; H = np.zeros((*X.shape, 3)); H[..., 0, 0] = 1; H[..., 1, 1] = 1; H[..., 0, 2] = -y[..., 1]; H[..., 1, 2] = y[..., 0]; return H
    def rigid_terms(s):
        s.RM, s.RF, s.Rc = {}, {}, 0.
        for k in s.free:
            t = s.tag == k; H = s.rig_at(s.xq[t], k); w = s.wq[t]; s.RM[k] = np.einsum('tq,tqda,tqdb->ab', w*s.ar[t][:, None], H, H); s.RF[k] = np.einsum('tq,tqda,tqdc->ac', w, H, s.rho_f[t]); s.Rc += float((w*s.ar[t][:, None]*(s.w[t]**2).sum(2)).sum())/2
    # ------------------------------------------------------------ above
    def above(s, keep=False):
        n = 4; I = [(i, j) for i in range(n+1) for j in range(n+1-i)]; Nd = np.array([(n-i-j, i, j) for i, j in I])/n; mono = lambda l: np.stack([l[:, 1]**i*l[:, 2]**j for i, j in I], 1); Ci = np.linalg.inv(mono(Nd)); s.pI, s.pC = I, Ci
        d1 = np.stack([i*s.L[:, 1]**max(i-1, 0)*s.L[:, 2]**j for i, j in I], 1)@Ci; d2 = np.stack([j*s.L[:, 1]**i*s.L[:, 2]**max(j-1, 0) for i, j in I], 1)@Ci; N = mono(s.L)@Ci
        nV, nE, T = len(s.P), len(s.E), s.T; D = np.zeros((s.nt, 15), int); c = nV+3*nE
        for a, l in enumerate(Nd):
            z = np.flatnonzero(l < 1e-9)
            if len(z) == 2: D[:, a] = T[:, np.argmax(l)]
            elif len(z) == 1: g = z[0]; p = (g+1) % 3; r = int(round(l[p]*n)); fw = T[:, p] < T[:, (g+2) % 3]; D[:, a] = nV+3*s.TE[:, g]+np.where(fw, r-1, 3-r)       # r quarters of weight on the lower corner
            else: D[:, a] = c+3*np.arange(s.nt)+int(np.argmax(l))
        nd = c+3*s.nt; xy = np.zeros((nd, 2)); xy[D] = np.einsum('ab,tbd->tad', Nd, s.e); s.D = D; e = s.e; J = np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 2); s.Ji = Ji = np.linalg.inv(J); G = np.einsum('dqa,tdx->tqax', np.stack([d1, d2]), Ji)
        fix = np.zeros(nd, bool); own = np.zeros(nd, int)
        for g in range(3): t = s.wallE[s.TE[:, g]]; fix[D[np.ix_(t, np.flatnonzero(Nd[:, g] < 1e-9))]] = True
        for k in np.flatnonzero(s.rig): own[np.unique(D[s.tag == k])] = k
        fr = np.flatnonzero(~fix & (own == 0)); nf = len(fr); Z = [sp.csr_matrix((np.ones(2*nf), (np.r_[fr, fr+nd], np.arange(2*nf))), (2*nd, 2*nf))]; U0 = np.zeros((2*nd, s.nc))
        for k in np.flatnonzero(s.rig):
            i = np.flatnonzero(own == k); H = np.zeros((2*nd, 3)); h = s.rig_at(xy[i], k); H[i] = h[:, 0]; H[i+nd] = h[:, 1]
            if s.told[k]: U0 += H@s.V[k]
            else: Z.append(sp.csr_matrix(H))
        Z = sp.hstack(Z).tocsr(); t = np.flatnonzero(s.soft); W = s.wq[t]; g = G[t]; mu = s.mu[t][:, None]*s.fac[t]; lam = np.where(np.isfinite(s.lam[t]), s.lam[t], 0.); x, y = g[..., 0], g[..., 1]; op = lambda w, a, b: np.einsum('tq,tqa,tqb->tab', w, a, b, optimize=True)
        M = np.einsum('tq,qa,qb->tab', W*s.kap[t][:, None], N, N, optimize=True); l_ = lam[:, None]*W; m_ = mu*W; xx, yy = op(m_, x, x), op(m_, y, y); K = [2*xx+yy+M+op(l_, x, x), op(m_, y, x)+op(l_, x, y), 2*yy+xx+M+op(l_, y, y)]
        r_, c_ = np.repeat(D[t], 15, 1).ravel(), np.tile(D[t], (1, 15)).ravel(); A = sp.csr_matrix((np.concatenate([K[0].ravel(), K[1].ravel(), K[1].transpose(0, 2, 1).ravel(), K[2].ravel()]), (np.r_[r_, r_, r_+nd, r_+nd], np.r_[c_, c_+nd, c_, c_+nd])), (2*nd,)*2)
        F = np.zeros((2*nd, s.nc)); on = s.on
        for d in (0, 1): np.add.at(F, D[t]+d*nd, np.einsum('tq,qa,tqc->tac', W, N, s.rho_f[t][:, :, d])+np.einsum('tq,tqa->ta', l_*s.rate[t][:, None], g[..., d])[..., None]*on)
        x1, w1 = gl(5)
        for j, l in s.press:
            for tt, gg in zip(*np.nonzero(s.side[s.TE] == l['side'])):
                p, r = (gg+1) % 3, (gg+2) % 3; lb = np.zeros((5, 3)); lb[:, p] = 1-x1; lb[:, r] = x1; dd = s.e[tt, r]-s.e[tt, p]; nn = np.array([-dd[1], dd[0]])       # inward normal x length
                b = (mono(lb)@Ci).T@w1
                for d in (0, 1): np.add.at(F[:, j], D[tt]+d*nd, l['p']*nn[d]*b)
        # exact volume where kept: test with all cubics of the piece
        kv = np.flatnonzero(~np.isfinite(s.lam[t])); I3 = [(i, j) for i in range(4) for j in range(4-i)]; Q = np.stack([s.L[:, 1]**i*s.L[:, 2]**j for i, j in I3], 1); Q = np.linalg.solve(np.linalg.cholesky((Q*s.WQ[:, None]).T@Q), Q.T).T
        bx, by = (np.einsum('tq,qi,tqa->tia', W[kv]/s.A[t][kv][:, None]**.5, Q, z_[kv], optimize=True) for z_ in (x, y)); ri = np.repeat(np.arange(len(kv)*10), 15); dk = np.repeat(D[t][kv], 10, 0).ravel(); B = sp.csr_matrix((np.r_[bx.ravel(), by.ravel()], (np.r_[ri, ri], np.r_[dk, dk+nd])), (10*len(kv), 2*nd)); br = np.einsum('tq,qi->ti', W[kv]/s.A[t][kv][:, None]**.5*s.rate[t][kv][:, None], Q).ravel()
        Az = (Z.T@A@Z).tolil() if s.free and s.sc['a'] else Z.T@A@Z; b1 = Z.T@(F-A@U0); o = 2*nf
        for k in s.free:
            b1[o:o+3] += s.RF[k]
            if s.sc['a']: Az[o:o+3, o:o+3] += s.RM[k]
            o += 3
        Az = sp.csr_matrix(Az); X, s.res_a = lin((Az, (B@Z).tocsr()), np.r_[b1, br[:, None]*on-B@U0]); U = Z@X[:Az.shape[0]]+U0; s.U, s.nd, s.dof_a = U, nd, len(X); s.divres = abs(B@U-br[:, None]*on).max()
        # energies, every column its own; for loads the bilinear form
        AU = A@U; H = .5*U.T@AU-.5*(F.T@U+U.T@F); cst = s.cw+s.Rc+.5*float((l_*s.rate[t][:, None]**2).sum()); o = 2*nf
        for k in s.free: V = X[o:o+3]; o += 3; H += .5*V.T@s.RM[k]@V-.5*(s.RF[k].T@V+V.T@s.RF[k])
        H[s.m, s.m] += cst; s.Eup = H; s.AU, s.Fv = AU, F
        # force on told bodies in the last column: test with the unit pushes
        s.F = np.array([U[:, s.m+1+j]@(AU[:, s.m]-F[:, s.m]) for j in range(len(s.units))]) if s.units else np.zeros(0); s.Fu = U[:, s.m+1:].T@AU[:, s.m+1:]; return H
    def flow(s, X, cols=slice(None)):
        """speeds of the upper solution at points"""
        from scipy.spatial import cKDTree
        X = np.asarray(X, float); K = cKDTree(s.e.mean(1)); o = np.zeros((s.nc, len(X), 2)); todo = np.arange(len(X)); U = s.U.reshape(2, s.nd, -1)
        for k in (10, 60, 600, 4000):
            k = min(k, s.nt); nx = []
            for i in range(0, len(todo), 100000//k+1):
                q = todo[i:i+100000//k+1]; I = K.query(X[q], k)[1].reshape(len(q), -1); l = np.einsum('nkda,nka->nkd', s.Ji[I], X[q][:, None]-s.e[I][:, :, 0]); l = np.concatenate([1-l.sum(2, keepdims=True), l], 2); b = l.min(2); j = b.argmax(1); r = np.arange(len(q)); ok = (b[r, j] > -1e-9) | (k == min(4000, s.nt)); t = I[r, j][ok]; z = l[r, j][ok]; M = np.stack([z[:, 1]**a*z[:, 2]**c for a, c in s.pI], 1)@s.pC; o[:, q[ok]] = np.einsum('dnaj,na->jnd', U[:, s.D[t]], M); nx.append(q[~ok])
            todo = np.concatenate(nx) if nx else todo[:0]
            if not len(todo): break
        return o
    # ------------------------------------------------------------ below
    def below(s):
        """per piece: stress = particular + basis; edge speeds (cubic) and one pressure a piece are the unknowns of the joined system"""
        t0 = np.flatnonzero(s.soft); nE = len(s.E); m, nc = s.m, s.nc; x1, w1 = gl(6); Leg = np.stack([np.polynomial.legendre.Legendre.basis(i)(2*x1-1)*math.sqrt(2*i+1) for i in range(4)], 1); on = s.on
        # edge unknowns: 8 an edge
        idx = np.full((nE, 8), -1); ed = (~s.wallE) & (s.erig == 0); ed[:] &= np.isin(np.arange(nE), s.TE[t0]); idx[ed] = np.arange(8*ed.sum()).reshape(-1, 8); ne = 8*ed.sum(); rid = {k: ne+3*i for i, k in enumerate(s.free)}; N = ne+3*len(s.free)
        Kr, Kc, Kv, rhs = [], [], [], np.zeros((N, nc)); Br, Bc, Bv = [], [], []; prhs = np.zeros((s.nt, nc)); cst = np.zeros((nc, nc)); s.loc = []; J_ = np.zeros((nc, nc))
        kinds = np.where(s.kap > 0, 1, 0)
        for kind in (0, 1):
            t = t0[kinds[t0] == kind]
            for i0 in range(0, len(t), 1500):
                tt = t[i0:i0+1500]
                if len(tt): s._loc(tt, kind, x1, w1, Leg, idx, rid, Kr, Kc, Kv, rhs, Br, Bc, Bv, prhs, cst)
        for j, l in s.press:
            for g in np.flatnonzero(s.side == l['side']):
                tt, gg = [z[0] for z in np.nonzero(s.TE == g)]; p, r = (gg+1) % 3, (gg+2) % 3; dd = s.e[tt, r]-s.e[tt, p]; nn = np.array([-dd[1], dd[0]]); rhs[idx[g, [0, 4]], j] += l['p']*nn
        for k in s.free: i = rid[k]; rhs[i:i+3] += s.RF[k]; a, b = np.meshgrid(range(i, i+3), range(i, i+3), indexing='ij'); Kr.append(a.ravel()); Kc.append(b.ravel()); Kv.append(s.RM[k].ravel())
        K = sp.csr_matrix((np.concatenate(Kv), (np.concatenate(Kr), np.concatenate(Kc))), (N, N)); B = sp.csr_matrix((np.concatenate(Bv), (np.concatenate(Br), np.concatenate(Bc))), (s.nt, N)) if Bv else sp.csr_matrix((s.nt, N)); kp = np.flatnonzero(np.asarray(abs(B).sum(1)).ravel() > 0); K = (K+K.T)/2
        z, s.res_b = lin((K, B[kp]), np.r_[rhs, prhs[kp]]); u = z[:N]; p = np.zeros((s.nt, nc)); p[kp] = z[N:]; s.dof_b = len(z); s.pr = p
        H = .5*u.T@(K@u)-.5*(rhs.T@u+u.T@rhs)+cst; H[m, m] += s.cw+s.Rc; s.Elo_red = H                         # the joined system's own value
        s.direct(u, p, x1, w1, Leg, idx, rid); return s.Elo
    def _basis(s, tt, kind):
        """stress basis at the inner points and at edge points: (xx, yy, xy) and divergence. First function: the unit tensor"""
        c = s.e[tt].mean(1); h = np.sqrt(s.A[tt])
        if kind == 0:
            ab = [(a, d-a) for d in range(2, 6) for a in range(d+1)]
            def at(X):
                x, y = np.moveaxis((X-c[:, None])/h[:, None, None], 2, 0); pw = lambda z, n: z**n if n >= 0 else 0*z; f = [np.stack([b*(b-1)*pw(x, a)*pw(y, b-2), a*(a-1)*pw(x, a-2)*pw(y, b), -a*b*pw(x, a-1)*pw(y, b-1)], -1) for a, b in ab]; o = np.stack(f, 2)/2.
                p, q = o[:, :, 2].copy(), o[:, :, 0].copy(); o[:, :, 0] = p+q; o[:, :, 2] = p-q; return o, None
            return at, 18
        ab = [(a, d-a) for d in range(4) for a in range(d+1)]
        def at(X):
            x, y = np.moveaxis((X-c[:, None])/h[:, None, None], 2, 0); pw = lambda z, n: z**n if n >= 0 else 0*z; o = np.zeros((*x.shape, 30, 3)); d = np.zeros((*x.shape, 30, 2)); i = 0
            for a, b in ab:
                f = pw(x, a)*pw(y, b); fx = a*pw(x, a-1)*pw(y, b)/h[:, None]; fy = b*pw(x, a)*pw(y, b-1)/h[:, None]
                for r in range(3):
                    if r == 0: o[:, :, i, 0] = f; o[:, :, i, 1] = f; d[:, :, i, 0] = fx; d[:, :, i, 1] = fy
                    elif r == 1: o[:, :, i, 0] = f; o[:, :, i, 1] = -f; d[:, :, i, 0] = fx; d[:, :, i, 1] = -fy
                    else: o[:, :, i, 2] = f; d[:, :, i, 0] = fy; d[:, :, i, 1] = fx
                    i += 1
            return o, d
        return at, 30
    def comp(s, tt, a):
        """a: (t, q, n, 3) stresses -> strain-like quantity C a, so that phi* = 1/2 a.C a (+ linear part)"""
        mu = (s.mu[tt][:, None]*s.fac[tt])[:, :, None]; il = np.isfinite(s.lam[tt]); dv = (a[..., 0]-a[..., 1])/2; sm = (a[..., 0]+a[..., 1])/2; g = np.where(il, 1., 0.)[:, None, None]/(mu+np.where(il, s.lam[tt], 0.)[:, None, None])
        return dv/mu, sm*g, a[..., 2]/mu                                                             # phi* = 1/2 (dv^2 + xy^2)/mu + sm^2 g/2     [|dev|^2/(4 mu) with |dev|^2 = 2 dv^2 + 2 xy^2]
    def part(s, tt, kind):
        """particular stress at rest: divergence -f for f linear; coefficients from three corners"""
        c = s.e[tt].mean(1); X = s.e[tt]; f = np.zeros((len(tt), 3, 2, s.nc))
        if kind == 0:
            for j, l in list(enumerate(s.sc['loads']))+[(s.m, l) for l in s.sc['drive']]:
                if 'side' not in l: q = s.tag[tt] == l['body']+1; f[q, :, :, j] += force(l, X[q])
        Y = X-c[:, None]; M = np.concatenate([np.ones((len(tt), 3, 1)), Y], 2); C = np.linalg.solve(M, f.reshape(len(tt), 3, -1)).reshape(len(tt), 3, 2, s.nc)
        if s.plant.get('load'): C = C*(1+s.plant['load'])
        def at(Z):
            x, y = np.moveaxis(Z-c[:, None], 2, 0); x, y = x[..., None], y[..., None]; g = lambda i, d: C[:, None, i, d]
            return np.stack([-(g(0, 0)*x+g(1, 0)*x*x/2+g(2, 0)*x*y), -(g(0, 1)*y+g(1, 1)*x*y+g(2, 1)*y*y/2), 0*x*g(0, 0)], -1)      # (t, q, col, 3)
        return at
    def edges(s, tt, gg, x1):
        """points on side gg in the direction of the edge's own order; outward normal x length"""
        p, r = (gg+1) % 3, (gg+2) % 3; a, b = s.e[tt, p], s.e[tt, r]; d = b-a; n = np.stack([d[:, 1], -d[:, 0]], 1); fw = s.T[tt, p] < s.T[tt, r]; lo = np.where(fw[:, None], a, b); hi = a+b-lo; return lo[:, None]+x1[None, :, None]*(hi-lo)[:, None], n
    def _loc(s, tt, kind, x1, w1, Leg, idx, rid, Kr, Kc, Kv, rhs, Br, Bc, Bv, prhs, cst):
        at, nb = s._basis(tt, kind); pa = s.part(tt, kind); nc = s.nc; W = s.wq[tt]; S, dS = at(s.xq[tt]); Sp = pa(s.xq[tt]); on = s.on; il = np.isfinite(s.lam[tt])
        n0 = np.sqrt(np.einsum('tq,tqnc->tn', W, S**2)); S = S/n0[:, None, :, None]; dS = dS/n0[:, None, :, None] if kind else None
        a, b, c = s.comp(tt, S); dv, sm, xy = (S[..., 0]-S[..., 1])/2, (S[..., 0]+S[..., 1])/2, S[..., 2]; M = sum(np.einsum('tq,tqn,tqm->tnm', W, u, v, optimize=True) for u, v in ((a, dv), (b, sm), (c, xy)))
        A, B_, C = s.comp(tt, Sp); pd, ps, pxy = (Sp[..., 0]-Sp[..., 1])/2, (Sp[..., 0]+Sp[..., 1])/2, Sp[..., 2]; mp = sum(np.einsum('tq,tqn,tqj->tnj', W, u, v, optimize=True) for u, v in ((dv, A), (sm, B_), (xy, C))); ep = sum(np.einsum('tq,tqi,tqj->ij', W, u, v, optimize=True) for u, v in ((pd, A), (ps, B_), (pxy, C)))/2
        mu = s.mu[tt][:, None]*s.fac[tt]; lam = np.where(il, s.lam[tt], 0.)[:, None]; r = s.rate[tt][:, None]; ln = np.where(il[:, None], lam*r/(mu+lam), r)        # linear part of phi*: ln * sm ; constant
        c0 = np.where(il[:, None], lam**2*r**2/(2*(mu+lam))-lam*r**2/2, -mu*r**2/2); mp += np.einsum('tq,tqn->tn', W*ln, sm)[..., None]*on; y = np.einsum('tq,tqj->j', W*ln, ps); ep += .5*(np.outer(y, on)+np.outer(on, y)); ep[s.m, s.m] += (W*c0).sum()
        if kind: k = s.kap[tt][:, None]; M += np.einsum('tq,tqnd,tqmd->tnm', W/k, dS, dS, optimize=True); g = s.rho_f[tt]; mp += np.einsum('tq,tqnd,tqdj->tnj', W/k, dS, g, optimize=True); ep += np.einsum('tq,tqdi,tqdj->ij', W/k, g, g, optimize=True)/2
        # sides
        Bu = np.zeros((len(tt), nb, 24)); Tp = np.zeros((len(tt), 24, nc)); I = np.zeros((len(tt), 24), int)
        for gg in range(3):
            X, n = s.edges(tt, gg, x1); q = at(X)[0]/n0[:, None, :, None]; v = pa(X)
            for z, o in ((q, 0), (v, 1)):
                f = np.stack([z[..., 0]*n[:, None, None, 0]+z[..., 2]*n[:, None, None, 1], z[..., 2]*n[:, None, None, 0]+z[..., 1]*n[:, None, None, 1]], -1); f = np.einsum('q,qi,tqnd->tndi', w1, Leg, f).reshape(len(tt), z.shape[2], 8)
                if o: Tp[:, 8*gg:8*gg+8] = f.transpose(0, 2, 1)
                else: Bu[:, :, 8*gg:8*gg+8] = f
            I[:, 8*gg:8*gg+8] = idx[s.TE[tt, gg]]
        # which are given: rigid edges
        ug = np.zeros((len(tt), 24, nc)); Pm = None; rk = s.erig[s.TE[tt]]
        for k in np.unique(rk[rk > 0]):
            for gg in range(3):
                q = np.flatnonzero(rk[:, gg] == k); X, _ = s.edges(tt[q], gg, x1); H = np.einsum('q,qi,tqda->tdia', w1, Leg, s.rig_at(X, k)).reshape(len(q), 8, 3)
                if s.told[k]: ug[q, 8*gg:8*gg+8] = H@s.V[k]
                else:
                    if Pm is None: Pm = {}
                    Pm.setdefault(k, np.zeros((len(tt), 24, 3)))[q, 8*gg:8*gg+8] = H
        pf = ~il; i1 = np.zeros((len(tt), nb), bool); i1[:, 0] = pf; Mi = M.copy(); q = np.flatnonzero(pf); Mi[q, 0, :] = 0; Mi[q, :, 0] = 0; Mi[q, 0, 0] = 1; Mi = np.linalg.inv(Mi); Mi[q, 0, 0] = 0; Mi = (Mi+Mi.transpose(0, 2, 1))/2
        KB = np.einsum('tnm,tma->tna', Mi, Bu); K = np.einsum('tna,tnb->tab', Bu, KB); R = np.einsum('tna,tnj->taj', KB, mp)-Tp; ep -= .5*np.einsum('tni,tnm,tmj->ij', mp, Mi, mp, optimize=True)
        # J = 1/2 (B u-m)Mi(B u-m) + u.Tp - ep = 1/2 uKu - u.R - (ep)
        cst -= ep; Ku = K@ug; cst += .5*np.einsum('tai,taj->ij', ug, Ku); y = np.einsum('tai,taj->ij', ug, R); cst -= .5*(y+y.T); R = R-Ku; bp = Bu[:, 0]*pf[:, None]; pr = mp[:, 0]*pf[:, None]-np.einsum('ta,taj->tj', bp, ug); prhs[tt] = pr
        Z = [(I, None)]
        if Pm: Z += [(np.tile(np.arange(rid[k], rid[k]+3), (len(tt), 1)), h) for k, h in Pm.items()]
        p = lambda A, h: A if h is None else np.einsum('ta...,tab->tb...', A, h)
        for i, (Ia, ha) in enumerate(Z):
            Ra = p(R, ha); f = Ia >= 0; np.add.at(rhs, Ia[f], Ra[f]); bb = p(bp, ha); a_, b_ = np.nonzero(f & pf[:, None]); Br.append(tt[a_]); Bc.append(Ia[a_, b_]); Bv.append(bb[a_, b_])
            for Ib, hb in Z:
                Kab = K if ha is None else np.einsum('tab,tac->tcb', K, ha); Kab = Kab if hb is None else np.einsum('tab,tbc->tac', Kab, hb); r_, c_ = np.repeat(Ia, Ib.shape[1], 1).ravel(), np.tile(Ib, (1, Ia.shape[1])).ravel(); f = (r_ >= 0) & (c_ >= 0); Kr.append(r_[f]); Kc.append(c_[f]); Kv.append(Kab.reshape(len(tt), -1).ravel()[f])
        s.loc.append((tt, kind, n0, Mi, Bu, mp, I, ug, Pm, pf))
    def direct(s, u, p, x1, w1, Leg, idx, rid):
        """the stress itself: energy by plain sums at the points, jumps of the traction across every edge"""
        nc = s.nc; m = s.m; E = np.zeros((nc, nc)); jump = np.zeros((len(s.E), len(x1), 2, nc)); size = 0.; s.sig = np.zeros((s.nt, s.wq.shape[1], 3, nc)); s.dsig = np.zeros((s.nt, s.wq.shape[1], 2, nc)); s.body_t = {k: np.zeros((3, nc)) for k in np.flatnonzero(s.rig)}; on = s.on
        for tt, kind, n0, Mi, Bu, mp, I, ug, Pm, pf in s.loc:
            U = np.where((I >= 0)[..., None], u[np.maximum(I, 0)], 0)+ug
            if Pm:
                for k, h in Pm.items(): U = U+h@u[rid[k]:rid[k]+3]
            c = np.einsum('tnm,tmj->tnj', Mi, np.einsum('tna,taj->tnj', Bu, U)-mp); c[:, 0] += p[tt]*pf[:, None]
            if s.plant.get('stress'): c = c*(1+s.plant['stress']*np.random.default_rng(0).standard_normal((len(tt), 1, 1)))
            at, nb = s._basis(tt, kind); pa = s.part(tt, kind); S, dS = at(s.xq[tt]); sg = np.einsum('tqnc,tnj->tqcj', S/n0[:, None, :, None], c, optimize=True)+pa(s.xq[tt]).transpose(0, 1, 3, 2); s.sig[tt] = sg
            if kind: s.dsig[tt] = np.einsum('tqnd,tnj->tqdj', dS/n0[:, None, :, None], c, optimize=True)
            for gg in range(3):
                X, n = s.edges(tt, gg, x1); z = np.einsum('tqnc,tnj->tqcj', at(X)[0]/n0[:, None, :, None], c, optimize=True)+pa(X).transpose(0, 1, 3, 2); f = np.stack([z[:, :, 0]*n[:, None, None, 0]+z[:, :, 2]*n[:, None, None, 1], z[:, :, 2]*n[:, None, None, 0]+z[:, :, 1]*n[:, None, None, 1]], 2); np.add.at(jump, s.TE[tt, gg], f); size = max(size, abs(f).max())
                k_ = s.erig[s.TE[tt, gg]]
                for k in np.unique(k_[k_ > 0]): q = k_ == k; s.body_t[k] += np.einsum('q,tqda,tqdj->aj', w1, s.rig_at(X[q], k), f[q])        # what the fluid's stress does on the body's motions
        for j, l in s.press:
            for g in np.flatnonzero(s.side == l['side']): tt, gg = [z[0] for z in np.nonzero(s.TE == g)]; p_, r = (gg+1) % 3, (gg+2) % 3; dd = s.e[tt, r]-s.e[tt, p_]; jump[g, :, 0, j] -= -dd[1]*l['p']; jump[g, :, 1, j] -= dd[0]*l['p']
        ok = (idx[:, 0] >= 0); s.jump = float(abs(jump[ok]).max()/max(size, 1e-300)) if ok.any() else 0.; s.jumps = jump
        t = np.flatnonzero(s.soft); H = -s.star(t)
        for k in np.flatnonzero(s.rig):
            if s.told[k]: y = s.V[k].T@s.body_t[k]; H += .5*(y+y.T)
            elif s.sc['a']: r = s.RF[k]-s.body_t[k]; H -= .5*r.T@np.linalg.solve(s.RM[k], r); H[m, m] += s.Rc
            else: s.jump = max(s.jump, float(abs(s.RF[k]-s.body_t[k]).max()/abs(s.RF[k]).max()))
        s.Elo = H
    def star(s, t):
        """int phi* + psi* (bilinear in the columns) for constant viscosity"""
        sg = s.sig[t]; W = s.wq[t]; on = s.on; a = sg.transpose(0, 1, 3, 2); A, B, C = s.comp(t, a); H = sum(np.einsum('tq,tqi,tqj->ij', W, u, v, optimize=True) for u, v in (((a[..., 0]-a[..., 1])/2, A), ((a[..., 0]+a[..., 1])/2, B), (a[..., 2], C)))/2
        il = np.isfinite(s.lam[t]); mu = s.mu[t][:, None]*s.fac[t]; lam = np.where(il, s.lam[t], 0.)[:, None]; r = s.rate[t][:, None]; ln = np.where(il[:, None], lam*r/(mu+lam), r); c0 = np.where(il[:, None], lam**2*r**2/(2*(mu+lam))-lam*r**2/2, -mu*r**2/2); y = np.einsum('tq,tqj->j', W*ln, (a[..., 0]+a[..., 1])/2); H += .5*(np.outer(y, on)+np.outer(on, y)); H[s.m, s.m] += (W*c0).sum()
        k = s.kap[t] > 0
        if k.any(): tt = t[k]; z = s.dsig[tt]+s.rho_f[tt]; H += np.einsum('tq,tqdi,tqdj->ij', s.wq[tt]/s.kap[tt][:, None], z, z, optimize=True)/2; H[s.m, s.m] -= s.cw
        return H
    def run(s): s.above(); s.below(); s.gap = s.Eup-s.Elo; return s
