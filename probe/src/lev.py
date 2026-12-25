"""triangle transport with the arrival cover levelled against every scalar lattice function, and friction kept whole in the kick"""
from tri import *
@njit(cache=True)
def flown2(X, Xh, A0, nx, ny, h, bod, bodh, NS, hw, Lx, Ly, px, py, RP, RW, cap, U, V, st):
    """as flown, plus D = int grad of each scalar (lattice 9, one share a body) over the piece in the cell; if st, also the load of the
    stress of the field (U, V) taken at the piece's earlier place Xh, pose bodh"""
    nt = X.shape[0]; nbd = bod.shape[0]; nl = 9+3*nbd; nd = 18+3*nbd
    T = np.empty(cap, np.int64); I = np.empty(cap, np.int64); J = np.empty(cap, np.int64); S = np.zeros((cap, 3, nl)); D = np.zeros((cap, 2, 3, nl)); Z = np.zeros((cap if st else 1, nd)); n = 0; lost = 0.
    P = np.empty((MV, 4)); R = np.empty((MV, 4)); Q = np.empty((MV, 4)); O = np.empty((400, MV, 4)); no = np.empty(400, np.int64); O2 = np.empty((400, MV, 4)); no2 = np.empty(400, np.int64)
    F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3)
    H = np.empty(nl); HX = np.empty(nl); HY = np.empty(nl); NX = U.shape[0]; NY = U.shape[1]
    for t in range(nt):
        for a in range(3):
            P[a, 0] = X[t, a, 0]; P[a, 1] = X[t, a, 1]; P[a, 2] = 1. if a == 1 else 0.; P[a, 3] = 1. if a == 2 else 0.
        j0 = int(np.floor(P[:3, 1].min()/h)); j1 = int(np.floor(P[:3, 1].max()/h)); got = 0.
        for j in range(j0, j1+1):
            if not py and (j < -1 or j > ny): continue
            jr = min(max(j, 0), ny-1) if not py else j
            m = clip(P, 3, 0., 1., j*h, -1., R); m = clip(R, m, 0., 1., (j+1)*h, 1., Q)
            if m < 3: continue
            R[:m] = Q[:m]; mr = m
            i0 = int(np.floor(R[:m, 0].min()/h)); i1 = int(np.floor(R[:m, 0].max()/h))
            for i in range(i0, i1+1):
                if not px and (i < -1 or i > nx): continue
                ir = min(max(i, 0), nx-1) if not px else i
                m = clip(R, mr, 1., 0., i*h, -1., Q)
                if m < 3: continue
                m = clip(Q, m, 1., 0., (i+1)*h, 1., O[0])
                if m < 3: continue
                k1 = 1; no[0] = m; kk = 0
                T[n] = t; I[n] = ir % nx; J[n] = jr % ny
                for ib in range(nbd):
                    sx = shift((i+.5)*h, bod[ib, 0], Lx, px); sy = shift((j+.5)*h, bod[ib, 1], Ly, py); k2 = 0
                    for k in range(k1):
                        k2, r = bodycut(O[k], no[k], bod, NS, sx, sy, ib, O2, no2, k2)
                        if r >= 3: O2[k2, :r] = O[k, :r]; no2[k2] = r; k2 += 1
                    for k in range(k2): O[k, :no2[k]] = O2[k, :no2[k]]; no[k] = no2[k]
                    k1 = k2
                for k in range(k1):
                    for q in range(1, no[k]-1):
                        ar = abs((O[k, q, 2]-O[k, 0, 2])*(O[k, q+1, 3]-O[k, 0, 3]) - (O[k, q+1, 2]-O[k, 0, 2])*(O[k, q, 3]-O[k, 0, 3]))
                        if ar == 0.: continue
                        kk += 1; got += ar
                        for z in range(RW.size):
                            x = RP[z, 0]*O[k, 0, 0]+RP[z, 1]*O[k, q, 0]+RP[z, 2]*O[k, q+1, 0]; y = RP[z, 0]*O[k, 0, 1]+RP[z, 1]*O[k, q, 1]+RP[z, 2]*O[k, q+1, 1]
                            l1 = RP[z, 0]*O[k, 0, 2]+RP[z, 1]*O[k, q, 2]+RP[z, 2]*O[k, q+1, 2]; l2 = RP[z, 0]*O[k, 0, 3]+RP[z, 1]*O[k, q, 3]+RP[z, 2]*O[k, q+1, 3]
                            if ir != i: x = -x if i < 0 else 2*Lx-x   # a piece past a wall counts at its mirror place: no volume, no momentum lost
                            if jr != j: y = -y if j < 0 else 2*Ly-y
                            fields(x, y, ir, jr, h, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4); w = RW[z]*ar*A0[t]
                            if ir != i:
                                for e in range(nl): FX[e] = -FX[e]
                            if jr != j:
                                for e in range(nl): FY[e] = -FY[e]
                            for e in range(nl):
                                S[n, 0, e] += w*(1-l1-l2)*F[e]; S[n, 1, e] += w*l1*F[e]; S[n, 2, e] += w*l2*F[e]
                                D[n, 0, 0, e] += w*(1-l1-l2)*FX[e]; D[n, 0, 1, e] += w*l1*FX[e]; D[n, 0, 2, e] += w*l2*FX[e]; D[n, 1, 0, e] += w*(1-l1-l2)*FY[e]; D[n, 1, 1, e] += w*l1*FY[e]; D[n, 1, 2, e] += w*l2*FY[e]
                            if st:
                                l0 = 1-l1-l2; xh = l0*Xh[t, 0, 0]+l1*Xh[t, 1, 0]+l2*Xh[t, 2, 0]; yh = l0*Xh[t, 0, 1]+l1*Xh[t, 1, 1]+l2*Xh[t, 2, 1]
                                ih = int(np.floor(xh/h)); jh = int(np.floor(yh/h))
                                if not px: ih = min(max(ih, 0), nx-1)
                                if not py: jh = min(max(jh, 0), ny-1)
                                fields(xh, yh, ih, jh, h, Lx, Ly, px, py, bodh, hw, H, HX, HY, a1, a2, a3, a4)
                                ux = 0.; uy = 0.; vx = 0.; vy = 0.
                                for a in range(3):
                                    for c in range(3):
                                        ii = (2*ih+a) % NX; jj = (2*jh+c) % NY; e = 3*a+c
                                        ux += HX[e]*U[ii, jj, 0]; uy += HY[e]*U[ii, jj, 0]; vx += HX[e]*U[ii, jj, 1]; vy += HY[e]*U[ii, jj, 1]
                                for b in range(nbd):
                                    e = 9+3*b; ux += HX[e]*V[b, 0]+HX[e+1]*V[b, 2]; uy += HY[e]*V[b, 0]+HY[e+1]*V[b, 2]; vx += HX[e]*V[b, 1]+HX[e+2]*V[b, 2]; vy += HY[e]*V[b, 1]+HY[e+2]*V[b, 2]
                                sxx = 2*w*ux; syy = 2*w*vy; sxy = w*(uy+vx)
                                for e in range(9): Z[n, e] += sxx*FX[e]+sxy*FY[e]; Z[n, 9+e] += sxy*FX[e]+syy*FY[e]
                                for b in range(nbd):
                                    e = 9+3*b; k0 = 18+3*b
                                    Z[n, k0] += sxx*FX[e]+sxy*FY[e]; Z[n, k0+1] += sxy*FX[e]+syy*FY[e]
                                    Z[n, k0+2] += sxx*FX[e+1]+sxy*(FY[e+1]+FX[e+2])+syy*FY[e+2]
                if kk > 0: n += 1
                else: S[n] = 0.; D[n] = 0.
        lost += A0[t]*(1-got)
    return T[:n].copy(), I[:n].copy(), J[:n].copy(), S[:n].copy(), D[:n].copy(), Z[:n].copy(), lost

class Lev(Rig):
    lev = 1; late = 1; it = 8
    def G2(s, X, Xh, A0, b1, bh, v, st):
        U, V = s.UV(v)
        return flown2(X, Xh, A0, s.nx, s.ny, s.h, b1, bh, s.NS, s.hw, *s.par(), P7, W7, len(X)*14+1000, U, V, st)
    def tog(s, T, I, J, S, nt):
        a = np.repeat(np.arange(3), 3); c = np.tile(np.arange(3), 3); nq = len(T)
        nd = ((2*I[:, None]+a) % s.NX)*s.NY + (2*J[:, None]+c) % s.NY; rows = []; cols = []; vals = []
        for e in range(3):
            for comp in range(2):
                r = 6*T+2*e+comp; rows.append(np.repeat(r, 9)); cols.append((nd+comp*s.nu_n).ravel()); vals.append(S[:, e, :9].ravel())
                for b in range(s.nb):
                    k = 2*s.nu_n+3*b; rows += [r, r]; cols += [np.full(nq, k+comp), np.full(nq, k+2)]; vals += [S[:, e, 9+3*b], S[:, e, 10+3*b+comp]]
        g = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (6*nt, s.nd)); g.sum_duplicates(); g.eliminate_zeros(); return g
    def level(s, X1, A0, P1, b1, M):
        """move volume between the new functions, by the smallest rigid shifts of the flown pieces taken to first order in the load, so that every
        scalar function of the new grid holds exactly its own volume. One linear solve; the pieces are not cut again"""
        ns = s.nu_n+s.nb; k = s.nu_n; nt = len(X1); one = np.zeros(s.nd); one[:k] = 1; one[2*k::3] = 1; q = M@one
        tgt = np.concatenate([q[:k], q[2*k::3]-s.Mb[:, 0]]); a = np.repeat(np.arange(3), 3); c = np.tile(np.arange(3), 3)
        mt = s.lin(A0, P1).sum(1); mt = mt-A0[:, None]*(mt.sum(0)/A0.sum()); pick = np.concatenate([np.arange(9), 9+3*np.arange(s.nb)]).astype(int)
        Q = ([(A0, 0*A0)] if s.px else [])+([(0*A0, A0)] if s.py else [])+[(mt[:, 1], -mt[:, 0])]  # no net shift where periodic; no change of the turning momentum
        T, I, J, S, D, _, lo = s.G2(X1, X1, A0, b1, b1, s.u, False); nd = ((2*I[:, None]+a) % s.NX)*s.NY + (2*J[:, None]+c) % s.NY
        idx = np.hstack([nd, np.broadcast_to(k+np.arange(s.nb), (len(T), s.nb))]); vol = lambda S: np.bincount(idx.ravel(), S.sum(1)[:, pick].ravel(), ns)
        R = vol(S); res = tgt*(R.sum()/tgt.sum())-R; rr = np.repeat(T, idx.shape[1]); Ai = sp.diags(1/A0)
        Gs = [sp.csr_matrix((D[:, d].sum(1)[:, pick].ravel(), (rr, idx.ravel())), (nt, ns)) for d in (0, 1)]; H = (Gs[0].T@Ai@Gs[0]+Gs[1].T@Ai@Gs[1]).tocsr()
        C = np.array([Gs[0].T@(x/A0)+Gs[1].T@(y/A0) for x, y in Q]).T; W = np.array([[((x*p+y*w)/A0).sum() for p, w in Q] for x, y in Q])
        dg = H.diagonal(); act = np.flatnonzero(dg > 1e-26*dg.max()); Sd = sp.diags(1/np.sqrt(dg[act])); Hs = (Sd@H[act][:, act]@Sd).tocsc()
        lu = spl.splu(Hs+1e-12*sp.eye(len(act)), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True))
        def sol(f):
            x = lu.solve(f)
            for _ in range(3): x += lu.solve(f-Hs@x)
            return x
        f = Sd@res[act]; Cs = Sd@C[act]; Hc = np.array([sol(Cs[:, j]) for j in range(Cs.shape[1])]).T; y0 = sol(f); mu = np.linalg.lstsq(W-Cs.T@Hc, -Cs.T@y0, rcond=1e-10)[0]
        th = np.zeros(ns); th[act] = Sd@(y0-Hc@mu); d = np.stack([(Gs[j]@th+sum(m*qq[j] for m, qq in zip(mu, Q)))/A0 for j in (0, 1)], -1)
        S = S+d[T, 0][:, None, None]*D[:, 0]+d[T, 1][:, None, None]*D[:, 1]
        s.hist = [np.abs(res).max()/s.h**2, np.abs(tgt*(R.sum()/tgt.sum())-vol(S)).max()/s.h**2]; s.shift = float(np.sqrt((A0*(d*d).sum(1)).sum()/A0.sum())/s.h); s.smax = float(np.abs(d).max()/s.h)
        return X1, (T, I, J, S, lo)
    def step(s, rule='LEV'):
        if rule == 'today': return s.today()
        if rule == 'FP': s.lev = 0; s.late = 0
        if rule == 'LATE': s.lev = 0; s.late = 1
        if rule == 'LEV': s.lev = 1; s.late = 1
        if rule == 'LEVONLY': s.lev = 1; s.late = 0
        dt = s.dt; U, V0 = s.UV(s.u); V0 = V0.copy(); k = 2*s.nu_n; q = 1. if s.late else 1-s.share
        X, C = mesh(s.nx, s.ny, s.h, s.m, s.b, s.NS, *s.par(), s.nx*s.ny*s.m**2*2+60000)
        ar = lambda X: .5*((X[:, 1, 0]-X[:, 0, 0])*(X[:, 2, 1]-X[:, 0, 1])-(X[:, 1, 1]-X[:, 0, 1])*(X[:, 2, 0]-X[:, 0, 0]))
        A0 = ar(X); P0 = linmap(X, C, s.h, s.b, s.hw, *s.par(), U, V0, s.nx, s.ny, P12, W12); Ep0 = s.EP(A0, P0, V0)
        Xh = X+.5*dt*P0; bh = s.move(s.b, V0, .5*dt); g, lo1 = s.G(Xh, A0, bh)
        L = sp.kron(sp.diags(12/A0), sp.kron(np.eye(3)-.25, np.eye(2)), format='csr'); Mh = (g.T@(L@g)).tocsr()+sp.diags(np.concatenate([np.zeros(k), s.Mb.ravel()]))
        _, K, _, B = s.build(bh); s.tc = .5*dt; r = 2*(g.T@P0.reshape(-1)); r[k:] += 2*(s.Mb*V0).ravel()+dt*s.f.ravel()
        v, rea = s.solve(2*Mh+dt*q*K, B, r, s.fixed()); s.done(); kr = s.res; imp = rea[k:].copy()
        P1 = 2*(L@(g@v)).reshape(-1, 3, 2)-P0; Vh = v[k:].reshape(s.nb, 3); V1 = 2*Vh-V0; Dk = dt*q*(v@(K@v)); Ep1 = s.EP(A0, P1, V1); s.Vflight = Vh
        X1 = Xh+.5*dt*P1; b1 = s.move(bh, V1, .5*dt); det = ar(X1)/A0; M, K1, _, B1 = s.build(b1); s.hist = [0.]; s.shift = 0.; X1u = X1
        if s.lev: X1, (T, I, J, S, lo2) = s.level(X1, A0, P1, b1, M); g1 = s.tog(T, I, J, S, len(X1))
        else: g1, lo2 = s.G(X1, A0, b1)
        f = np.zeros(s.nd)
        if s.late and s.share > 0:
            T, I, J, S, D, Z, _ = s.G2(X1, Xh, A0, b1, bh, v, True); f = np.bincount(s.cd[I*s.ny+J].ravel(), Z.ravel(), s.nd)*s.nu*dt*s.share
        r1 = g1.T@P1.reshape(-1)+f; r1[k:] += (s.Mb*V1).ravel()
        s.tc = dt; u, rea = s.solve(M+dt*s.share*K1, B1, r1, s.fixed()); imp += rea[k:]; wk = float(rea@u); s.done()
        mom0 = s.momP(A0, X, P0, V0, s.b); mom1 = s.momP(A0, X1, P1, V1, b1); E1 = .5*u@(M@u); Dr = dt*s.share*(u@(K1@u))-f@u; Ep1 += wk; raw = (E1+Dr-Ep1)/max(Ep1, 1e-300)
        s.keep = (g1, A0, M, K1, B1, dt*s.share); s.force = imp.reshape(s.nb, 3)/dt; s.b = b1; s.u = u; s.t += dt
        s.log.append((s.t, Ep0, Ep1, E1, E1, Dk, Dr, raw, (E1-Ep1)/max(Ep1, 1e-300), 1., det.min(), (det <= 0).sum(), s.hist[-1] if s.lev else 0., lo2, max(kr, s.res), s.minfrac, *(mom1-mom0)))
        s.lv = getattr(s, 'lv', [])+[(min(s.hist), len(s.hist)-1, s.shift, s.hist[0], getattr(s, 'smax', 0.))]; return u
