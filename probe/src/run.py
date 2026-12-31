"""March rigid bodies through a room of fluid: steps of any length, second-order or plain backward; used by ref.py"""
import sys, json, time, resource, numpy as np, rm
from rm import np, MH, NOD
rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
class March:
    """S: room (polygon), shapes (polygons about their centre), mu, rho, told(t) -> (nb,3) speeds or None (free), M (nb,3) masses, F(t,q) outer forces"""
    def __init__(s, S, dt, order=2, f=1., skew=1.6, every=0, plain=False, geo={}, conv=True, u0=None, V0=None, still=False, pen=None, after=0., jit=0.):
        s.jit = jit; s.dto = dt; s.wx = None; s.Do = None; s.turn = False
        s.after = after
        s.S, s.dt, s.order, s.f, s.sk, s.every, s.plain, s.geo, s.conv = S, dt, order, f, skew, every, plain, geo, conv; s.nb = len(S['shapes']); s.q = np.array(S['q0'], float).reshape(-1, 3); s.qo = s.q.copy(); s.t = 0.; s.n = 0; s.nreb = 0; s.still = still; s.pen = pen; s.V = np.array(S.get('V0', np.zeros((s.nb, 3))), float); s.Vo = s.V.copy(); s.M = s.build(); z = np.zeros((s.M.ns, 6, 2)); s.a, s.ao, s.d = z, z.copy(), z.copy(); s.age = 0; s.ho = None; s.first = True
        if u0 is not None: s.set(u0)
    keepit = False
    def set(s, u0): x = np.einsum('ni,eid->end', NOD, s.M.small()); s.a = u0(x.reshape(-1, 2)).reshape(x.shape)*np.sqrt(rm.bary(s.M.small())[1])[:, None, None]; s.ao = s.a.copy()
    def poly(s, q): r = s.S.get('roll'); rq = s.S.get('rollq'); e = rq(q) if rq else r(s.t)-s.S['roll0'] if r else np.zeros(s.nb); return [p@rot(z[2]+a).T+z[:2] for p, z, a in zip(s.S['shapes'], q, e)]
    def build(s): g = rm.Geo(s.S['room'], s.poly(s.q), f=s.f*(1+s.jit*((s.nreb*.618034+.5) % 1-.5)), **s.geo); s.nreb += 1; return rm.Tri(*rm.mesh(g), s.nb, None)
    def to(s, M, q1): r = s.S.get('roll'); rq = s.S.get('rollq'); e = rq(q1)-rq(s.q) if rq else r(s.t+s.dt)-r(s.t) if r else np.zeros(s.nb); return [(M.X[v]-z[:2])@rot(y[2]-z[2]+a).T+y[:2] for v, z, y, a in zip(M.bv, s.q, q1, e)]
    def shift(s, q1): return s.M.glide(s.to(s.M, q1)) if s.Do is None else s.Do
    def E(s, a): return .5*s.S['rho']*np.einsum('eic,ij,ejc->', a, MH, a)
    def Gn(s, a, ao): return .5*(s.E(a)+s.E(2*a-ao))
    def rebuild(s):
        N = s.build(); X, Y = s.M.small(), N.small(); r = np.sqrt(rm.bary(X)[1])[:, None, None]; F = np.concatenate([s.a/r, s.ao/r, s.d], 2); e0, g0 = s.E(s.a), s.Gn(s.a, s.ao); P, miss, pr = rm.project(X, F, Y, s.plain); r = np.sqrt(rm.bary(Y)[1])[:, None, None]; s.a, s.ao, s.d = P[..., :2]*r, P[..., 2:4]*r, P[..., 4:]; s.M = N; s.age = 0
        s.ho = dict(t=s.t, dE=s.E(s.a)-e0, dG=s.Gn(s.a, s.ao)-g0, E=e0, miss=float(miss), pairs=pr, ns=N.ns)
    def step(s, commit=True, q1=None, force_rebuild=False):
        S, dt = s.S, s.dt; o2 = s.order == 2 and not s.first; t1 = s.t+dt; told = S.get('told'); s.ho = None
        if q1 is None: q1 = s.q if s.still else (np.array(S['pose'](t1), float).reshape(-1, 3) if told else s.q+dt*((1.5*s.V-.5*s.Vo) if o2 else s.V))
        if force_rebuild or (s.every and s.n % s.every == 0 and s.n and s.t > s.after-1e-9): s.rebuild()
        D = s.shift(q1); sk = s.M.skew(s.M.X+D)
        if sk > s.sk and s.age: s.rebuild(); D = s.shift(q1); sk = s.M.skew(s.M.X+D)
        assert np.isfinite(sk), 'step too long for the mesh'
        M = s.M; X1 = M.X+D; Z = M.small(X1); Gb, A = rm.bary(Z); rA = np.sqrt(A)[:, None, None]; dn = np.einsum('ni,eid->end', NOD, Z-M.small()); mu, ro = S['mu'], S['rho']
        aa, ao = s.a, s.ao
        if s.turn:                                   # old speeds turn with their cell (its rotation over the step), so that a flow turning with the body is seen as steady
            e0, e1 = M.small(), Z; f0, f1 = (np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 2) for e in (e0, e1)); g_ = f1@np.linalg.inv(f0); th = np.arctan2(g_[:, 1, 0]-g_[:, 0, 1], g_[:, 0, 0]+g_[:, 1, 1]); c_, s_ = np.cos(th), np.sin(th); Rt = np.stack([np.stack([c_, -s_], 1), np.stack([s_, c_], 1)], 1); aa, ao = (np.einsum('edk,eik->eid', Rt, v) for v in (aa, ao))
        if o2: z = dt/s.dto; c0, c1, c2 = (1+2*z)/(1+z), 1+z, z*z/(1+z); al = c0/dt; hist = (c1*aa-c2*ao)/dt; w = (c0*dn-c2*s.d)/dt; us = (1+z)*aa-z*ao
        else: al = getattr(s, 'alf', 1.)/dt; hist = aa*al; w = dn/dt; us = aa+getattr(s, 'usx', 0.)*(aa-ao)
        if s.wx is not None: w = s.wx(M, X1, q1)
        c = (us/rA-w) if s.conv and ro else np.zeros_like(w); pen = s.pen or 1e4*mu+200*ro*al; mus = np.full(M.ns, float(mu)); 
        if hasattr(s, 'mub'): mus[s.sub()] = s.mub
        K, B = rm.elems(Gb, A, mus, al*ro, ro, pen, c, rm.N5, rm.D5, rm.W5, rm.DV, rm.MP)
        if s.turn: r_ = np.einsum('eic,eid->ecd', Gb, w[:, :3]); om = (r_[:, 0, 1]-r_[:, 1, 0])/2; q_ = np.einsum('e,ij->eij', ro*A*om, MH); K[:, :6, 6:] -= q_; K[:, 6:, :6] += q_
        sf = s.soft(K, Z, Gb, o2, dt) if hasattr(s, 'soft') else None
        Af = rm.sp.csr_matrix((np.bincount(M.inv, K.ravel()[M.k]), M.ci, M.ip), (len(M.free),)*2); sol = (rm.Pardi if rm.pypardiso else rm.Lu)(Af)
        nr = 3*s.nb+1; U = np.zeros((2*M.N, nr)); XN = M.nodes(X1)
        for i, v in enumerate(M.bn): y = XN[v]-q1[i, :2]; U[v, 3*i+1] = 1; U[v+M.N, 3*i+2] = 1; U[v, 3*i+3] = -y[:, 1]; U[v+M.N, 3*i+3] = y[:, 0]
        h = np.einsum('ij,ejc->eic', MH, hist)*(ro*rA); 
        F = np.zeros((2*M.N, nr)); h = np.concatenate([h[..., 0], h[..., 1]], 1); h = h if sf is None else h+sf; np.add.at(F[:, 0], M.I, h); p = np.zeros((M.ns, 3, nr)); T = lambda e: np.stack([np.bincount(M.I.ravel(), e[..., k].ravel(), 2*M.N) for k in range(nr)], 1); ap = lambda U: T(np.einsum('eij,ejk->eik', K, U[M.I]))-T(np.einsum('evi,evk->eik', B, p)); last = np.inf
        for its in range(40):
            R = F-ap(U); 
            du = sol(R[M.free]); U[M.free] += du; div = np.einsum('evi,eik->evk', B, U[M.I]); p -= pen*np.einsum('e,vw,ewk->evk', A, rm.MP, div); dv = np.sqrt(np.einsum('e,evk,vw,ewk->k', A, div, rm.MP, div).max()); 
            z = abs(du).max()/abs(U).max()
            if its and (z < 1e-8 or (its > 2 and z > .5*last)): break
            last = z
        J = np.zeros((3*s.nb, nr))              # what the body must push into the fluid, by speed
        R = T(np.einsum('eij,ejk->eik', K, U[M.I]))-T(np.einsum('evi,evk->eik', B, p+pen*np.einsum('e,vw,ewk->evk', A, rm.MP, div)))-F
        for i in range(s.nb):
            for k in range(3): J[3*i+k] = U[:, 3*i+1+k]*(np.isin(np.arange(2*M.N) % M.N, M.bn[i]))@R
        if told: V1 = np.array(told(t1), float).reshape(-1, 3)
        else: m = np.array(S['M'], float).ravel(); hV = (c1*s.V-c2*s.Vo)/dt if o2 else s.V/dt; V1 = np.linalg.solve(J[:, 1:]+np.diag(m*al), m*hV.ravel()+np.array(S['F'](t1, q1), float).ravel()-J[:, 0]).reshape(-1, 3)
        y = np.r_[1, V1.ravel()]; f = -J@y; u = U@y; un = u[M.I].reshape(M.ns, 2, 6).transpose(0, 2, 1); a1 = un*rA
        G = np.einsum('qik,ekc->eqic', rm.D5, Gb); g = np.einsum('eqic,eid->eqcd', G, un); sy = g+g.transpose(0, 1, 3, 2); diss = .5*np.einsum('e,q,eqcd->', A*mus, rm.W5, sy**2)
        E0, E1 = s.E(s.a), s.E(a1); m = np.array(S.get('M', np.zeros((s.nb, 3))), float); work = -(f*V1.ravel()).sum()    # power the bodies give the fluid
        if o2: gd = s.Gn(a1, s.a)-s.Gn(s.a, s.ao); num = .5*s.E(a1-2*s.a+s.ao); 
        else: gd = E1-E0; num = s.E(a1-s.a)
        row = dict(t=t1, F=f.tolist(), V=V1.ravel().tolist(), q=q1.ravel().tolist(), E=E1, dE=E1-E0, diss=diss*dt, work=work*dt, false=(E1-E0)+diss*dt-work*dt, num=num, book=gd+num+diss*dt-work*dt, skew=float(sk), ns=M.ns, n=len(M.free), its=its+1, div=float(dv), ho=s.ho)
        def take(): M.X = X1; s.ao, s.a, s.d = aa, a1, dn; s.qo, s.q = s.q, q1.copy(); s.Vo, s.V = s.V, V1; s.t = t1; s.n += 1; s.age += 1; s.first = False; s.dto = dt
        s.take = take; s.V1 = V1
        if commit: take()
        if sf is not None: s.after_soft(row, un, Gb, commit)
        s.J, s.u, s.p = J, u, p@y; s.keep = dict(K=K, B=B, pen=pen, A=A, X1=X1, al=al, hist=hist, us=us, w0=w, dn=dn, o2=o2, q1=q1, V1=V1, XN=XN, sol=sol) if s.keepit else None
        if not s.keepit: sol.free()
        return row
