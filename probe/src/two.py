"""second reference, another program: fitted triangles, quadratic speed + bubble, pressure broken at every triangle (atfem.py). Added here: wanted volume rates, and rigid bodies that touch each other or a wall (equal speeds at every shared point)"""
import math, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, atfem as af, mscene as ms
class Fem(af.Fem):
    def tmap(s, tie=None):
        sc = s.sc; R = np.array(sc['room']); st = np.zeros(s.nv, int); bub = s.nv-len(s.T); r_, c_, v_ = [], [], []; nc = 0; J = []
        for i in range(len(R)):
            if i in sc['open']: continue
            a, b = R[i], R[(i+1) % len(R)]; st[af.segd(s.X, np.array([a, b])) < 1e-9] = 1
        rg = [k for k, b in enumerate(sc['bodies']) if b['mat']['mu'] is None]; own = {}; B = lambda y: np.array([[1, 0, -y[1]], [0, 1, y[0]]])
        for m, k in enumerate(rg):
            n = np.unique(s.C[s.tag == k+1]); st[n[n >= bub]] = 1; c = np.mean(sc['bodies'][k]['poly'], 0)
            for i in n[n < bub]:
                E = B(s.X[i]-c)
                if st[i] == 1 or i in own:
                    q = np.zeros((2, 3*len(rg))); q[:, 3*m:3*m+3] = E
                    if i in own: o = own[i]; q[:, 3*o[0]:3*o[0]+3] -= o[1]
                    J.append(q)
                else: own[i] = (m, E)
        nz = 3*len(rg); Z = np.eye(nz)
        if J: u, g, vt = np.linalg.svd(np.concatenate(J)); Z = vt[int((g > 1e-9*g.max()).sum()):].T
        for i, (m, E) in own.items(): V = E@Z[3*m:3*m+3]; r_ += [2*i]*Z.shape[1]+[2*i+1]*Z.shape[1]; c_ += list(range(Z.shape[1]))*2; v_ += V.ravel().tolist(); st[i] = 2
        s.nz = nc = Z.shape[1]; f = np.flatnonzero(st == 0); r_ = np.r_[r_, np.stack([2*f, 2*f+1], 1).ravel()].astype(int); c_ = np.r_[c_, nc+np.arange(2*len(f))].astype(int); v_ = np.r_[v_, np.ones(2*len(f))]; return sp.csr_matrix((v_, (r_, c_)), (2*s.nv, nc+2*len(f)))
    def rates(s):
        """right sides of the wanted rates: on the pressures of stuffs that keep their volume, on the speeds of the others"""
        M = [s.sc['fluid']]+[b['mat'] for b in s.sc['bodies']]; ra = np.array([m['rate'] for m in M])[s.tag]; lam = np.array([m['lam'] or 0. for m in M])[s.tag]; hard = np.array([m['lam'] is None and m['mu'] is not None for m in M])[s.tag]; h = np.flatnonzero(hard); g = (ra[h, None]*np.einsum('tq,qa->ta', s.w[h], af.LAM)).ravel(); f = np.zeros((s.nv, 2)); np.add.at(f, s.C, (lam*ra)[:, None, None]*np.einsum('tq,tqnd->tnd', s.w, s.G)); return f.ravel(), g, float((lam*ra*ra*s.A).sum())
    old = None
    def system(s, U=None):
        A, B = af.Fem.system(s, U)
        if s.sc['a']: M = [s.sc['fluid']]+[b['mat'] for b in s.sc['bodies']]; ar = s.sc['a']*np.array([m['rho'] for m in M])[s.tag]; nn = np.einsum('qi,qj,tq->tij', s.N, s.N, s.w)*ar[:, None, None]; i, j = np.repeat(s.C, 7, 1).ravel(), np.tile(s.C, (1, 7)).ravel(); v = nn.ravel(); A = A+sp.csr_matrix((np.r_[v, v], (np.r_[2*i, 2*i+1], np.r_[2*j, 2*j+1])), A.shape)
        return A, B
    def push(s):
        """last column with inertia: the scene's drive and the old flow, read at the same places"""
        M = [s.sc['fluid']]+[b['mat'] for b in s.sc['bodies']]; ar = s.sc['a']*np.array([m['rho'] for m in M])[s.tag]; keep = s.sc['loads']; s.sc['loads'] = s.sc['drive']; f = s.rhs().sum(1) if s.sc['drive'] else np.zeros(2*s.nv); s.sc['loads'] = keep
        if s.old is not None and s.sc['a']: w = s.old(s.xq.reshape(-1, 2)).reshape(*s.w.shape, 2); b = np.zeros((s.nv, 2)); np.add.at(b, s.C, np.einsum('tq,qn,tqd->tnd', s.w*ar[:, None], s.N, w)); f = f+b.ravel()
        return f
    def solve(s, tie=None):
        T = s.tmap(); F = s.rhs() if s.sc['loads'] else np.zeros((2*s.nv, 0)); M = [s.sc['fluid']]+[b['mat'] for b in s.sc['bodies']]; nl = any(m['n'] != 1 for m in M); fr, gr, cr = s.rates(); fr = fr+s.push(); F = np.c_[F, fr]; U = []; m1 = F.shape[1]-1
        def one(U0, cols):
            A, B = s.system(U0); K = (T.T@A@T).tocsr(); B = (B@T).tocsr(); n = K.shape[0]; m = B.shape[0]; nz = s.nz; M_ = [s.sc["fluid"]]+[b["mat"] for b in s.sc["bodies"]]; mu_ = np.array([(q["mu"] or 1.) for q in M_])[s.tag]; hd = np.array([q["lam"] is None and q["mu"] is not None for q in M_])[s.tag]; ep = np.repeat(1e-6*(s.A/mu_)[hd], 3); S = sp.bmat([[K, B.T], [B, None]], "csr"); I = np.r_[nz:n, n:n+m]; J = np.arange(nz); G = np.zeros((m, len(cols)))
            for i, c in enumerate(cols):
                if c == m1: G[:, i] = gr
            lu = sla.splu((S[I][:, I]-sp.diags(np.r_[np.zeros(n-nz), ep])).tocsc(), permc_spec='COLAMD'); C = S[I][:, J].toarray(); Y = lu.solve(C) if nz else C; Sz = S[J][:, J].toarray()-C.T@Y if nz else None
            def sol(b):
                x = np.zeros_like(b); y = lu.solve(b[I])
                if nz: x[J] = np.linalg.solve(Sz, b[J]-C.T@y); y = y-Y@x[J]
                x[I] = y; return x
            b = np.concatenate([T.T@F[:, cols], G]); x = sol(b)
            for _ in range(40):
                d = sol(b-S@x); x += d
                if abs(d[:n]).max() < 1e-10*abs(x[:n]).max(): break
            s.res = abs(d[:n]).max()/abs(x[:n]).max(); s.A_ = A; return T@x[:n]
        if not nl: s.U = one(None, list(range(m1+1)))
        else:
            for c in range(m1+1):
                if c == m1 and not (abs(fr).any() or abs(gr).any()): U.append(np.zeros((2*s.nv, 1))); continue
                u = one(None, [c])
                for it in range(80):
                    v = one(u[:, 0], [c]); dd = abs(v-u).max()/abs(v).max(); u = v
                    if dd < 1e-6: break
                U.append(u)
            s.U = np.concatenate(U, 1)
        s.Pm = F[:, :m1].T@s.U[:, :m1]; u = s.U[:, m1]; s.W = float(u@(s.A_@u)-2*fr@u+cr); s.F = np.zeros((len(M)-1, 3)); return s
class Ans:
    def __init__(s, r): s.r, s.P, s.W, s.F, s.flow, s.warn, s.mark, s.info = r, r.Pm, 0., r.F, r.flow, False, 0., {}
def solve(sc, h=.5, off=None, old=None):
    """one step with inertia; h is the mesh here"""
    f = Fem(sc, h, corner=.01); f.old = None if old is None else (lambda X: old.flow(X)[-1]); return Ans(f.solve())
def ref(sc, q=None): return Fem(sc, q or (.2 if any(b["mat"]["lam"] is not None for b in sc["bodies"]) else .5), corner=.01).solve()
