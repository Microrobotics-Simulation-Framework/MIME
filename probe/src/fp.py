"""present form (velocity on graded cells with rows): its own functions, points, rows and joins; laws, extra functions and the exact answer come from outside"""
import math, types
import numpy as np, scipy.sparse as sp
import pr, present, mf, iface
from geo import *
from p4cells import Ratio
from fz import scene
class SP(pr.Space):
    soft = False
    def funcs(s, X, a, pc):
        k = s.nm; s.nm = 3*len(s.cen)
        try: F, L, dL = super().funcs(X, a, pc)
        finally: s.nm = k
        if s.kink:                                               # own scalar functions times a layer function of the depth below the face
            w, gw = s.weight(X, pc)[:2]; H = s.tree.H[a]; z = (X-s.tree.X[a])/H[:, None]; (fx, dx), (fy, dy) = pr.q2(z[:, 0]), pr.q2(z[:, 1]); q = 1 if s.kink[2] else 0
            d = np.maximum(s.kink[1]-X@s.kink[0], 0); D = s.kink[3]; e = np.exp(-d/D) if np.isfinite(D) else 1.; E = 1-e if np.isfinite(D) else d; E1 = (e/D if np.isfinite(D) else 1.)*(d > 0); g = -E1[:, None]*s.kink[0]
            G = [sp.diags(E)@F[0][:, :s.nd], sp.diags(E)@F[1][:, :s.nd]+sp.diags(g[:, 0])@F[0][:, :s.nd], sp.diags(E)@F[2][:, :s.nd]+sp.diags(g[:, 1])@F[0][:, :s.nd]]
            F = [sp.hstack([f, h_[:, s.kset]], 'csr') for f, h_ in zip(F, G)]
        if s.nm > 3*len(s.cen):                                  # stretches and swelling: the share of the body times the wanted velocity, nothing else
            _, _, ph, P, G, l, gl = s.weight(X, pc); w, gw = s.weight(X, pc)[:2]; A = [L]; B = [dL]
            for q in range(len(s.cen)):
                z = [ph[b] for b in np.where(s.rid == q)[0]]; p = sum(a for a, _ in z); g = sum(a for _, a in z); sh = l*p*w; gs = (p*w)[:, None]*gl+(l*w)[:, None]*g+(l*p)[:, None]*gw; y = X-s.cen[q]; R = s.rad[q]
                L2 = np.zeros((len(X), 2, 3)); d2 = np.zeros((len(X), 4, 3))
                for m, M in enumerate((np.array([[1, 0], [0, -1.]])/R, np.array([[0, 1.], [1, 0]])/R, np.eye(2)/R**2)):
                    v = y@M.T
                    for c in (0, 1):
                        L2[:, c, m] = sh*v[:, c]
                        for e in (0, 1): d2[:, 2*c+e, m] = gs[:, e]*v[:, c]+sh*M[c, e]
                A.append(L2); B.append(d2)
            L, dL = np.concatenate(A, 2), np.concatenate(B, 2)
        return F, L, dL
def vg(S):
    """values and slopes of all functions at the points (the form itself keeps only sums)"""
    F, L, dL = S.funcs(S.X, S.a, S.pc); Z = sp.csr_matrix(F[0].shape); c = sp.csr_matrix; z = lambda a, b, m: sp.hstack([a, b, c(m)], 'csr'); S.V = [z(F[0], Z, L[:, 0]), z(Z, F[0], L[:, 1])]; S.G = [z(F[1], Z, dL[:, 0]), z(F[2], Z, dL[:, 1]), z(Z, F[1], dL[:, 2]), z(Z, F[2], dL[:, 3])]; return S
class P:
    def __init__(s, h, off, exact, discs=(), mu=None, drag=None, lam=None, kink=None, cut=None, soft=None, prev=None, fault=1., space=None, keep=True):
        sc = scene(discs); B, op = present.bodies(sc, iface.pose(sc, 0.)); Hl = B[0].V; a, b = Hl.min(0), Hl.max(0); off = np.array(off, float); o = off+h*np.floor((a-off)/h-1e-9); o = np.where(a-o < .02*h, o-h, o); n = int(np.ceil(((b-o)/h).max()+.02)); s.discs = discs; nb = len(discs)
        src = [pr.Src(q.t/1.2, q) for q in B if not q.outer]; rat = Ratio(B, h, h); old = None
        if space is None:
            if cut is not None:                                  # points are cut along the face
                V = np.array(cut, float); V = V if iface.area(V.tolist()) > 0 else V[::-1]; t0 = pr.Tree(o, n, h, lambda X, H: rat(X, H) > 1/pr.RAMP); old = types.SimpleNamespace(bodies=[Poly(V, t=1e3)], tree=t0, corners=np.zeros((0, 3)))
            SP.kink = None; S = SP(src, B, rat, o, n, h=h, old=old, ng=present.NG)
            S.rad = [R for _, R in discs]; S.nend = 0; S.capped = int((rat(S.tree.X, S.tree.H) > 1+1e-6).sum()); S.big, S.bigq = rat.look(S.tree.X, S.tree.H)
            if cut is not None and kink:
                p, q = np.array(cut[0]), np.array(cut[1]); d = (q-p)/np.hypot(*(q-p)); nr = np.array([-d[1], d[0]]); t = S.tree; ce = t.X+t.H[:, None]/2; near = np.abs(ce@nr-nr@p) < t.H*.5*np.abs(nr).sum(); lf = np.where(near[S.leaf] & S.has)[0]; m = np.zeros(9*S.npc); m[(9*lf[:, None]+np.arange(9)).ravel()] = 1
                S.kset = np.where(np.asarray(abs(S.T.T)@m).ravel() > 0)[0]; S.kink = (nr, float(nr@p), 0, kink); S.ns += len(S.kset); S.N = 2*S.ns+S.nm; S.nk = len(S.kset)
            if soft: S.nm += 3*nb; S.N += 3*nb
            if lam is not None or soft and keep: S.vent = set(range(S.nreg))              # the net volume of a room is somebody's business now
            if S.kink:                                          # the form's own terms know the old functions only
                nd0 = S.ns-S.nk; S.ns0 = nd0
            S = s.mats(S)
        else: S = space
        s.S = S; W = S.W; X = S.X; D = sp.diags; u = exact(X); r2 = lambda E: 2*E[0]**2+2*E[1]**2+E[2]**2; mt = mu(X, r2(u[1])) if mu else np.ones(len(W)); mk = (mu(X, r2(prev)) if prev is not None else mt)*fault
        G = [S.G[0], S.G[3], S.G[1]+S.G[2]]; div = G[0]+G[1]; A = sum(f*(g.T@D(W*mk)@g) for f, g in zip((2, 2, 1), G)); A = A+S.pens
        r = sum(f*(g.T@(W*mt*e)) for f, g, e in zip((2, 2, 1), G, u[1])); dv = u[1][0]+u[1][1]; C = S.C; pw = W@(mt*r2(u[1]))
        if drag is not None: k = drag(X); A = A+fault*sum(v.T@D(W*k)@v for v in S.V); r = r+sum(v.T@(W*k*z) for v, z in zip(S.V, u[0])); pw += W@(k*(u[0]**2).sum(0))
        if lam is not None: r = r+lam*(div.T@(W*dv)); M = S.Rw@D(1/W)@S.Rw.T; C = C+M/(lam*fault); pass
        if soft:
            c0 = np.zeros(S.N); Eb = np.zeros((S.nm, S.nm))
            for k in range(nb): ix = np.r_[3*k:3*k+3, 3*nb+3*k:3*nb+3*k+3]; Eb[np.ix_(ix, ix)] += mf.inner(k, *soft); c0[2*S.ns+ix] = mf.MOD[k]
            Z0 = sp.csr_matrix((2*S.ns,)*2); A = A+fault*sp.block_diag([Z0, Eb]); z = c0[2*S.ns:]@Eb@c0[2*S.ns:]; pw += z; r = r+np.r_[np.zeros(2*S.ns), Eb@c0[2*S.ns:]]
        C0 = S.C; S.C = sp.csr_matrix(C); x, p = S.kkt(A.tocsr(), np.arange(S.N))(r[:, None]); S.C = C0; s.x = x = x[:, 0]; s.p = p; v = [q@x for q in S.V]; e = [g@x for g in G]; s.E = np.array(e); f = [a-b for a, b in zip(e, u[1])]
        if lam is not None: s.divp = None
        en = W@(mt*r2(f))+(W@(drag(X)*((v[0]-u[0][0])**2+(v[1]-u[0][1])**2)) if drag is not None else 0)
        s.errs = dict(vel=math.sqrt(W@((v[0]-u[0][0])**2+(v[1]-u[0][1])**2)/(W@(u[0]**2).sum(0))), strain=math.sqrt(en/pw)); s.nun = S.N+S.B.shape[0]; s.np = len(W); s.held = sp.triu(A).nnz+S.B.nnz+sp.triu(S.C).nnz; s.work = float((sum(np.diff(v.tocsr().indptr) for v in S.V).astype(float)**2).sum()); s.res = S.res; s.warn = present.marks(S, x[:, None], p, np.array([max(abs(x[2*S.ns:]).max(), 1e-300) if nb else 1.]))[0]
    def mats(s, S):
        ns = S.ns
        if S.kink: S.ns_true = ns; S.nd_ = S.nd
        vg(S.matrices()) if not S.kink else s.kinked(S)
        W = S.W; G = [S.G[0], S.G[3], S.G[1]+S.G[2]]; S.pens = S.A-sum(f*(g.T@sp.diags(W)@g) for f, g in zip((2, 2, 1), G)); n = len(W); rp = S.pc; H = S.tree.H[S.a]; ar = np.where(S.area > 0, S.area, 1); cx = S.cx; y = (S.X-cx[rp])/H[:, None]; Q = np.column_stack([np.ones(n), y]); qn = np.stack([np.bincount(rp, W*Q[:, i]**2, S.npc) for i in range(3)], 1).ravel(); sc = np.where(qn > 0, 1/np.sqrt(np.where(qn > 0, qn, 1)), 0); J = (3*rp[:, None]+np.arange(3)).ravel()
        S.Rw = sp.csr_matrix(((W[:, None]*Q).ravel()*sc[J], (J, np.repeat(np.arange(n), 3))), (3*S.npc, n))[S.rows]; return S
    def kinked(s, S):
        """the form's own assembly without the added functions, for its joins and rows; then all again with them"""
        k, S.kink = S.kink, None; ns = S.ns; S.ns = S.ns0; S.N = 2*S.ns+S.nm; vg(S.matrices()); G = [S.G[0], S.G[3], S.G[1]+S.G[2]]; W = sp.diags(S.W); pen = (S.A-sum(f*(g.T@W@g) for f, g in zip((2, 2, 1), G))).tocsr(); n0 = S.ns0; S.kink = k; S.ns = ns; S.N = 2*ns+S.nm
        F, L, dL = S.funcs(S.X, S.a, S.pc); Z = sp.csr_matrix(F[0].shape); c = sp.csr_matrix; z = lambda a, b, m: sp.hstack([a, b, c(m)], 'csr'); S.V = [z(F[0], Z, L[:, 0]), z(Z, F[0], L[:, 1])]; S.G = [z(F[1], Z, dL[:, 0]), z(F[2], Z, dL[:, 1]), z(Z, F[1], dL[:, 2]), z(Z, F[2], dL[:, 3])]
        pos = np.r_[np.arange(n0), ns+np.arange(n0), 2*ns+np.arange(S.nm)]; Q = sp.csr_matrix((np.ones(len(pos)), (np.arange(len(pos)), pos)), (len(pos), S.N)); G = [S.G[0], S.G[3], S.G[1]+S.G[2]]; S.A = (sum(f*(g.T@W@g) for f, g in zip((2, 2, 1), G))+Q.T@pen@Q).tocsr()
        n = len(S.W); rp = S.pc; H = S.tree.H[S.a]; y = (S.X-S.cx[rp])/H[:, None]; Y = np.column_stack([np.ones(n), y]); qn = np.stack([np.bincount(rp, S.W*Y[:, i]**2, S.npc) for i in range(3)], 1).ravel(); sc = np.where(qn > 0, 1/np.sqrt(np.where(qn > 0, qn, 1)), 0); J = (3*rp[:, None]+np.arange(3)).ravel(); R = sp.csr_matrix(((S.W[:, None]*Y).ravel()*sc[J], (J, np.repeat(np.arange(n), 3))), (3*S.npc, n)); S.B = (R@(S.G[0]+S.G[3])).tocsr()[S.rows]; g = S.reg[rp]; S.volR = (sp.csr_matrix((S.W, (g, np.arange(n))), (S.nreg, n))@(S.G[0]+S.G[3])).tocsr()[np.unique(g)]
    def bodies(s, true):
        S = s.S; nb = len(s.discs)
        if not nb: return 0.
        c = s.x[2*S.ns:]; t = np.asarray(true, float)
        if t.shape[1] == 6: c = np.array([np.r_[c[3*k:3*k+3], c[3*nb+3*k:3*nb+3*k+3]] for k in range(nb)]); s.c = c
        return float(abs(c.reshape(t.shape)-t).max()/abs(t).max())
