"""R8LAT: r8one's measure, fade, limiter and points; every unknown is a lattice function of PLACE times a profile in s.
psi = sum_b H(s_b) rigid_b(x) + (1 - sum H) room(x) + sum_b sum_j P_bj(x) q_bj(x),  P_j = d s_j (1 - s)^2."""
import one
from one import *
class LBody(one.Body):
    def __init__(s, pieces, hb=.5, m=3, ns=2, W=1., gs=0, mult=1, prof='P', lays=(), qa=0., qo=(.13, .29), pc=1., qc=1.):
        super().__init__(pieces, hb/pc, m, ns, W, gs, mult); s.prof, s.lays, s.qa = prof, tuple(lays), qa; hb = s.hq = hb/qc; P = s.o.poly(); q, r = math.cos(qa), math.sin(qa); s.R = np.array([[q, r], [-r, q]]); Q = P@s.R.T
        lo, hi = Q.min(0)-1.45*W, Q.max(0)+1.45*W; s.ql = []; 
        for k in (0, 1): i0 = math.floor((lo[k]/hb-qo[k]))-3; i1 = math.ceil(hi[k]/hb-qo[k])+3; s.ql.append(Line((np.arange(i0, i1+1)+qo[k])*hb, 3))      # plain lattice, cell hb, same offsets for all
        s.nq = s.ql[0].n*s.ql[1].n; s.np = (0 if prof == '0' else 1)+len(s.lays); s.n = 4+s.np*s.nq
class LScene(one.Scene):
    def jets(s, x):
        R0 = s.raw(x); out = []; lam = np.full(len(x), np.inf)
        for t, xi, sv in R0: lam = np.minimum(lam, np.where(t > 0, np.maximum(t, 1e-9)/np.maximum(sv, 1e-6), np.inf))
        hh = 2e-3*np.clip(lam, 1e-7, .5); St = {(i, j): R0 if (i, j) == (0, 0) else s.raw(x+np.c_[i*hh, j*hh]) for i in (-1, 0, 1) for j in (-1, 0, 1)}
        for k, b in enumerate(s.b):
            o = []
            for c in (1, 2, 0):
                xi = R0[k][1]; f = lambda i, j: (St[i, j][k][c] if c != 1 else xi+(np.mod(St[i, j][k][1]-xi+b.o.P/2, b.o.P)-b.o.P/2))
                o.append(np.stack([f(0, 0), (f(1, 0)-f(-1, 0))/(2*hh), (f(0, 1)-f(0, -1))/(2*hh), (f(1, 0)-2*f(0, 0)+f(-1, 0))/hh**2, (f(1, 1)-f(1, -1)-f(-1, 1)+f(-1, -1))/(4*hh**2), (f(0, 1)-2*f(0, 0)+f(0, -1))/hh**2]))
            out.append((R0[k][0], o[0], o[1], o[2]))
        return out
    def profiles(s, b, T, S):                        # jets of the profiles at points outside the body, s < 1
        v = np.clip(S[0], 0, 1); E = comp(S, (1-v)**2, -2*(1-v), 2.+0*v); d = np.maximum(T[0], 1e-300); o = []
        if b.prof == 'P': o.append(mul(T, mul(S, E)))
        if b.prof == 'd2': o.append(mul(mul(T, T), comp(S, (1-v)**2*(1+2*v), -6*v*(1-v), 12*v-6)))
        for L in b.lays:                             # s_j^4 = 1 - (1 - s^4)(1 - (d/(d+L))^4)
            a = d/(d+L); A = comp(T, a, L/(d+L)**2, -2*L/(d+L)**3); p4 = lambda J: comp(J, J[0]**4, 4*J[0]**3, 12*J[0]**2); u, w = p4(S), p4(A); z = u+w-mul(u, w); q = np.maximum(z[0], 1e-300); o.append(mul(T, mul(comp(z, q**.25, .25*q**-.75, -.1875*q**-1.75), E)))
        return o
    def rows(s, x):
        n = len(x); J = s.jets(x); r = con(n); R, C, V = [], [], []
        def put(m, I, F): R.append(np.repeat(m, I.shape[1])); C.append(I.ravel()); V.append(F.reshape(6, -1))
        for k, b in enumerate(s.b):
            t, XI, S, T = J[k]; sv = S[0]; ins = t <= 0; m = np.flatnonzero(ins | (sv < 1))
            if not len(m): continue
            H = comp(S[:, m], (1-sv[m])**2*(1+2*sv[m]), -6*sv[m]*(1-sv[m]), 12*sv[m]-6); H[:, ins[m]] = 0; H[0, ins[m]] = 1; r[:, m] -= H
            z = np.zeros(len(m)); o = z+1; u, v = (x[m]-b.c).T; rig = np.stack([np.stack([o, z, z, z, z, z]), np.stack([v, z, o, z, z, z]), np.stack([-u, -o, z, z, z, z]), np.stack([-(u*u+v*v)/2, -u, -v, -o, z, -o])], 2)
            put(m, np.tile(s.o[k]+np.arange(4), (len(m), 1)), mul(H, rig)); mo = m[~ins[m]]
            if len(mo) and b.np:
                y = x[mo]@b.R.T; I, F = grid(*b.ql, y[:, 0], y[:, 1]); c, q = b.R[0]
                if b.qa: a, xx, yy = F[1:3], F[3], F[5]; F = np.stack([F[0], c*F[1]-q*F[2], q*F[1]+c*F[2], c*c*xx-2*c*q*F[4]+q*q*yy, c*q*xx+(c*c-q*q)*F[4]-c*q*yy, q*q*xx+2*c*q*F[4]+c*c*yy])
                for j, p in enumerate(s.profiles(b, T[:, mo], S[:, mo])): put(mo, s.o[k]+4+j*b.nq+I, mul(p, F))
        m = np.flatnonzero(np.abs(r[0]) > 1e-14)
        if len(m): I, F = grid(*s.ln, x[m, 0], x[m, 1]); put(m, I, mul(r[:, m], F))
        R, C, V = np.concatenate(R), np.concatenate(C), np.concatenate(V, 1); return [sp.csr_matrix((v, (R, C)), (n, s.N)) for v in V], J, r[0]
    def peak(s, k, X, N, end):                       # first place along the normal where s stops growing: another body's face, the end, or the nearest approach to a body passed by
        th = s.hit(k, X, N, end); sm = np.unique(np.r_[0., 1.2**-np.arange(0., 60.), np.linspace(0, 1, 41)]); n = len(X); tt = th[:, None]*sm; S = s.raw((X[:, None]+tt[..., None]*N[:, None]).reshape(-1, 2))[k][2].reshape(n, -1)
        dn = S[:, 1:] < S[:, :-1]-1e-7; j = np.where(dn.any(1), dn.argmax(1), len(sm)-1); r = np.arange(n); a = tt[r, np.maximum(j-1, 0)]; b = tt[r, np.minimum(j+1, len(sm)-1)]; f = lambda t: s.raw(X+t[:, None]*N)[k][2]
        for _ in range(40): c, d = a+.382*(b-a), a+.618*(b-a); u = f(c) > f(d); b = np.where(u, d, b); a = np.where(u, a, c)
        tp = np.where(dn.any(1), (a+b)/2, th); sp_ = np.where(dn.any(1), f(tp), 1.); return tp, sp_, th
    def coat(s, k, ng, ratio):                       # points of body k's coat: (way along the face, s); a cell of the face is halved until the free way over it changes by less than the ratio
        b = s.b[k]; a, w = np.polynomial.legendre.leggauss(ng); a, w = (a+1)/2, w/2; e = np.unique(np.r_[b.o.kn, b.o.P]); C = np.c_[e[:-1], e[1:]]; done = []; fl = b.o.hb*2.**-20; endf = lambda q: np.minimum(b.W, 1/np.maximum(b.o.invL(q), 1e-300))
        while len(C):
            q = (C[:, :1]+(C[:, 1:]-C[:, :1])*np.array([0., .25, .5, .75, 1.])*(1-2e-9)+1e-9*(C[:, 1:]-C[:, :1])).ravel(); X, N = b.o.at(q); tp, sm, th = s.peak(k, X, N, endf(q)); tp = tp.reshape(-1, 5); cut = (tp.max(1) > ratio*tp.min(1)) & (C[:, 1]-C[:, 0] > np.maximum(fl, .03*tp.min(1))); done.append(C[~cut]); C = C[cut]; m = C.mean(1); C = np.r_[np.c_[C[:, 0], m], np.c_[m, C[:, 1]]]
        d = np.concatenate(done); xi = (d[:, :1]+(d[:, 1:]-d[:, :1])*a).ravel(); wx = ((d[:, 1:]-d[:, :1])*w).ravel(); se = np.unique(b.ls.t); sq = (se[:-1, None]+np.diff(se)[:, None]*a).ravel(); ws = (np.diff(se)[:, None]*w).ravel(); X, N = b.o.at(xi); end = endf(xi); tp, sm, th = s.peak(k, X, N, end)
        m = len(sq); Sg = (sm[:, None]*sq).ravel(); Xo, No = np.repeat(X, m, 0), np.repeat(N, m, 0); lo = np.zeros(len(Sg)); hi = np.repeat(tp, m)
        for _ in range(60): t = (lo+hi)/2; up = s.raw(Xo+t[:, None]*No)[k][2] < Sg; lo = np.where(up, t, lo); hi = np.where(up, hi, t)
        O = [(Xo+((lo+hi)/2)[:, None]*No, (wx[:, None]*sm[:, None]*ws).ravel(), np.full(len(Sg), k))]; g5 = np.array([0, 1/16, 1/8, 1/4, 1/2, 1.]); q5 = (g5[:-1, None]+np.diff(g5)[:, None]*a).ravel(); w5 = (np.diff(g5)[:, None]*w).ravel(); t2 = tp
        for _ in range(3):                           # past the peak the coat goes on: points in the way itself (group k + 100)
            i = np.flatnonzero(t2 < end-1e-9)
            if not len(i): break
            X, N, end, wx, t2 = X[i], N[i], end[i], wx[i], t2[i]; t1 = s.hit(k, X, N, end, t2+1e-9, False); t3 = s.hit(k, X, N, end, np.minimum(t1+1e-9, end)); L = np.maximum(t3-t1, 0); tt = t1[:, None]+L[:, None]*q5
            O.append(((X[:, None]+tt[..., None]*N[:, None]).reshape(-1, 2), (wx[:, None]*L[:, None]*w5).ravel(), np.full(tt.size, k+100))); t2 = t3
        return O
    def points(s, ng=4, nfoot=2., sub=3, rs=0., ngr=0):
        O = [o for k in range(len(s.b)) for o in s.coat(k, ng, nfoot)]; O.append(s.roompts(ngr or ng, sub, rs)); return tuple(np.concatenate(v) for v in zip(*O))
    def roompts(s, ng, sub, rs):                     # room cells: quartered to a share of the lattice cell within a coat's depth, further near faces
        a, w = np.polynomial.legendre.leggauss(ng); a, w = (a+1)/2, w/2; e = [np.unique(l.t) for l in s.ln]; I, J = np.meshgrid(np.arange(len(e[0])-1), np.arange(len(e[1])-1), indexing='ij'); I, J = I.ravel(), J.ravel(); C = np.c_[e[0][I], e[0][I+1], e[1][J], e[1][J+1]]; W = max(b.W for b in s.b); done = []
        while len(C):
            c = np.c_[C[:, :2].mean(1), C[:, 2:].mean(1)]; dm = np.min([np.abs(b.o.foot(c)[0]) for b in s.b], 0); sz = np.maximum(C[:, 1]-C[:, 0], C[:, 3]-C[:, 2]); cut = ((sz > rs*1.0001) & (dm < .7*sz+W)) | ((sz > np.maximum(.7*dm, s.h/2**sub)) & (dm < 2.5*sz)); done.append(C[~cut]); C = C[cut]; x, y = C[:, :2].mean(1), C[:, 2:].mean(1)
            C = np.concatenate([np.c_[p, q, u, v] for p, q in ((C[:, 0], x), (x, C[:, 1])) for u, v in ((C[:, 2], y), (y, C[:, 3]))])
        d = np.concatenate(done); gx = d[:, :1]+(d[:, 1:2]-d[:, :1])*a; gy = d[:, 2:3]+(d[:, 3:4]-d[:, 2:3])*a; return np.stack([np.repeat(gx, ng, 1), np.tile(gy, (1, ng))], 2).reshape(-1, 2), (((d[:, 1]-d[:, 0])*(d[:, 3]-d[:, 2]))[:, None]*np.outer(w, w).ravel()).ravel(), np.full(len(d)*ng*ng, -1)
    def solve(s, lift=1e-6, it=3):                   # one helper term: lift x (what a whole function of that lattice costs) on every lattice unknown; none on the rigid motions
        K = s.K.toarray(); g = np.zeros(s.N); g[:s.nr] = 1/s.h**2
        for k, b in enumerate(s.b): g[s.o[k]+4:s.o[k+1]] = (b.W/b.hq)**2
        g *= lift; ok = np.diag(K)+g > 0; ok[:s.nr] &= ~s.dead & (np.diag(K)[:s.nr] > 0); i = np.flatnonzero(ok); D = np.diag(K)[i]+g[i]; d = 1/np.sqrt(D); A = K[np.ix_(i, i)]+np.diag(g[i]); A = A*d*d[:, None]; F = d[:, None]*s.F[i]; L = la.cho_factor(A, lower=True); z = la.cho_solve(L, F)
        for _ in range(it): z += la.cho_solve(L, F-A@z)
        s.res = float(abs(F-A@z).max()/abs(F).max()); s.x = np.zeros_like(s.F); s.x[i] = d[:, None]*z; s.P = s.F.T@s.x; s.n = int((np.diag(K)[i] > g[i]).sum()); return s
