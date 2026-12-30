"""R8LAT: r8one's measure, fade, limiter and points; every unknown is a lattice function of PLACE times a profile in s.
psi = sum_b H(s_b) rigid_b(x) + (1 - sum H) room(x) + sum_b sum_j P_bj(x) q_bj(x),  P_j = d s_j (1 - s)^2."""
import one
from one import *
class LBody(one.Body):
    def __init__(s, pieces, hb=.5, m=3, ns=2, W=1., gs=0, mult=1, prof='P', lays=(), qa=0., qo=(.13, .29), pc=1., qc=1.):
        super().__init__(pieces, hb/pc, m, ns, W, gs, mult); s.prof, s.lays, s.qa = prof, tuple(lays), qa; hb = hb/qc; P = s.o.poly(); q, r = math.cos(qa), math.sin(qa); s.R = np.array([[q, r], [-r, q]]); Q = P@s.R.T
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
        R, C, V = np.concatenate(R), np.concatenate(C), np.concatenate(V, 1); return [sp.csr_matrix((v, (R, C)), (n, s.N)) for v in V], [j[:3] for j in J], r[0]
