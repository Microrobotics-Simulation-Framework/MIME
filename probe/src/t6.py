"""march with inertia and transport. args: form nt ne h dt arm density"""
import sys, os, time, numpy as np
from g2 import *
form, nt, ne, h, dt, arm, rho = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6], float(sys.argv[7]); F3 = form[:2] == 'F3'; qr, ql, sub = [int(v) for v in sys.argv[8].split(',')] if len(sys.argv) > 8 else ((4, 5, 8) if F3 else (4, 5, 1))
B0 = float(os.environ.get('B0', .2)); P = Prob([Disc(RR, 1.2 if F3 else .2, nt, ne, b0=B0 if F3 else .5, grow=1.14 if F3 else 1.) for _ in 'ab'], h, form=form, sub=sub, qr=qr, ql=ql); T0 = time.time()
ONE = os.environ.get('SCENE') == 'glide'; NP = 1 if ONE else 2; mv = NP-1; DIR = np.array([1., 0.]) if ONE else TT; TEND = 1. if ONE else .9
if ONE and os.environ.get('RING'): L_, b_, g_ = [float(q) for q in os.environ['RING'].split(',')]; P = Prob([Disc(RR, L_, nt, ne, b0=b_, grow=g_)], h, form='F2', sub=sub, qr=qr, ql=ql); form = 'R%g-%g' % (L_, b_)
elif ONE: B0 = float(os.environ.get('B0', .2)); P = Prob([Disc(RR, 1.2 if F3 else .2, nt, ne, b0=B0 if F3 else .5, grow=1.14 if F3 else 1.)], h, form='F2', sub=sub, qr=qr, ql=ql)
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)
place = lambda s: [(3.65+s, 3.05, 0.)] if ONE else pair(-.4+s); pose = lambda t: place(ramp(t)[0]); n = int(round(TEND/dt)); z = np.zeros(P.N); K0, M0 = P.mats(pose(0.)); g = np.arange(P.og, P.N); L0 = P.live(M0); out = []; hand = []; E0 = 0.
TH = float(os.environ.get('TH', 1e-4)) if arm in ('dgb', 'fullb', 'dgr', 'fullr') else 0.
if TH:      # functions with almost no mass left are absent: mass under TH of the mass of the same function with nothing in its way
    ref = np.zeros(P.N); ref[:P.nr] = 1e-30; big = Prob([Disc(RR, d.L, nt, ne, b0=d.b0, grow=1.14 if F3 else 1.) for d in P.D[:1]], h, qr=qr, ql=ql, sub=sub); _, Mb = big.mats([(4., 3., 0.)]); e = Mb.diagonal(); 
    for k in range(NP): ref[P.off[k]:P.off[k]+big.oc-big.off[0]] = e[big.off[0]:big.oc]
    if arm[-1] == 'r': ref[P.nr:] = 0.      # room functions only
    r = np.arange(P.nr).reshape(P.X.nf, P.Y.nf); m = e[:P.nr].reshape(r.shape); ref[:P.nr] = np.broadcast_to(np.median(m[4:-4, 4:-4]), P.nr); base_live = P.live
    def live2(*Ms): d = Ms[0].diagonal(); return base_live(*Ms) & (d > TH*ref)
    P.live = live2; L0 = P.live(M0)
for i in range(n):
    p1 = pose((i+1)*dt); v = (ramp((i+1)*dt)[0]-ramp(i*dt)[0])/dt; zp = z.copy(); keep = 0.
    W = None
    if arm[:2] == 'dg':     # transport stage linear in time inside the step with a jump at its start, then the symmetric stage with the new mass
        K1, M1 = P.mats(p1); L1 = P.live(M1, K1); zp = np.zeros(P.N); keep = 0.
        if i > 0:
            Q = [.5-.5/3**.5, .5+.5/3**.5]; r1 = [(0., 0., 0.)]*mv+[(v*DIR[0], v*DIR[1], 0.)]; MM = [P.mats(place(ramp(i*dt)[0]+q*v*dt), r1, z) for q in Q]; l = L0 | L1
            for m in MM: l = l | P.live(m[1])
            if TH: print('  live', L0.sum(), L1.sum(), l.sum())
            l = np.flatnonzero(l); Bk = [[0, 0], [0, 0]]
            for q, m in zip(Q, MM):
                ph, pd = (1-q, q), (-1., 1.); Mq, Wq = m[1][l][:, l], m[2][l][:, l]
                for a_ in (0, 1):
                    for b_ in (0, 1): Bk[a_][b_] = Bk[a_][b_]+.5*((ph[a_]*pd[b_]-pd[a_]*ph[b_])/2*Mq+dt*ph[a_]*ph[b_]*Wq)
            Bk[0][0] = Bk[0][0]+M0[l][:, l]/2; Bk[1][1] = Bk[1][1]+M1[l][:, l]/2; D = sp.diags((M0+M1+MM[0][1]+MM[1][1]).diagonal()[l]); Z0 = np.zeros((len(l), len(l))) if 0 else None
            A2 = sp.bmat([[Bk[0][0]+1e-12*D, Bk[0][1]], [Bk[1][0], Bk[1][1]+1e-12*D]], format='csr'); rh = np.r_[(M0@z)[l], 0*l]; y = usolve(A2.tocsr(), rh); print('  residual', RES[-2:], 'largest %.1e' % abs(y/np.r_[D.diagonal(), D.diagonal()]**-.5).max()); x0_ = np.zeros(P.N); x0_[l] = y[:len(l)]; zp[l] = y[len(l):]; s0 = x0_-z; keep = rho/2*(zp@(M1@zp))-E0; jl = rho/2*(s0@(M0@s0))
        A = (rho/dt*M1+K1).tocsr(); b = rho/dt*(M1@zp); l = L1.copy(); l[g] = False; l = np.flatnonzero(l); z1 = np.zeros(P.N); z1[P.og+3*mv:P.og+3*mv+2] = ramp((i+1)*dt)[1]*DIR; f = solver(A[l][:, l]); z1[l] = f(b[l]-A[l]@z1); f.free(); F = A[g]@z1-b[g]; s = z1-zp; loss = rho/2*(s@(M1@s))
        E1 = rho/2*(z1@(M1@z1)); we = dt*(F@z1[g]); d = dt*(z1@(K1@z1)); out.append(np.r_[(i+1)*dt, F, np.zeros(6-len(F)), E1, we, d, loss, keep, E1-E0-we+d+loss-keep, E1-E0-we, L0.sum(), L1.sum()]); print(' '.join('%.6g' % v for v in out[-1]), 'jump loss %.3g' % (jl if i else 0), '| %.0f s' % (time.time()-T0), flush=True)
        z1[~L1] = 0; z, M0, K0, L0, E0 = z1, M1, K1, L1, E1; continue
    if arm[:5] == 'trace':
        K1, M1 = P.mats(p1); L1 = P.live(M1, K1); b = np.zeros(P.N); ER = 0.; r0 = [(0., 0., 0.)]*NP
        if i > 0:
            x, w, O, far = P.points(p1, True); B1, A1, sh = P.rows(x, p1, r0); w = w*np.choose(O, sh); k_ = w > 0; p0 = pose(i*dt); mk = lambda B, d: sp.csr_matrix((d, B.indices, B.indptr), B.shape)
            def vel(X):
                X = [np.clip(X[0], 1e-9, 8-1e-9), np.clip(X[1], 1e-9, 6-1e-9)]; B0, A0, _ = P.rows(X, p0, r0); u = mk(B0, A0[1])@z, -(mk(B0, A0[0])@z)
                for k in range(NP): ins = np.hypot(X[0]-p0[k][0], X[1]-p0[k][1]) < RR; V = z[P.og+3*k:P.og+3*k+3] if arm != 'tracefix' else np.r_[(v*DIR if k == mv else 0*DIR), 0.]; u[0][ins] = V[0]-V[2]*(X[1]-p0[k][1])[ins]; u[1][ins] = V[1]+V[2]*(X[0]-p0[k][0])[ins]
                return u
            Xs = [x[0][k_], x[1][k_]]; ns = 2; hs = dt/ns
            for q in range(ns):      # Runge-Kutta 4 backwards
                a1 = vel(Xs); a2 = vel([Xs[c]-hs/2*a1[c] for c in (0, 1)]); a3 = vel([Xs[c]-hs/2*a2[c] for c in (0, 1)]); a4 = vel([Xs[c]-hs*a3[c] for c in (0, 1)]); Xs = [Xs[c]-hs/6*(a1[c]+2*a2[c]+2*a3[c]+a4[c]) for c in (0, 1)]
            u = vel(Xs); U = np.zeros((2, len(w))); U[0][k_], U[1][k_] = u; b = rho/dt*(mk(B1, A1[1]).T@(w*U[0])-mk(B1, A1[0]).T@(w*U[1])); ER = rho/2*(w@(U[0]**2+U[1]**2))
        A = (rho/dt*M1+K1).tocsr(); l = L1.copy(); l[g] = False; l = np.flatnonzero(l); z1 = np.zeros(P.N); z1[P.og+3*mv:P.og+3*mv+2] = ramp((i+1)*dt)[1]*DIR; f = solver(A[l][:, l]); z1[l] = f(b[l]-A[l]@z1); f.free(); F = A[g]@z1-b[g]
        E1 = rho/2*(z1@(M1@z1)); we = dt*(F@z1[g]); d = dt*(z1@(K1@z1)); loss = E1-dt*(b@z1)+ER; keep = ER-E0; out.append(np.r_[(i+1)*dt, F, np.zeros(6-len(F)), E1, we, d, loss, keep, E1-E0-we+d+loss-keep, E1-E0-we, L0.sum(), L1.sum()]); print(' '.join('%.6g' % v for v in out[-1]), '| %.0f s' % (time.time()-T0), flush=True)
        z, M0, K0, L0, E0 = z1, M1, K1, L1, E1; continue
    if arm[:4] == 'proj':       # old field onto the new functions, then the flow's own transport, all at the new place
        K1, M1 = P.mats(p1); L1 = P.live(M1, K1); l = np.flatnonzero(L1); mm = M1[l][:, l]; ps = solver(mm); zp = np.zeros(P.N)
        if i > 0:
            x, w, O, far = P.points(p1, True); r0 = [(0., 0., 0.)]*NP; B1, A1, sh = P.rows(x, p1, r0); w = w*np.choose(O, sh); p0 = pose(i*dt); B0, A0, _ = P.rows(x, p0, r0); mk = lambda B, d: sp.csr_matrix((d, B.indices, B.indptr), B.shape); ux, uy = mk(B0, A0[1])@z, -(mk(B0, A0[0])@z)
            for k in range(NP): ins = np.hypot(x[0]-p0[k][0], x[1]-p0[k][1]) < RR; V = z[P.og+3*k:P.og+3*k+3]; ux[ins] = V[0]-V[2]*(x[1]-p0[k][1])[ins]; uy[ins] = V[1]+V[2]*(x[0]-p0[k][0])[ins]
            zp[l] = ps((mk(B1, A1[1]).T@(w*ux)-mk(B1, A1[0]).T@(w*uy))[l]); EP = rho/2*(zp@(M1@zp)); ER = rho/2*(w@(ux**2+uy**2)); keep = EP-E0; 
            if arm != 'proj0':
                _, _, W = P.mats(p1, r0, zp); w_ = W[l]; m2 = mm+EPS*sp.diags(mm.diagonal()); zp[l] += usolve((m2+dt/2*w_[:, l]).tocsr(), -dt*(w_@zp)); hand.append([EP-E0, ER-E0, rho/2*(zp@(M1@zp))-EP])
        ps.free(); A = (rho/dt*M1+K1).tocsr(); b = rho/dt*(M1@zp); l = L1.copy(); l[g] = False; l = np.flatnonzero(l); z1 = np.zeros(P.N); z1[P.og+3*mv:P.og+3*mv+2] = ramp((i+1)*dt)[1]*DIR; f = solver(A[l][:, l]); z1[l] = f(b[l]-A[l]@z1); f.free(); F = A[g]@z1-b[g]
        s = z1-zp; loss = rho/2*(s@(M1@s)); E1 = rho/2*(z1@(M1@z1)); we = dt*(F@z1[g]); d = dt*(z1@(K1@z1)); out.append(np.r_[(i+1)*dt, F, np.zeros(6-len(F)), E1, we, d, loss, keep, E1-E0-we+d+loss-keep, E1-E0-we, L0.sum(), L1.sum()]); print(' '.join('%.6g' % v for v in out[-1]), hand[-1] if hand else '', '| %.0f s' % (time.time()-T0), flush=True)
        z, M0, K0, L0, E0 = z1, M1, K1, L1, E1; continue
    if arm != 'none' and i > 0:
        P.raw = arm == 'insT'; Ks, Ms, W = P.mats(pose(i*dt), [(0., 0., 0.)]*mv+[(v*DIR[0], v*DIR[1], 0.)], z, conv=arm != 'ride')
        if arm not in ('inside', 'insT') and arm[:4] != 'iter':
            l = L0.copy(); 
            if arm == 'told': l[g] = False
            l = np.flatnonzero(l); w = W[l]; m = M0[l]+(dt/rho*K0[l] if arm == 'metric' else 0); mm = m[:, l]; mm = mm+EPS*sp.diags(mm.diagonal())
            if arm == 'explicit': dz = usolve(mm, -dt*(w@z))
            else: dz = usolve((mm+dt/2*w[:, l]).tocsr(), -dt*(w@z))
            zp[l] += dz; keep = rho/2*(zp@(M0@zp)-z@(M0@z)) if arm != 'told' else 0.
            FT = rho*(M0[g]@(zp-z)/dt+W[g]@(zp+z)/2) if arm == 'told' else 0.
        else: FT = 0.
    else: FT = 0.
    K1, M1 = P.mats(p1); L1 = P.live(M1, K1); A = (rho/dt*(M1 if arm == 'newmass' else M0+1e-9*M1 if arm == 'insT' else (M0+M1)/2)+K1).tocsr(); b = rho/dt*(M0@zp); l = L0 | L1; l[g] = False; l = np.flatnonzero(l); z1 = np.zeros(P.N); z1[P.og+3*mv:P.og+3*mv+2] = ramp((i+1)*dt)[1]*DIR
    C = rho*W if W is not None and (arm in ('inside', 'insT') or arm[:4] == 'iter') else None; it = 0
    if arm in ('inside', 'insT') and C is not None: Q = (A+C).tocsr(); q = Q[l][:, l]; z1[l] = usolve(q+EPS*sp.diags(q.diagonal()), b[l]-Q[l]@z1); F = Q[g]@z1-b[g]
    else:
        f = solver(A[l][:, l]); base = z1.copy(); y = z.copy()
        for it in range(int(arm[4:]) if arm[:4] == 'iter' and C is not None else 1):
            c = C@y if C is not None else 0*b; z1 = base.copy(); z1[l] = f((b-c)[l]-A[l]@base); e = np.sqrt(abs((z1-y)@(M1@(z1-y))/(z1@(M1@z1)))); y = z1.copy()
            if e < 1e-6: break
        f.free(); F = A[g]@z1-b[g]+(c[g] if C is not None else 0); it = it+e
    F = F+FT; s = z1-zp; loss = rho/2*(s@(M0@s)); z1[~L1] = 0
    E1 = rho/2*(z1@(M1@z1)); w = dt*(F@z1[g]); d = dt*(z1@(K1@z1)); out.append(np.r_[(i+1)*dt, F, np.zeros(6-len(F)), E1, w, d, loss, keep, E1-E0-w+d+loss, E1-E0-w, L0.sum(), L1.sum()]); print(' '.join('%.6g' % x for x in out[-1]), 'it %.3g' % it, '| %.0f s' % (time.time()-T0), flush=True)
    z, M0, K0, L0, E0 = z1, M1, K1, L1, E1
form += 'T'+os.environ['TH'] if 'TH' in os.environ else ''
np.save(('g' if ONE else 'm')+'_%s_%d_%d_%g_q%d%d%d_%g_%s_%g.npy' % (form, nt, ne, h, qr, ql, sub, dt, arm, rho), np.array(out))

print('worst residuals', {k: max([r for q, r in RES if q == k] or [0]) for k in ('fast', 'pivot')}, 'fast failed', sum(q == 'pivot' for q, r in RES), 'of', sum(q == 'fast' for q, r in RES))
