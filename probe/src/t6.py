"""march with inertia and transport. args: form nt ne h dt arm density"""
import sys, time, numpy as np
from g2 import *
form, nt, ne, h, dt, arm, rho = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6], float(sys.argv[7]); F3 = form == 'F3'; qr, ql, sub = [int(v) for v in sys.argv[8].split(',')] if len(sys.argv) > 8 else ((4, 5, 8) if F3 else (4, 5, 1))
P = Prob([Disc(RR, 1.2 if F3 else .2, nt, ne, b0=.2 if F3 else .5, grow=1.14 if F3 else 1.) for _ in 'ab'], h, form=form, sub=sub, qr=qr, ql=ql); T0 = time.time()
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)
pose = lambda t: pair(-.4+ramp(t)[0]); n = int(round(.9/dt)); z = np.zeros(P.N); K0, M0 = P.mats(pose(0.)); g = np.arange(P.og, P.N); L0 = P.live(M0); out = []; E0 = 0.
for i in range(n):
    p1 = pose((i+1)*dt); v = (ramp((i+1)*dt)[0]-ramp(i*dt)[0])/dt; zp = z.copy(); keep = 0.
    if arm != 'none' and i > 0:
        Ks, Ms, W = P.mats(pose(i*dt), [(0., 0., 0.), (v*TT[0], v*TT[1], 0.)], z, conv=arm != 'ride'); l = np.flatnonzero(L0); W = W[l][:, l]; m = M0[l][:, l]; m = m+EPS*sp.diags(m.diagonal())
        zp[l] = usolve(m, m@z[l]-dt*(W@z[l])) if arm == 'explicit' else usolve((m+dt/2*W).tocsr(), m@z[l]-dt/2*(W@z[l])); keep = rho/2*(zp@(M0@zp)-z@(M0@z))
    K1, M1 = P.mats(p1); L1 = P.live(M1, K1); A = (rho/dt*(M1 if arm == 'newmass' else (M0+M1)/2)+K1).tocsr(); b = rho/dt*(M0@zp); l = L0 | L1; l[g] = False; l = np.flatnonzero(l); z1 = np.zeros(P.N); z1[P.og+3:P.og+5] = ramp((i+1)*dt)[1]*TT
    f = solver(A[l][:, l]); z1[l] = f(b[l]-A[l]@z1); f.free(); F = (A[g]@z1-b[g]); s = z1-zp; loss = rho/2*(s@(M0@s)); z1[~L1] = 0
    E1 = rho/2*(z1@(M1@z1)); w = dt*(F@z1[g]); d = dt*(z1@(K1@z1)); out.append(np.r_[(i+1)*dt, F, E1, w, d, loss, keep, E1-E0-w+d+loss, E1-E0-w, L0.sum(), L1.sum()]); print(' '.join('%.6g' % x for x in out[-1]), '| %.0f s' % (time.time()-T0), flush=True)
    z, M0, L0, E0 = z1, M1, L1, E1
np.save('m_%s_%d_%d_%g_q%d%d%d_%g_%s_%g.npy' % (form, nt, ne, h, qr, ql, sub, dt, arm, rho), np.array(out))
