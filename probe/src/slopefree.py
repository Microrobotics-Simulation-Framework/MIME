"""slopefree.py: an add-on after the freeze. The exact slope of a run of FREE rigid bodies: places and speeds by a start place or the push's size. Every step's end place is a balance, so its slope is a small linear system (implicit function), one row a place. Uses slope.py; only reads the frozen files."""
import json, sys, time, argparse, numpy as np, scipy.sparse as sp
import march, step as st, free as fr, slope as sl
def run(d, rho, dt, H, steps, by, body=0, hard=False, shift=0., slope=True):
    """by: 'x', 'y', 'turn' (start place of a body) or 'push' (1 + number times the push) -> places, speeds, their slopes (steps, bodies, 3), seconds"""
    nb = len(d['bodies']); q0 = np.array(d['q0'], float); e = np.zeros_like(q0); told = np.zeros(nb, bool); mv = d['move']; push = np.array(mv['push_per_density'], float)*rho; Tp = mv['push_time']; w = 0.
    if by == 'push': w = 1.
    else: e[body, ('x', 'y', 'turn').index(by)] = 1
    q0 = q0+shift*e; I = lambda t: (lambda z: Tp*(3*z*z-2*z**3))(min(max(t/Tp, 0.), 1.)); F = march.build(d, H, rho, dens=mv['density_ratio'], hard=hard); S = st.Sim(F, q0, told); z = S.z[:, 1:].ravel(); n = S.n; m = 3*nb; out = [[], [], [], []]; sec = [0., 0.]; most = 0.
    def load(f): o = np.zeros(n); o[S.z[:, 1:]] = f; return o
    S.load = load; E = np.eye(m); geo = lambda v: [(lambda a, b: (a[0]+b[0], a[1]+b[1]))(sl.mats(F, sl.pieces(F, v, E[j])), sl.weak(F, v, E[j])) for j in range(m)]; mix = lambda L, a: sum((a[j]*L[j] for j in range(m) if a[j]), sp.csr_matrix((n, n)))
    if slope: dq0 = e.ravel(); dx0 = np.zeros(n); dold = np.zeros(n); G0 = geo(q0.ravel()); dM0, dK0 = (mix([g[i] for g in G0], dq0) for i in (0, 1))
    for k in range(steps):
        t0 = k*dt; f = push*(I(t0+dt)-I(t0))/dt; e0, x0, old = S.end, S.x, S.old; t = time.time(); fr.balance(S, d, dt, t0, f*(1+shift*w), told, lambda t: q0, lambda t: 0*q0, print); x, n1 = S.next[0], S.next[3]; v0, v1 = e0['v'], n1['v']; sec[0] += time.time()-t
        if slope:
            t = time.time(); V = (v1-v0)/dt; g1 = geo(v1); dirs = [(dq0, np.zeros(m), dx0, dold, 1.)]+[(np.zeros(m), E[j], np.zeros(n), np.zeros(n), 0.) for j in range(m)]; nd = len(dirs); M0, M1 = e0['M'], n1['M']; dM0_ = [dM0]+[None]*m; dM1_ = [None]+[g[0] for g in g1]; dK1_ = [None]+[g[1] for g in g1]; dK0_ = [dK0]+[None]*m; O = sp.csr_matrix((n, n)); nz = lambda A: O if A is None else A
            y0, y1 = x0, 2*x0-old; dy0 = [a[2] for a in dirs]; dy1 = [2*a[2]-a[3] for a in dirs]; G = []
            for g in st.GT: v = v0+g*(v1-v0); P = F.pieces(v); G.append((g, v, P, F.weak(v)[0]+S.I, [sl.pieces(F, v, E[j]) for j in range(m)], [sl.weak(F, v, E[j])[0] for j in range(m)]))
            for _ in range(S.passes):
                aa, ab, ba, bb = M0/2, 0, 0, M1/2; dA = [[nz(dM0_[i])/2, O, O, nz(dM1_[i])/2] for i in range(nd)]
                for g, v, P, we, Pc, dw in G:
                    c = y0+g*(y1-y0); c[z] = V; M, N = F.mats(P, V, c); M = M+we; L = [sl.mats(F, Pc[j], V, c) for j in range(m)]; s = (N-N.T)/2*dt; aa = aa+(1-g)**2/2*s; ab = ab+M/4+g*(1-g)/2*s; ba = ba-M/4+g*(1-g)/2*s; bb = bb+g*g/2*s
                    for i, (a0, a1, _a, _b, _c) in enumerate(dirs):
                        a = (1-g)*a0+g*a1; dV = (a1-a0)/dt; dc = dy0[i]+g*(dy1[i]-dy0[i]); dc[z] = dV; dM = mix([L[j][0]+dw[j] for j in range(m)], a); dN = mix([l[1] for l in L], a)+F.mats(P, dV, dc)[1]; s = (dN-dN.T)/2*dt; q = dA[i]; dA[i] = [q[0]+(1-g)**2/2*s, q[1]+dM/4+g*(1-g)/2*s, q[2]-dM/4+g*(1-g)/2*s, q[3]+g*g/2*s]
                D = st.Direct(sp.bmat([[aa, ab], [ba, bb]], format='csr'), False); Y = D(np.r_[M0@x0, np.zeros(n)]); R = np.stack([np.r_[M0@dirs[i][2]+nz(dM0_[i])@x0, np.zeros(n)]-np.r_[dA[i][0]@Y[:n]+dA[i][1]@Y[n:], dA[i][2]@Y[:n]+dA[i][3]@Y[n:]] for i in range(nd)], 1); dY = D(R); D.free(); y0, y1 = Y[:n], Y[n:]; dy0, dy1 = list(dY[:n].T), list(dY[n:].T)
            K0, K1 = e0['K'], n1['K']; c_ = S.z[:, 0]; kz = len(c_); C0, C1 = K0[:, c_].toarray(), K1[:, c_].toarray(); E0, E1 = np.linalg.inv(C0[c_]), np.linalg.inv(C1[c_]); U = np.concatenate([C0, C1], 1); J = np.concatenate([E0, -E1]); P_ = np.eye(2*kz)[:, :kz]; Q = J@C0[c_]@J.T-J@P_.T-P_@J.T; A = (M1+dt/2*(K0+K1)).tocsr(); D = st.Direct(A, True); Z = D(U); Ci = np.linalg.inv(np.eye(2*kz)+dt/2*Q@(U.T@Z))@(dt/2*Q); sol = lambda h: (lambda u: u-Z@(Ci@(U.T@u)))(D(h)); full = lambda h: (lambda u: u+sol(h-A@u-dt/2*U@(Q@(U.T@u))))(sol(h)); x_ = full(M1@y1+dt*load(f*(1+shift*w))); most = max(most, abs(x_-x)[z].max()/max(abs(x[z]).max(), 1e-300)); H_ = []
            for i in range(nd):
                a, b = nz(dK0_[i]), nz(dK1_[i]); dC0, dC1 = a[:, c_].toarray(), b[:, c_].toarray(); dU = np.concatenate([dC0, dC1], 1); dJ = np.concatenate([-E0@dC0[c_]@E0, E1@dC1[c_]@E1]); dQ = dJ@C0[c_]@J.T+J@dC0[c_]@J.T+J@C0[c_]@dJ.T-dJ@P_.T-P_@dJ.T; u = U.T@x_
                H_.append(M1@dy1[i]+nz(dM1_[i])@(y1-x_)+dt*dirs[i][4]*w*load(f)-dt/2*(a@x_+b@x_+dU@(Q@u)+U@(dQ@u)+U@(Q@(dU.T@x_))))
            X = full(np.stack(H_, 1)); D.free(); dq1 = np.linalg.solve(np.eye(m)-dt*X[z, 1:], dq0+dt*X[z, 0]); dx1 = X@np.r_[1., dq1]; dM0, dK0 = (mix([g[i] for g in g1], dq1) for i in (0, 1)); dold, dx0, dq0 = dx0, dx1, dq1; out[2].append(dq1.reshape(-1, 3)); out[3].append(dx1[S.z[:, 1:]]); sec[1] += time.time()-t
        S.accept(); out[0].append(v1.reshape(-1, 3)); out[1].append(S.x[S.z[:, 1:]])
    return [np.array(o) for o in out], sec, most
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('--point', default='FLAGSHIP'); a.add_argument('--by', default='x'); a.add_argument('--body', type=int, default=0); a.add_argument('--steps', type=int, default=6); a.add_argument('--dt', type=float, default=.05); a.add_argument('--H', type=float, default=.25); a.add_argument('--h', default='1e-3,1e-4'); a.add_argument('--out', default='out.json'); s = a.parse_args(); fn, _, n = s.scene.partition(':'); d = json.load(open(fn))[n]; k = dict(d=d, rho=d['rho'][s.point], dt=s.dt, H=s.H, steps=s.steps, by=s.by, body=s.body, hard=s.point == 'HARD'); show = lambda q: np.array2string(np.ravel(q), precision=9, max_line_width=250)
    (q, V, g, G), sec, most = run(**k); print('%s by %s, %d steps: the run %.0f s, the slope %.0f s; own solve against the frozen one %.1e' % (n, s.by, s.steps, *sec, most)); print('place', show(q[-1]), 'slope', show(g[-1])); print('speed', show(V[-1]), 'slope', show(G[-1]), flush=True); o = dict(vars(s), q=q.tolist(), V=V.tolist(), dq=g.tolist(), dV=G.tolist(), sec=sec, diff={})
    for h in [float(x) for x in s.h.split(',') if x]: A, B = (run(**k, slope=False, shift=x)[0] for x in (h, -h)); D = [(A[i]-B[i])/2/h for i in (0, 1)]; o['diff'][str(h)] = [x.tolist() for x in D]; print('differences %.0e: place %s off %s %% | speed %s off %s %%' % (h, show(D[0][-1]), np.array2string(100*(D[0][-1]-g[-1]).ravel()/abs(g[-1]).max(), precision=2), show(D[1][-1]), np.array2string(100*(D[1][-1]-G[-1]).ravel()/abs(G[-1]).max(), precision=2)), flush=True)
    json.dump(o, open(s.out, 'w'))
