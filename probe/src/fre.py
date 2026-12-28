"""free body in a closed plane room of viscous fluid (viscosity 1): step rules A (present), B (matter carries its speed), C (half, mirror, half).
python fre.py OUT key=value .."""
import sys, json, time, math, copy, numpy as np, leanb as L
a = dict(rule='A', room='5,4', body='plate', half='.8,.05', rho='1000', rb='1', dt='.03', n='12', U='.3,.15,2.4', c='2.5,2', th='.3', h='1', lm='', sub='1', nq='12', reach='2', back='1', start='slow', every='1', off='.37,.21', spec='', given='0')
def vec(t): return np.array([float(v) for v in t.split(',')])
def main(out, kw):
    a.update(kw); rule = a['rule']; hx, hy = vec(a['half']); rho, rb, dt, h = (float(a[k]) for k in ('rho', 'rb', 'dt', 'h')); n = int(a['n']); sub = int(a['sub']); W, H = vec(a['room']) if ',' in a['room'] else (0, 0)
    room = np.array([[0, 0], [W, 0], [W, H], [0, H]], float) if W else L.ring((float(a['room'])+.001,)*2, float(a['room'])); shape = L.ring((0, 0), hx) if a['body'] == 'disc' else np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]); ar = abs(L.area(shape)); q2 = np.roll(shape, -1, 0); cr = shape[:, 0]*q2[:, 1]-q2[:, 0]*shape[:, 1]; I2 = float((cr*((shape**2).sum(1)+(shape*q2).sum(1)+(q2**2).sum(1))).sum()/12); Mb = rb*rho*np.diag([ar, ar, abs(I2)])
    off = tuple(vec(a['off'])); Ls = L.lengths(h, rho/float(a['lm'] or dt)); opt = dict(nq=int(a['nq']), reach=float(a['reach']), Ls=Ls)
    def poly(q): c, s = math.cos(q[2]), math.sin(q[2]); return shape@np.array([[c, s], [-s, c]])+q[:2]
    def space(q, A, w): return L.Space([room, poly(q)], [q[:2]], off, h, A, w=w, **opt)
    def flow(S, C, q, U):
        """speed at any point at a time tau after the flow's own place: same numbers, the body moved on"""
        def f(X, tau):
            Z = copy.copy(S); p = q+tau*U; Z.P = [room, poly(p)]; Z.ref = p[:2].reshape(1, 2); Z.seg, Z.cur, Z.sgn = L.sides(Z.P); return L.old(Z, C, U.reshape(1, 3))(X)
        return f
    def back(X, f, tau):
        g = tau/sub
        for k in range(sub):
            t = tau-k*g; k1 = f(X, t); k2 = f(X-g/2*k1, t-g/2); k3 = f(X-g/2*k2, t-g/2); k4 = f(X-g*k3, t-g); X = X-g/6*(k1+2*k2+2*k3+k4)
        return X
    def step(S1, tau, wb, load=0.):
        """solve with the free body: matter's old speed is in S1; body's old speed wb"""
        x, F = S1.solve(np.eye(3)); y, f0 = S1.solve(np.zeros((3, 1)), 1.); R = F; U = wb.copy() if a['given'] == '1' else np.linalg.solve(R+Mb/tau, Mb@wb/tau-f0[:, 0]); C = x@U+y[:, 0]; K = .5*tau*C@(S1.M@C); Kw = tau*S1.c0; D = float(C@(S1.K@C)); return U, C, float(K), float(Kw), D, float(K+Kw-tau*S1.r@C), (R@U+f0[:, 0]).tolist()
    q = np.array([*vec(a['c']), float(a['th'])]); U = vec(a['U']); t0 = time.time(); res = dict(args=a, rows=[], Ls=Ls.tolist())
    S = space(q, rho, None); C = S.solve(U.reshape(3, 1))[0][:, 0]
    if a['start'] == 'slow': S0 = space(q, 0., None); C = S0.solve(U.reshape(3, 1))[0][:, 0]
    Kf = .5*float(C@(S.M@C)); Kb = .5*float(U@Mb@U); E0 = Kf+Kb; print('start', Kf, Kb, 'unknowns', S.n, 'points', S.npt, 'layers', Ls, round(time.time()-t0), 's', flush=True); old = flow(S, C, q, U); res['E0'] = E0
    for i in range(1, n+1):
        if rule in 'AB':
            q1 = q+dt*U; f = old; w = (lambda X: f(X, 0.)) if rule == 'A' else (lambda X: f(back(X, f, dt), 0.)); S1 = space(q1, rho/dt, w); U1, C1, K, Kw, D, Kd, F = step(S1, dt, U); Kb1 = .5*float(U1@Mb@U1); T = Kw-Kf; lost = Kd+.5*float((U1-U)@Mb@(U1-U)); W_ = D*dt
        else:
            g = dt/2; f = old; q1 = q+g*U; w1 = lambda X: f(back(X, f, g), 0.); S1 = space(q1, rho/g, w1); Um, Cm, K, Kw, D, Kd, F = step(S1, g, U); T = Kw-Kf; fm = flow(S1, Cm, q1, Um); Ur = 2*Um-U; W_ = D*dt
            def w2(X): Y = back(X, fm, g); return 2*fm(Y, 0.)-w1(Y)
            q1 = q1+g*Um; k = float(a['spec'] or 1e4); S1 = space(q1, k*rho/g, w2); U1, C1, K, Kw2, D, Kd, F2 = step(S1, g/k, Ur); Kb1 = .5*float(U1@Mb@U1); lost = Kd+.5*float((U1-Ur)@Mb@(U1-Ur))
        E = K+Kb1; r = dict(t=i*dt, q=q1.tolist(), U=U1.tolist(), F=F, Kf=K, Kb=Kb1, T=T/E0, rub=W_/E0, lost=lost/E0, dE=(E-Kf-Kb)/E0, E=E/E0); res['rows'].append(r); q, U, Kf, Kb = q1, U1, K, Kb1; old = flow(S1, C1, q, U)
        if i % int(a['every']) == 0 or i == n: print(i, 'E %.5f dE %+.2e T %+.2e rub %.2e lost %.2e' % (r['E'], r['dE'], r['T'], r['rub'], r['lost']), 'U', np.round(U, 4), 'F', np.round(F, 3), round(time.time()-t0), 's', flush=True); json.dump(res, open(out, 'w'))
        gap = min(np.min(poly(q)), np.min(np.array([W, H])-poly(q))) if W else 9
        if gap < .02: print('near the wall, stop'); break
    json.dump(res, open(out, 'w'))
main(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))
