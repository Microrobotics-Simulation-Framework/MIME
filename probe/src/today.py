"""today.py SCENE POINT STEP OUT room=old|even level=1: today's step (told rigid bodies, two passes) on the joined form, for the numbers of R11SKM only. Not part of the build."""
import sys, json, time, numpy as np, scipy.sparse as sp
import form as fo, solve as so, scene10 as sc, grid as gr
n, P, dt, out = sys.argv[1:5]; o = dict(z.split('=') for z in sys.argv[5:]); dt = float(dt); q2 = (.5-1/np.sqrt(12), .5+1/np.sqrt(12))
if o.get('room', 'old') == 'old':
    def room(W, H_, H, g=.6):
        def line(A): e = np.array([0, H/2, H/2*(2+g)]); m = A-2*e[-1]; k = max(int(round(m/H)), 1); return np.concatenate([e[:-1], e[-1]+m*np.arange(k)/k, (A-e)[::-1]])
        x, y = line(W), line(H_); return gr.Grid(np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2), gr.lattice(len(x)-1, len(y)-1))
    gr.room = room
fo.NUM['H'] = float(o.get('H', .25)); d = sc.load(n); rho = d['rho'][P]; pose, rate = sc.pose(d), sc.rate(d); F = fo.Form(d['room'], d['bodies'], rho, d['mu'], .025, float(o.get('level', 1))); T, N = F.told, F.n; x = x1 = np.zeros(N); t = 0.; M0 = F.mats(1, pose(0), rate(0))[1]; R = dict(scene=n, point=P, step=dt, options=o, t=[], force=[], amounts=N, end='done'); print(n, P, N, [(b.first, b.growth) for b in F.B[1:]], flush=True)
for k in range(int(round(d['T']/dt)) if 'steps' not in o else int(o['steps'])):
    w = time.time(); geo = [F.mats(1, pose(t+z*dt), rate(t+z*dt))[:2] for z in q2]; g1, M1, K1, _, _ = F.mats(3, pose(t+dt), rate(t+dt)); a, b = x, 2*x-x1; v0 = rate(t).ravel()
    for _ in range(2):
        S = []
        for (g, _m), z in zip(geo, q2): c = a+z*(b-a); c[T] = rate(t+z*dt).ravel(); S.append(F.carrying(g, c))
        Mb = (geo[0][1]+geo[1][1])/2; A, B, C, D = M0/2, Mb/2, -Mb/2, M1/2
        for s, z in zip(S, q2): A = A+dt/2*(1-z)**2*s; B = B+dt/2*z*(1-z)*s; C = C+dt/2*z*(1-z)*s; D = D+dt/2*z*z*s
        f = so.Solver(sp.bmat([[A, B], [C, D]], 'csr'), np.r_[T, T+N], False); y, r = f(np.r_[M0@x, 0*x], np.r_[v0, v0]); f.free(); a, b = y[:N], y[N:]
    f = so.Solver(M1+dt*K1, T); y, r2 = f(M1@b, rate(t+dt).ravel()); f.free(); F_ = (r[:len(T)]+r[len(T):]+r2)/dt; x1, x, M0 = x, y, M1; t += dt; R['t'].append(t); R['force'].append(F_.tolist()); R['worst'] = so.Solver.worst; R['again'] = so.Solver.again; json.dump(R, open(out, 'w')); print('%.3f' % t, F_, '%.1e' % so.Solver.worst, '%.1f s' % (time.time()-w), flush=True)
