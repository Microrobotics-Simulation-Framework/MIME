"""where along the outline is the speed wrong? worst load"""
import sys, numpy as np, mscene as ms, mref, srun, mform_srf as m, mform_r6uni as u
sc = srun.get(sys.argv[1]); R = mref.solve(sc, .5) ; b = sc['bodies'][0]; P = np.array(b['poly']); o = {'jets': m.solve(sc, 1.), 'uni': u.solve(sc, 1.)}; j = int(sys.argv[2]); print({k: np.round(100*(np.diag(v.P)/np.diag(R.P)-1), 2).tolist() for k, v in o.items()})
for a, c in zip(P, np.roll(P, -1, 0)):
    L = np.hypot(*(c-a)); t = (c-a)/L; n = np.array([t[1], -t[0]]); s = (.5-.5*np.cos(np.pi*np.linspace(0, 1, 27 if L > .5 else 4)))*L; s[0] = 1e-3*L; s[-1] *= .999; X = a+s[:, None]*t+1e-7*n; f = [x.flow(X)[j] for x in (R, *o.values())]
    print('side %.2f: s | true vt vn | jets-true vt vn | uni-true vt vn' % L)
    for i in range(len(s)): print('%.3f |' % s[i], *('%7.2f' % (1e4*x) for g in (f[0], f[1]-f[0], f[2]-f[0]) for x in (g[i]@t, g[i]@n)))
