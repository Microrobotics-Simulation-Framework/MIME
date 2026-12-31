"""cnd.py SCENE cell eps...: condition of the last solve's matrix (functions scaled one by one), with the weak law of strength eps; conjugate-gradient steps to 1e-8 with that scaling"""
import sys; from det import *
name, cell = sys.argv[1], float(sys.argv[2]); kind, kw, L, rho, T, pose, rate = scene(name); s = build(kind, cell, L, rho, 2, kw); c = pose(.4); f0 = s.lists(c)[0]; al = s.alive; M, K = s.mats(c); W = weak(s, L)
for e in [float(v) for v in sys.argv[3:]]:
    f = f0[3:] if not e else np.r_[f0[f0 < 4 + s.nb][3:], 4 + s.nb + np.flatnonzero(~s.wall)]
    for nm, dt in (('step .05', .05), ('rest', None)):
        A = ((M + e * W[0]) / dt + K + e * W[1] if dt else K + e * W[1])[f][:, f]; k = np.flatnonzero(A.diagonal() > 0); A = A[k][:, k]; d = sp.diags(A.diagonal()**-.5); B = (d @ A @ d).tocsr(); h, l = cond(B); r = d @ (-(M[f][k][:, :3] / dt if dt else 0 * M[f][k][:, :3]) - K[f][k][:, :3]) @ np.array([1., 0, 0]); n = [0]
        def cb(_): n[0] += 1
        x, info = sla.cg(B, r, rtol=1e-8, maxiter=60000, callback=cb); print('##', name, cell, 'eps %g' % e, nm, 'unknowns', len(k), 'condition %.1e' % (h / l), 'cg', n[0], info, flush=True)
