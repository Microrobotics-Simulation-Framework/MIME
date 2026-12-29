"""python clo.py OUT q,qp scene...: old plane form at a tiny gap: closing speed of the film under the push, and the same with functions struck out (rows factored, not squared)"""
from att import *
import pl
def qrs(r, x, w, lab, L):                          # rows R once, F
    s = r.sc; R = np.zeros((0, s.N)); F = np.zeros((s.N, len(L)))
    for q in np.array_split(np.arange(len(x)), max(1, len(x)//4000)):
        G = s.rows(x[q], lab[q]); gx, gy, xx, xy, yy = G[:5]; mu = np.full(len(q), s.mu)
        for i, b in enumerate(s.b): mu[lab[q] == i+1] = b.mu
        a = np.sqrt(w[q]*mu); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]).toarray(); R = np.r_[R, A]
        if len(R) > 2*s.N: R = la.qr(R, mode='r', check_finite=False)[0][:s.N]
        for j, (i, f) in enumerate(L):
            t = lab[q] == i+1
            if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
    return la.qr(R, mode='r', check_finite=False)[0][:s.N], F@r.T
def sol(R, F, P, delta=1e-12):
    A = P.T.dot(R.T).T; F = P.T@F; dg = np.sqrt((A**2).sum(0)); i = np.flatnonzero(dg > 1e-13*dg.max()); d = 1/dg[i]; U = la.qr(np.r_[A[:, i]*d, delta*np.eye(len(i))], mode='r', check_finite=False)[0][:len(i)]; y = la.solve_triangular(U, d[:, None]*F[i], trans='T'); c = np.zeros((A.shape[1], F.shape[1])); c[i] = d[:, None]*la.solve_triangular(U, y); return y.T@y, P@c
if __name__ == '__main__':
    q, qp = sys.argv[2].split(',')
    for t in sys.argv[3:]:
        t0 = time.time(); o = {}; r = build(t, o); L = lds(r); M = msh(r, t, o, float(qp), 1); x, w, lab = mpts(M, 5); R, F = qrs(r, x, w, lab, L); T = truth(r, t, o, L, float(q), 3); j = r.names.index('press'); t1 = time.time()
        d = dict(task=t, names=r.names, press=j, T=np.diag(T.P).tolist(), CT=T.C[:, j].tolist())
        for k, v in dict(none={}, own=pl.KIND['own'], short=pl.KIND['short'], room=pl.KIND['room'], all=pl.KIND['all']).items():
            P = pl.kinds(r.sc, **v); K, c = sol(R, F, P)
            def vel(y, lab=None): G = r.sc.rows(y, np.zeros(len(y), int) if lab is None else lab); return np.stack([G[1]@c, -(G[0]@c)], 1)
            d[k] = dict(P=np.diag(K).tolist(), C=close_(r, vel)[:, j].tolist(), n=P.shape[1])
        d['sec'] = [round(t1-t0), round(time.time()-t1)]; print(t, d['sec'], 'true close %.3g' % d['CT'][0], ' '.join('%s close/true %.3f push %.1f%%' % (k, d[k]['C'][0]/d['CT'][0], 100*d[k]['P'][j]/d['T'][j]-100) for k in ('none', 'own', 'short', 'room', 'all')), flush=True); open(sys.argv[1], 'a').write(json.dumps(d)+'\n')
