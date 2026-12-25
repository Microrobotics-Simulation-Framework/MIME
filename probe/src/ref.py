"""Outside judge: the same body in plain world coordinates, positions and velocities, classical RK4 at a tiny step; first
Piola stress written out directly. No frame, no scaling, no means. Compares final places with cases.py runs."""
import sys, numpy as np
from sol import Mesh, cof
import cases
def rhs(m, x, mu, K, K1, Mi):
    G = m.grad(x); C = cof(G); J = np.einsum('cqij,cqij->cq', G, C) / m.dim; aw = m.a[:, None] * m.w
    jb = np.einsum('cq,cq,qm->cm', m.w, J - 1, m.phi) / m.vol[:, None]; p = K * jb @ m.phi.T + K1 * (1 - 1 / J)
    P = mu * (G - C / J[..., None, None]) + p[..., None, None] * C       # tr C/2 - ln det C/2 -> G - G^-T
    f = np.zeros_like(x); np.add.at(f, m.T, np.einsum('cq,cqij,cqaj->cai', aw, P, m.g)); return -Mi @ f
if __name__ == '__main__':
    for s in ' '.join(sys.argv[1:]).split(' / '):
        a = s.split(); case = a[0]; p = dict(cases.A)
        for kv in a[1:]:
            k, q = kv.split('='); p[k] = type(cases.A[k])(q) if not isinstance(cases.A[k], str) else q
        b = cases.make(case, p); m = b.me; x = b.world()[:, :m.dim]; v = b.vel()[:, :m.dim]; s2 = 1 / p['e']**2; Mi = np.linalg.inv(m.M)
        f = lambda x: rhs(m, x, s2, p['K'] * s2, p['K1'] * s2, Mi); fin = {}; tw = True
        for N in (int(p['ref']), 2 * int(p['ref'])):
            h = p['T'] / N; X, V = x.copy(), v.copy()
            for i in range(N):
                a1 = f(X); a2 = f(X + h / 2 * V); a3 = f(X + h / 2 * V + h * h / 4 * a1); a4 = f(X + h * V + h * h / 2 * a2)
                X, V = X + h * V + h * h / 6 * (a1 + a2 + a3), V + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            fin[N] = X
        nm = np.sqrt(m.m); d = lambda z: float(np.sqrt(abs(np.sum(z * (m.M @ z))))) / nm
        print(s, '| ref own diff %.2e' % d(fin[N] - fin[N // 2]))
        for h in [float(q) for q in p['h'].split(',')]:
            for sch in ('C', 'C2'):
                p['sch'] = sch; o, xx = cases.run(case, p, h); print('   ', sch, h, 'dist %.3e' % d(xx[:, :m.dim] - fin[N]), 'E %.5f' % o['E'], flush=True)
