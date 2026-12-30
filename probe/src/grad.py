"""Exact slope of one step's forces with the place of body b (told speed kept), between rebuilds: the step itself is differentiated. Against differences on the same mesh, and on a mesh rebuilt first.
python grad.py OUT scene=... dt= T= ..."""
import sys, json, numpy as np, run, scn, rm
from rm import NOD, N5, D5, W5, MH, MP, DV, bary
def resid(m, k, X1, u, p):                         # element residuals; X1 may be complex. (speed rows, div at corners)
    M, S = m.M, m.S; Z = M.small(X1); Gb, A = bary(Z); rA = np.sqrt(A)[:, None, None]; dn1 = np.einsum('ni,eid->end', NOD, Z); dn = dn1-np.einsum('ni,eid->end', NOD, M.small()); w = (3*dn-m.d)/(2*m.dt) if k['o2'] else dn/m.dt; c = k['us']/rA-w; mu, ro = S['mu'], S['rho']; un = u[M.I].reshape(M.ns, 2, 6).transpose(0, 2, 1)
    G = np.einsum('qik,ekc->eqic', D5, Gb); g = np.einsum('eqic,eid->eqcd', G, un); sy = g+g.transpose(0, 1, 3, 2); cq = np.einsum('qi,eic->eqc', N5, c); uq = np.einsum('qi,eic->eqc', N5, un); W = A[:, None]*W5
    r = mu*np.einsum('eq,eqic,eqcd->eid', W, G, sy)+k['al']*ro*np.einsum('eq,qi,eqd->eid', W, N5, uq)+.5*ro*(np.einsum('eq,qi,eqd->eid', W, N5, np.einsum('eqc,eqcd->eqd', cq, g))-np.einsum('eq,eqic,eqc,eqd->eid', W, G, cq, uq))-ro*np.einsum('ij,ejd->eid', MH, k['hist'])*rA
    B = np.einsum('vik,ekd->evdi', DV, Gb).reshape(M.ns, 3, 12); return np.concatenate([r[..., 0], r[..., 1]], 1)-np.einsum('evi,ev->ei', B, p), np.einsum('evi,ei->ev', B, u[M.I])
def slope(m, b, way):                              # after m.step(commit=False) with keepit
    k = m.keep; M = m.M; q = k['q1'][b]; to = [M.X[v].copy() for v in M.bv]; dy = lambda x: np.zeros_like(x)+np.eye(2)[way] if way < 2 else np.stack([-(x-q[:2])[:, 1], (x-q[:2])[:, 0]], 1); to[b] = M.X[M.bv[b]]+dy(k['X1'][M.bv[b]]); dX = M.glide(to); e = 1e-30; r, dv = resid(m, k, k['X1']+1j*e*dX, m.u, m.p); f1, f2 = -r.imag/e, -dv.imag/e; n = 2*M.N; asm = lambda z: np.bincount(M.I.ravel(), z.ravel(), n)
    du = np.zeros(n); V = k['V1'][b]
    if way == 2: v = M.bn[b]; y = dy(k['XN'][v]); du[v] = -V[2]*y[:, 1]; du[v+M.N] = V[2]*y[:, 0]
    ps = np.zeros((M.ns, 3)); wt = k['pen']*k['A'][:, None]; F = asm(f1); last = np.inf
    for it in range(30):
        g = np.einsum('evi,ei->ev', k['B'], du[M.I])-f2; R = F-asm(np.einsum('eij,ej->ei', k['K'], du[M.I])-np.einsum('evi,ev->ei', k['B'], ps+wt*(f2@MP))); z = np.zeros(n); z[M.free] = k['sol'](R[M.free][:, None])[:, 0]; du += z; g = np.einsum('evi,ei->ev', k['B'], du[M.I])-f2; ps -= wt*(g@MP); t = abs(z).max()/abs(du).max()
        if it and (t < 1e-9 or (it > 2 and t > .5*last)): break
        last = t
    g = np.einsum('evi,ei->ev', k['B'], du[M.I])-f2; dR = asm(np.einsum('eij,ej->ei', k['K'], du[M.I])-np.einsum('evi,ev->ei', k['B'], ps+wt*((g+f2)@MP)))-F; R0 = asm(resid(m, k, k['X1'], m.u, m.p)[0]); o = []
    for i, v in enumerate(M.bn):
        y = k['XN'][v]-k['q1'][i, :2]; o += [-dR[v].sum(), -dR[v+M.N].sum(), -(y[:, 0]@dR[v+M.N]-y[:, 1]@dR[v])]
        if i == b and way == 2: d = dy(k['XN'][v]); o[-1] -= d[:, 0]@R0[v+M.N]-d[:, 1]@R0[v]
    return np.array(o)
if __name__ == '__main__':
    a = dict(z.split('=') for z in sys.argv[2:]); S = scn.scene(a.pop('scene'), a); dt, T = float(a.pop('dt')), float(a.pop('T')); f = float(a.pop('f', 1)); geo = {z[2:]: float(a[z]) for z in a if z.startswith('g_')}; m = run.March(S, dt, f=f, geo=geo, jit=.2)
    for i in range(int(round(T/dt))): m.step()
    m.keepit = True; q1 = np.array(S['pose'](m.t+dt), float).reshape(-1, 3); out = []; F0 = np.array(m.step(commit=False, q1=q1)['F']); G = [slope(m, 0, w) for w in range(3)]; m.keep['sol'].free(); m.keepit = False; print('force', F0.round(4).tolist())
    def at(w, e): q = q1.copy(); q[0, w] += e; return np.array(m.step(commit=False, q1=q)['F'])
    for w in range(3):
        row = dict(way=w, exact=G[w].tolist(), F=F0.tolist()); print('way', w, 'exact', G[w].round(5).tolist())
        for e in (1e-2, 1e-3, 1e-4): d = (at(w, e)-at(w, -e))/(2*e); row['d%g' % e] = d.tolist(); print('   step %g' % e, d.round(5).tolist(), 'off %.1e' % (abs(d-G[w]).max()/abs(G[w]).max()), flush=True)
        out.append(row)
    m.rebuild(); m.keepit = True; F1 = np.array(m.step(commit=False, q1=q1)['F']); print('rebuilt: force shift', (F1-F0).round(5).tolist())
    for w in range(3): g = slope(m, 0, w); out[w]['rebuilt'] = g.tolist(); print('way', w, 'rebuilt', g.round(5).tolist(), 'off %.1e' % (abs(g-G[w]).max()/abs(G[w]).max()))
    json.dump(dict(rows=out, shift=(F1-F0).tolist(), ns=m.M.ns), open(sys.argv[1], 'w'))
