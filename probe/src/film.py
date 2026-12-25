"""film.py: a solid falling and turning near the wall of a ball cavity, with inertia, step after step. Fluid at rest at first; the solid's place moves with the speed of the step before; no transport of the fluid by itself (unsteady Stokes flow with a moving wall)."""
import argparse, json, time, os, resource, numpy as np
ap = argparse.ArgumentParser(); A = ap.add_argument; A('--name'); A('--body', default='ball'); A('--rho', type=float, default=1.); A('--alpha', type=float, default=1.); A('--steps', type=int, default=60); A('--sub', type=int, default=1); A('--h', type=float, default=2.); A('--L', type=int, default=3); A('--m', type=float, default=3.); A('--gap', type=float, default=.1); A('--travel', type=float, default=.2); A('--seed', type=int, default=1); A('--full', type=int, default=1); A('--into', type=float, default=.25); A('--minutes', type=float, default=52); a = ap.parse_args()
import step; from step import Rig, Solid; nr = np.linalg.norm; os.makedirs('out', exist_ok=True); t0 = time.time()
g = np.random.default_rng(a.seed); cav = .5 * g.random(3); RC = 7.; hf = a.h / 2**a.L; dt0 = hf**2 / a.alpha; dt = dt0 / a.sub; beta = 1 / dt; d = g.standard_normal(3); d /= nr(d); t = np.cross(d, g.standard_normal(3)); t /= nr(t)      # viscosity 1, fluid density 1; alpha = density h_f^2 / (viscosity dt)
if a.body == 'ball': b = Solid(cav + (RC - 3 - a.gap) * d, [0, 0, 1.], 0., 3.)
else:
    u = t + .45 * d; u /= nr(u); r = 1.5; hl = 1.5; v = hl * u; dd = d; lo, hi = 0., 7.                            # one end near the wall
    for _ in range(80): s = (lo + hi) / 2; lo, hi = (s, hi) if nr(s * d + v) < RC - r - a.gap else (lo, s)
    b = Solid(cav + lo * d, u, hl, r)
f = np.zeros(6); f[:3] = t + a.into * d; f[:3] /= nr(f[:3]); rec = dict(vars(a), dt=dt, hf=hf, rows=[]); old = None; q = np.zeros(6); size = None; T0 = 0
q_old = q; ex = a.rho - 1.
for n in range(a.steps * a.sub):
    if time.time() - t0 > 60 * a.minutes: rec['cut'] = n; break
    nb = b.moved(q, dt) if n else b.moved(np.zeros(6), dt); gap, mid = nb.gap(cav, RC); o = dict(n=n, gap=gap)
    if gap <= 0: rec['touch'] = n; break
    rig = Rig(nb.ends(cav), [b.r, RC], mid, a.h, a.L, a.m, beta, old); rig.load(np.append(q, 1.)); o.update(leaves=rig.leaves, unknowns=rig.n, least=rig.least, sets=rig.nset, lost=rig.st.lost, off=[int(x) for k in rig.S.o for x in k], t_set=rig.t)
    if old is not None:
        kn = set(old.S.leaf); kk = set(rig.S.leaf); o['born'], o['dead'], o['levels'] = len(kk - kn), len(kn - kk), int(any((x != y).any() for x, y in zip(rig.S.o, old.S.o)) or rig.S.n != old.S.n)
    X, o['cold'] = rig.solve('zg')
    if old is not None and a.full:
        w = rig.carry(old); o['warm_rows'] = float((nr(rig.pj(rig.B @ w) - rig.G, axis=0)[:6] / nr(rig.G[:, :6], axis=0)).max()); v = w + rig.g.T(rig.pj(rig.G - rig.B @ w)); xw, o['warm1'] = rig.solve('zg', v, 1e-9); o['warm_diff'] = float((nr(rig.Dk(xw - X), axis=0) / np.maximum(nr(rig.Dk(X), axis=0), 1e-300)).max()); del xw
        _, o['warmA'] = rig.solve('zg', None, 1e-9, first=w); w2 = rig.relax(w); xb, o['warmB'] = rig.solve('zg', None, 1e-9, first=w2); o['warmB_diff'] = float((nr(rig.Dk(xb - X), axis=0) / np.maximum(nr(rig.Dk(X), axis=0), 1e-300)).max()); v = w2 + rig.g.T(rig.pj(rig.G - rig.B @ w2)); _, o['warmC'] = rig.solve('zg', v, 1e-9); del xb, v
        if n % 10 == 5: _, o['raw'] = rig.solve('zg', w, 1e-9, 30)
    if a.full and n % 4 == 0: _, o['tree'] = rig.solve('tree', None, 1e-9, 35)
    if a.full and n % 12 == 0: r0 = Rig(nb.ends(cav), [b.r, RC], mid, a.h, a.L, a.m, 0.); r0.G[:, 6] = 0; _, o['steady'] = r0.solve('zg', None, 1e-9); del r0
    rig.X = X; D = rig.E(X[:, :6]); o['sym'] = float(nr(D - D.T) / nr(D)); D = (D + D.T) / 2; Mn, Mo = ex * nb.own(), ex * b.own(); w = rig.w
    if n == 0: V0 = D - beta * 0; sc = a.travel * hf / dt0 / max(nr(np.linalg.solve(D - beta * rig.st.LL * 0 + Mn / dt, f)[:3]), 1e-300)      # first step's response sets nothing but the size of the force
    if n == 0:
        r0 = Rig(nb.ends(cav), [b.r, RC], mid, a.h, a.L, a.m, 0.); r0.G[:, 6] = 0; x0, _ = r0.solve('zg', None, 1e-9); f = f * a.travel * hf / dt0 / nr(np.linalg.solve(r0.E(x0[:, :6]), f)[:3]); rec['force'] = f.tolist(); del r0, x0
    LU = rig.F[:, 6]; cr = ex * b.cross(nb, q) if ex else np.zeros(6); rhs = f + beta * rig.st.LO @ w + cr / dt + X[:, :6].T @ LU; qn = np.linalg.solve(D + Mn / dt, rhs); U = X @ np.append(qn, 1.)
    c = rig.local(U).reshape(-1, 27, 3); uu = float((np.einsum('iab,ibd->iad', rig.st.Rm, c)**2).sum() + 2 * qn @ np.einsum('iad,iadr->r', c, rig.st.fm) + qn @ rig.st.LL @ qn); uo = float(np.einsum('iad,iadr->r', c, rig.st.fo) @ w + qn @ rig.st.LO @ w); oo = float(w @ rig.st.OO @ w)
    tot = float(qn @ rig.D0 @ qn - 2 * qn @ (rig.F[:, :6].T @ U) + (rig.Dk(U)**2).sum()); diss = tot - beta * uu; En = .5 * uu + .5 * qn @ Mn @ qn; Eo = .5 * oo + .5 * q @ Mo @ q; QQ = uu - 2 * uo + oo + qn @ Mn @ qn - 2 * qn @ cr + q @ Mo @ q; work = dt * f @ qn
    o.update(E=En, Eold=Eo, Eprev=rec['rows'][-1]['E'] if n else 0., work=work, diss=dt * diss, Q=QQ, ledger=(En - Eo - work + dt * diss + QQ / 2) / max(work, En, 1e-300), q=qn.tolist(), c=nb.c.tolist(), u=nb.u.tolist(), push=(b.vol() * a.rho * (qn - q)[:3] / dt - f[:3]).tolist(), wall=time.time() - t0)
    old, b, q = rig, nb, qn; rig.M = None if False else rig.M; rec['rows'].append(o); rig.M.lev = rig.M.lev[:1]; rig.g = None
    rec['rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(rec, open('out/%s.json' % a.name, 'w'))
    k = lambda z: (o[z]['k8'], o[z]['k9'], '%.0e' % o[z]['last']) if z in o else '-'
    print(n, 'gap %.3f' % gap, 'n', rig.n, 'born', o.get('born'), o.get('dead'), o.get('levels'), 'least %.0e' % rig.least, 'cold', k('cold'), 'warm', k('warm1'), 'A', k('warmA'), 'B', k('warmB'), 'C', k('warmC'), 'raw', k('raw'), 'tree', k('tree'), 'steady', k('steady'), 'E %.4e up %.1e read %.1e ledger %.1e' % (En, En - o['Eprev'] - work, Eo - o['Eprev'], o['ledger']), 'q', np.round(qn[:3], 5), 'set %.0f wall %.0f' % (rig.t, time.time() - t0), flush=True)
print('done')
