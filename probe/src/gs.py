"""The scorer's driver of the frozen carrying (path, balance, field, pull: frozen files; same order of work as gap.py): scenes of cs.py, feet and stuff written out at the scoring points.
python gs.py OUT.npz scene=close seed=1 n=2 h=1 hc=.25 laws=quad,share map=P spread=1e-4     map=M: the older middle map"""
import sys, json, time, numpy as np, balance as Ba, leanb as L, field as Fd, carry as Ca, pull, path, cs
a = dict(scene='close', seed='568651', n='2', h='1', hc='.25', laws='quad,share', map='P', spread='1e-4', nq='6', tol='1e-4', fq='12', bal='2', start='disc,smooth,even')
def main(out, kw):
    a.update(kw); sc = cs.scene(a['scene'], a['seed']); s_ = cs.times(sc, int(a['n'])); hc, D, nq, h = float(a['hc']), float(a['spread']), int(a['nq']), float(a['h']); poly = lambda q: cs.polys(sc, q); off = np.array([.37, .21]); t0 = time.time(); keys = [(s, l) for s in a['start'].split(',') for l in a['laws'].split(',')]; S0 = sc['start']; st = {k: S0[k[0]] for k in keys}
    F = Fd.Field(poly(sc['at'](0.)), hc, (0., 0.), nq); tot = {k: float(F.W@S0[k[0]](F.X)) for k in keys}; vol0 = float(F.W.sum()); old = F, {k: F.W for k in keys}, {k: S0[k[0]](F.X) for k in keys}; trail = []; o = {}; rows = []; stop = {}
    for i in range(len(s_)-1):
        q0, q1 = sc['at'](s_[i]), sc['at'](s_[i+1]); dt = s_[i+1]-s_[i]; qm = .5*(q0+q1); V = (q1-q0)/dt; S = L.Space(poly(qm), qm[:, :2], off, h, 0., nq=int(a['fq'])); C = S.solve(V.reshape(-1, 1))[0][:, 0]; info = {}; ta = time.time()
        g = pull.pulled(S, C, qm, sc['sh']); u = L.old(S, C, V)
        if a['map'] == 'P': foot = lambda X, g=g, q0=q0, V=V, dt=dt: path.follow(X, lambda X, t: g(X, q0+t*V, V), dt, 0., path.own(lambda t: poly(q0+t*V)), float(a['tol']))
        else: foot = lambda X, u=u, dt=dt: Ca.foot(X, u, dt)[0]
        trail.append(foot); G = Fd.Field(poly(q1), hc, (0., 0.), nq)
        try: X0 = foot(G.X)
        except path.Miss as e: stop['map'] = 'step %d: %s' % (i+1, e); print('STOP', stop, flush=True); break
        if a['map'] == 'P': info = dict(looks=path.follow.looks/len(G.X), most=float(path.follow.per.max()), level=path.follow.level, bad=int(g.gone))
        info['lost'] = int(sum((L.inpoly(X0, p) != (j == 0)).sum() for j, p in enumerate(poly(q0)))); nw = {}
        for k in list(keys):
            c = Ca.carry(dict(kind='mass', read=st[k]), X0)
            try:
                w, big = Ba.two(G.W, c, old[1][k], old[2][k]) if a['bal'] == '2' else (G.W, 0.); p, it, ps, ch = G.step(k[1], c, dt, D, W=w, trace=0.)
            except Exception as e: stop['/'.join(k)] = 'step %d: %s' % (i+1, e); keys.remove(k); print('STOP', k, i+1, e, flush=True); continue
            st[k] = G.value(k[1], p); v = st[k](G.X); nw[k] = w; r = dict(i=i+1, s=float(s_[i+1]), start=k[0], law=k[1], total=float(w@v)/tot[k]-1, plain=float(G.W@v)/tot[k]-1, raw=float(G.W@c)/tot[k]-1, lo=float(v.min()), hi=float(v.max()), wmin=float((w/G.W).min()), wmax=float((w/G.W).max()), wsum=float(w.sum())/vol0-1, it=it, **info); rows.append(r); print(' '.join('%s %s' % (z, '%.3g' % y if isinstance(y, float) else y) for z, y in r.items()), '| %.0f s' % (time.time()-t0), flush=True)
        old = G, nw, {k: st[k](G.X) for k in keys}
        if abs(s_[i+1]-1) < 1e-9 and sc['gap'](1.) > 0 or i == len(s_)-2:
            tag = 'end' if i == len(s_)-2 else 'mid'; X, w, g_ = cs.marks(sc, float(s_[i+1])); P = poly(q1); ok = np.all([L.inpoly(X, p) == (j == 0) for j, p in enumerate(P)], 0); Y = X[ok]
            try:
                Z = Y
                for f in trail[::-1]: Z = f(Z)
            except path.Miss as e: Z = np.full_like(Y, np.nan); stop['marks_'+tag] = str(e)
            o.update({tag+'_ok': ok, tag+'_foot': Z.astype(np.float32), **{tag+'_'+'_'.join(k): st[k](Y).astype(np.float32) for k in keys}})
    np.savez_compressed(out, **o, info=json.dumps(dict(args=a, rows=rows, stop=stop, sec=time.time()-t0)))
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))
