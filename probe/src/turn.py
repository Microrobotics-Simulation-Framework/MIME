"""a box closes its gap, then slides or stops; each code carries its own old flow. python turn.py OUT a G0 G1"""
import sys, json, numpy as np, iface, sc as S, tru, atl, leanb, zpot, zpot_space as zs, mscene as ms
from iface import rect, scene
a, g0, g1 = map(float, sys.argv[2:5]); th = .41; nr, tx = np.array([-np.sin(th), np.cos(th)]), np.array([np.cos(th), np.sin(th)]); n = 5; v = (g0-g1)/n; base = S.fix(iface.turned(scene('t', 't', S.W0(), [S.at(rect(-1, -.5, 1, .5), 3.3, g0)]), th, [3.3, 2.]))
def run(kind, h, after, off=np.array([.37, .21])):
    F, fl, w = [], [], None; p = np.zeros(2)
    for i in range(2*n+1):
        q = np.r_[-nr, 0.] if i <= n else np.r_[tx, 0.]*after                        # speed 1; a step is v long
        if i: p = p+v*q[:2]
        sc = iface.scene('t', 't', base['wall'], iface.placed(base, [[*p, 0.]])); room, B, ref = S.polys(sc); aa = a if i else 0.
        if kind == 'T': s = tru.T(room, B, ref, aa, h, w); f = s.F@np.r_[q, 1.]; w = s.flow(q)
        if kind[0] == 'B': s = leanb.Space([room]+B, ref, off*h, h, aa, w=w, nk=5 if kind == 'B5' else 3, **({} if i else dict(Ls=leanb.lengths(h, a)))); C, f = s.solve(q, 1. if i else 0.); f = f[:, 0]; w = leanb.old(s, C[:, 0], q[None])
        if kind == 'Z':
            G, fd, _ = atl.Zform(sc, h, off*h, aa, w, field=True); q1 = np.r_[q, 1.] if w else q; f = (G@q1)[:3]; fo = zpot.Field(fd[0], fd[1], fd[2]@q1[:, None], q[:, None])
            def w(X, fo=fo, room=room, B=B, ref=ref, q=q):
                o = np.zeros((len(X), 2)); i = ms.inpoly(X, B[0]); o[i] = np.stack([q[0]-q[2]*(X[i]-ref[0])[:, 1], q[1]+q[2]*(X[i]-ref[0])[:, 0]], 1); j = np.flatnonzero(zpot.kn.where(X, fo.sp.G.seg, fo.sp.G.circ) & ~i); o[j] = fo(X[j])[0, :2].T; return o
        F.append(f.tolist())
        if i == n: fl = w(XX)
    return np.array(F)[1:], fl
r = S.rng(3); room, B, _ = S.polys(base); XX = r.uniform(room.min(0), room.max(0), (900, 2)); XX = XX[ms.inpoly(XX, room) & (ms.segd(XX, B[0]) > .5) & ~ms.inpoly(XX, B[0])]
for after in (1., 0.):
    T, ft = run('T', 1., after); d = dict(a=a, g1=g1, after=after, T=T.tolist()); print('a', a, 'after', after, 'truth', T[:, :2].round(2).tolist())
    for k, h in (('T', 1.5), ('B', 1.), ('B', .5), ('B5', 1.), ('Z', 1.), ('Z', .5)): F, fl = run(k, h, after); e = 100*np.hypot(*(F-T)[:, :2].T)/np.hypot(*T[:, :2].T); d['%s%g' % (k, h)] = F.tolist(); print(k, h, 'error of force each step %', e.round(2).tolist(), 'room flow before the turn %.1f %%' % (100*np.sqrt(((fl-ft)**2).sum()/(ft**2).sum())), flush=True)
    open(sys.argv[1], 'a').write(json.dumps(d)+'\n')
