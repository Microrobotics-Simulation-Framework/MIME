"""a box closes its gap in 5 steps, then slides or stops: where does the force error of the next steps come from? python dia.py OUT a G0 G1 [dry]"""
import sys, json, numpy as np, iface, sc as S, leanb, mscene as ms
from iface import rect, scene
a, g0, g1 = map(float, sys.argv[2:5]); dry = len(sys.argv) > 5; th = .41; nr, tx = np.array([-np.sin(th), np.cos(th)]), np.array([np.cos(th), np.sin(th)]); n = 5; v = (g0-g1)/n; off = np.array([.37, .21])
base = S.fix(iface.turned(scene('t', 't', S.W0(), [S.at(rect(-1, -.5, 1, .5), 3.3, g0)]), th, [3.3, 2.]))
def geo(i, after):
    p = -v*nr*min(i, n)+v*tx*after*max(i-n, 0); sc = iface.scene('t', 't', base['wall'], iface.placed(base, [[*p, 0.]])); return S.polys(sc)
def mot(i, after): return np.r_[-nr, 0.] if i <= n else np.r_[tx, 0.]*after
def bstep(i, after, w, h=1.):
    room, B, ref = geo(i, after); q = mot(i, after); s = leanb.Space([room]+B, ref, off*h, h, a if i else 0., w=w, **({} if i else dict(Ls=leanb.lengths(h, a)))); C, f = s.solve(q, 1. if i else 0.); return f[:2, 0], leanb.old(s, C[:, 0], q[None]), s
if dry:
    def tstep(i, after, w): return bstep(i, after, w, .5)[:2]
else:
    import tru
    def tstep(i, after, w): room, B, ref = geo(i, after); q = mot(i, after); s = tru.T(room, B, ref, a if i else 0., 1., w); return (s.F@np.r_[q, 1.])[:2], s.flow(q)
pc = lambda e, t: round(100*float(np.hypot(*e)/np.hypot(*t)), 2)
wt = wb = None
for i in range(n+1): ft, wt = tstep(i, 1., wt); fb, wb, _ = bstep(i, 1., wb); print('step', i, 'truth', ft.round(1).tolist(), 'form error %', pc(fb-ft, ft), flush=True)
for after in (1., 0.):
    d = dict(a=a, g1=g1, after=after); t6, wt6 = tstep(6, after, wt); t7, wt7 = tstep(7, after, wt6); d['truth'] = [t6.tolist(), t7.tolist()]
    b6, wb6, _ = bstep(6, after, wb); b7, _, s7 = bstep(7, after, wb6); d['A'] = [pc(b6-t6, t6), pc(b7-t7, t7)]; d['A_abs'] = (b7-t7).tolist()
    c6, wc6, _ = bstep(6, after, wt); c7 = bstep(7, after, wc6)[0]; d['B'] = [pc(c6-t6, t6), pc(c7-t7, t7)]
    e7 = bstep(7, after, wt6)[0]; d['C'] = pc(e7-t7, t7); d['C_abs'] = (e7-t7).tolist()
    room, Bd, ref = geo(7, after); X, W = s7.pts; x = (X-ref[0])@tx; y = (X-ref[0])@nr; r = np.minimum(np.hypot(x-1, y+.5), np.hypot(x+1, y+.5)); film = (abs(x) < 1) & (y < -.5); near = np.minimum(ms.segd(X, Bd[0]), ms.segd(X, room)) < .25
    def reg(X):
        x = (X-ref[0])@tx; y = (X-ref[0])@nr; r = np.minimum(np.hypot(x-1, y+.5), np.hypot(x+1, y+.5)); film = (abs(x) < 1) & (y < -.5); near = np.minimum(ms.segd(X, Bd[0]), ms.segd(X, room)) < .25
        return np.where(film, 0, np.where(r < .1, 1, np.where(r < .5, 2, np.where(near, 3, 4))))
    k = reg(X); dw = wb6(X)-wt6(X); wT = wt6(X); d['flow_err2'] = [float(a*(W[k == j, None]*dw[k == j]**2).sum()) for j in range(5)]; d['flow2'] = [float(a*(W[k == j, None]*wT[k == j]**2).sum()) for j in range(5)]; d['D'] = []; d['D_abs'] = []
    for j in range(5):
        def w(X, j=j): o = wt6(X); m = reg(X) == j; o[m] = wb6(X[m]); return o
        f = bstep(7, after, w)[0]; d['D_abs'].append((f-e7).tolist()); d['D'].append(pc(f-e7, t7))
    d['sum_check'] = pc(np.sum(d['D_abs'], 0)-(b7-e7), b7-e7); d['normal_tangent_A'] = [float((b7-t7)@nr), float((b7-t7)@tx)]
    print(json.dumps(d), flush=True); open(sys.argv[1], 'a').write(json.dumps(d)+'\n')
