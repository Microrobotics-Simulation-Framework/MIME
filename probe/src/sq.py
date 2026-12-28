"""the squeeze-then-turn test for one form against stored mesh forces: python sq.py OUT TRUTH.jsonl a G0 G1 key=value..   (mw=0: the form unchanged)"""
import sys, json, numpy as np, iface, sc as S, leanc, mscene as ms
from iface import rect, scene
a, g0, g1 = map(float, sys.argv[3:6]); kw = {k: float(v) for k, v in (z.split('=') for z in sys.argv[6:])}; h = kw.pop('h', 1.); nk = int(kw.pop('nk', 3)); th = .41; nr, tx = np.array([-np.sin(th), np.cos(th)]), np.array([np.cos(th), np.sin(th)]); n = 5; v = (g0-g1)/n; off = np.array([.37, .21])
base = S.fix(iface.turned(scene('t', 't', S.W0(), [S.at(rect(-1, -.5, 1, .5), 3.3, g0)]), th, [3.3, 2.])); TR = {}
for l in open(sys.argv[2]):
    d = json.loads(l)
    if d.get('a') == a and abs(d.get('g1', 0)-g1) < 1e-12: TR[d['after']] = np.array(d['T'])[:, :2]
r = S.rng(3); room, B, _ = S.polys(base); XX = r.uniform(room.min(0), room.max(0), (900, 2)); XX = XX[ms.inpoly(XX, room) & (ms.segd(XX, B[0]) > .5) & ~ms.inpoly(XX, B[0])]
def step(i, after, w):
    q = np.r_[-nr, 0.] if i <= n else np.r_[tx, 0.]*after; p = -v*nr*min(i, n)+v*tx*after*max(i-n, 0); sc = iface.scene('t', 't', base['wall'], iface.placed(base, [[*p, 0.]])); room, B, ref = S.polys(sc)
    s = leanc.Space([room]+B, ref, off*h, h, a if i else 0., w=w, nk=nk, **kw, **({} if i else dict(Ls=leanc.lengths(h, a)))); C, f = s.solve(q, 1. if i else 0.); return f[:2, 0], leanc.old(s, C[:, 0], q[None]), s
w = None; F = []
for i in range(n+1):
    f, w, s = step(i, 1., w)
    if i: F.append(f)
o = dict(a=a, g1=g1, h=h, kw=kw, nk=nk, n=s.n, nnz=s.nnz, flow=w(XX).tolist())
for after in (1., 0.):
    G = list(F); u = w
    for i in range(n+1, 2*n+1): f, u, s = step(i, after, u); G.append(f)
    if after in TR: T = TR[after]; e = 100*np.hypot(*(np.array(G)-T).T)/np.hypot(*T.T); o['e%g' % after] = e.round(3).tolist(); print(a, g1, kw, 'after', after, 'error % each step', e.round(2).tolist(), flush=True)
    o['F%g' % after] = np.array(G).tolist()
open(sys.argv[1], 'a').write(json.dumps(o)+'\n')
