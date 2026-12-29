"""One solve, stiff pose: mu over heights.   python still.py key=value"""
import sys, json, copy, time, numpy as np, scene3 as sc, cases, march3, unseen
from march3 import March, Place, ST, SP
kv = dict(v.split('=', 1) for v in sys.argv[1:]); ev = lambda k, d: eval(kv[k]) if k in kv else d
o = cases.get('wall'); tilt = ev('tilt', .348); x = ev('x', 3.9); zs = ev('z', [1.216, 1.205, 1.193]); T = .0375; al = o['rho'] / (T / 2); G = o['G']; Q = np.array(sc.roty(tilt)); deep = ev('deep', 0); lifts = ev('lifts', (1e-10,)); n = ev('n', 5); out = []
b = sc.box('block', 1, (3.87, 3., 3.), o['h'], Q.tolist()); M = March(dict(name='block', room=list(cases.ROOM), bodies=[b]), [G], o['rho'], [1.], h=ev('h', 1.), near=ev('near', (.05, .15)), n=n, nr=n); m0 = M.m; Rr = m0.rest(n + 1); side = m0.side; R0 = m0.rest(n); side0 = m0.side; print('stored points', len(M.x), flush=True)
def data_of(pts):
    def data(b, e):
        w = pts[b][1][e]; lab = pts[b][2]; nq = len(w); c = T / 2 * G * 1. if lab else 1.; return w[:, None, None]**.5 * np.r_[c**.5 * ST, al**.5 * SP], np.zeros((nq, 12))
    return data
def gpt(x, z):                                     # the other layout: r7gpt's rule (bodies' and room's points handed over smoothly, also at walls)
    import lay
    q = lay.Model(dict(name='block', room=list(cases.ROOM), bodies=[sc.box('block', 1, (x, 3., z), o['h'], Q.tolist())], loads={}, al=0.), ev('h', 1.), .5 * ev('h', 1.), ev('near', (.05, .15)), ev('h', 1.), wall=False); r = []
    for X, w, lab in q.pieces(n, n):
        w = 2 * w; w = np.where(w > 1e-15, w, 0); X = np.clip(X, 0, q.room)
        for l in (0, 1):
            j = (lab == l) & (w.max(1) > 0)
            for i in np.array_split(np.flatnonzero(j), max(1, j.sum() * w.shape[1] // 6000)):
                if len(i): r.append((X[i], w[i], l))
    return r
for z in zs:
    m = copy.copy(m0); m.al = al; m.bd = [copy.copy(v).place(np.array([x, 3., z]), Q) for v in m0.bd]
    for v in m.bd: v.last = None
    a = copy.copy(m); a.side = side0; a.deep = deep; pts = a.cloud(R0, n) if not ev('gpt', 0) else gpt(x, z); r = copy.copy(m); r.side = side; r.deep = ev('rdeep', 8); ref = r.cloud(Rr, n + 1); print('z %.4f' % z, 'points', sum(p[1].size for p in pts), sum(p[1].size for p in ref), 'volume', *['%.6f' % (sum(p[1].sum() for p in q) / m.room.prod()) for q in (pts, ref)], flush=True)
    for q in unseen.compare(m, pts, data_of(pts), ref, data_of(ref), lifts): q['z'] = z; q.update(unseen.where(m, q.pop('vec'), ref, al)); print('   ', {k: q[k] for k in ('centre', 'past', 'spread', 'below', 'fam')}, flush=True); out.append(q); json.dump(dict(args=sys.argv[1:], rows=out), open('out/%s.json' % kv.get('tag', 'still'), 'w'))
