"""python jud.py OUT scene ...: the builder's judge (plain triangles) against exactly volume-keeping ones, same outlines and loads, on two meshes of the strip kind"""
from con import *
import mine
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for t in sys.argv[2:]:
        r = build(t, 1., dict(gd='1000' if t[:4] == 'ring' else '100')); L = lds(r); T = np.eye(len(L))[:, :r.ns]; T = np.c_[T, np.stack([np.isin(np.arange(len(L)), np.arange(a, a+n)).astype(float) for a, n in r.multi], 1)] if r.multi else T; J = truth(r, L, .8, 4); R = [mine.Ref(msh(r, q, 2), [b.mu for b in r.sc.b], L, 3) for q in (1.4, .9)]; P = [T.T@z.P@T for z in R]; d = dict(task=t, names=r.names, judge=dp(J.P, P[1]).round(3).tolist(), jmix=mixt(J.P, P[1], r.ns), own=dp(P[0], P[1]).round(3).tolist(), ownm=mixt(P[0], P[1], r.ns), bad=R[1].bad); print(t, 'judge', dict(zip(d['names'], d['judge'])), d['jmix'], 'own', max(map(abs, d['own'])), d['ownm'], flush=True); out.write(json.dumps(d)+'\n'); out.flush()
