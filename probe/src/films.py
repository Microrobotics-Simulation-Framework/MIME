"""films.py OUT 'scene=level kind=T h=1 gaps=.3,.1 lo=1 hi=2 nq=8' ...: work matrices"""
import sys, json, time
from calm import *
if __name__ == '__main__':
    D = []
    for q in sys.argv[2:]:
        a = dict(x.split('=') for x in q.split()); kw = dict(kind=a.get('kind', 'T'), lo=float(a.get('lo', 1)), hi=float(a.get('hi', 2)), nq=int(a.get('nq', 10)), kq=float(a.get('kq', .6)))
        for g in map(float, a['gaps'].split(',')):
            t = time.time(); P = Pose(scene(a['scene'], g), np.zeros(3), float(a.get('h', 1)), **kw); R = 2*P.solve(np.eye(3))
            r = dict(a=q, scene=a['scene'], gap=g, h=float(a.get('h', 1)), R=R.tolist(), res=P.res, unk=P.unk, rows=P.nrow, pts=len(P.w), sec=round(time.time()-t, 1), **{k: kw[k] for k in ('kind', 'lo', 'hi', 'nq')}); D.append(r); json.dump(D, open(sys.argv[1], 'w'))
            print(a['scene'], kw['kind'], kw['lo'], kw['hi'], r['h'], g, np.round(np.diag(R), 4), 'res %.1e unk %d rows %d pts %d %.1fs' % (P.res, P.unk, P.nrow, len(P.w), r['sec']), flush=True)
