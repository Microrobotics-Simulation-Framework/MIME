"""python mktruth.py OUT scene:gap ... : whole power matrices of the fitted reference"""
from run import *
f = open(sys.argv[1], 'a')
for t in sys.argv[2:]:
    k, g = t.split(':')[:2]; bs = build(k, float(g), 1., {}); T = truth([b.o.poly() for b in bs], [1e6]*len(bs), fine=.3); f.write(json.dumps(dict(task=t, P=T.P.tolist(), own=float(np.abs(T.own).max())))+'\n'); f.flush(); print(t, T.own, flush=True)
