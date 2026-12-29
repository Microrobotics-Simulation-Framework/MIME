"""cost of reading a flow: one read of the frozen code by parts, lots of 27 and of 8000 points"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import time, numpy as np, run, scenes, quick, rule, travel, sys
from lean import lengths, least, Room
s=run.scene(sys.argv[1]); s["soft"]=True; r=s["room"]; room=Room(r["lo"],r["hi"]); b=run.solid(s,.2); g=.375*s["dt"]
m=rule.March(room,b,1.,mu=1.,rho=s["rho"],fields="ap",ntet=2,n=3,reach=1.5,gs=2,tensor=2,inward=True,rise=4,ends=True,layers=lengths(1.,s["rho"]/g,1.,least=least(b,1.)),workers=1)
S=m.space; G=np.random.default_rng(1); x=G.normal(size=S.n)*.1; print("room",room.lo,room.hi,"layers",m.arg["layers"],"far",S.far,"nf",S.nf)
def pts(n,near):
    X=room.lo+G.random((n*8,3))*(room.hi-room.lo); d=b.dist(X)[0]; X=X[~b.inside(X)&((d<S.far)==near)]
    while len(X)<n: Y=room.lo+G.random((n*8,3))*(room.hi-room.lo); d=b.dist(Y)[0]; X=np.r_[X,Y[~b.inside(Y)&((d<S.far)==near)]]
    return X[:n]
S.look(pts(100,True),x); S.pulled(pts(100,True),x,np.zeros((S.nf,6)),b.at(b.c+.01,b.R),x[-6:])
for near in (True,False):
    for n in (27,8000):
        X=pts(n,near); k=max(1,8000//n)
        t=time.perf_counter()
        for _ in range(k): S.look(X,x)
        a=time.perf_counter()-t; t=time.perf_counter()
        for _ in range(k): S.scal(X,True)
        c=time.perf_counter()-t; t=time.perf_counter(); q=b.at(b.c+.01,b.R); Y=np.zeros((S.nf,6))
        for _ in range(k): S.pulled(X,x,Y,q,x[-6:])
        e=time.perf_counter()-t
        print("near" if near else "far ",n,"microsec a point: look %.2f (scal %.2f) pulled %.2f"%(a/k/n*1e6,c/k/n*1e6,e/k/n*1e6),flush=True)
