"""one share of a step with a random old flow in a tiny room: frozen against lots, digits"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import time, sys, numpy as np, quick, rule, gather
from lean import Box, Room, lengths, least, rot
import travel
tilt=float(sys.argv[1]); R=rot((1,2,3),np.radians(tilt)); room=Room([0,0,0],[5,3,3]); b=Box((2.03,1.52,1.47),(.2,.2,.15),R); g=.375*.05
out=[]
for f in (0,1):
    M=gather.fit(rule.March) if f else rule.March
    m=M(room,b,1.,mu=1.,rho=10.,fields="ap",ntet=2,n=2,reach=1.,gs=2,tensor=2,inward=True,rise=4,ends=True,layers=lengths(1.,10/g,1.,least=least(b,1.)),workers=1)
    x=np.random.default_rng(1).normal(size=m.space.n)*.1; m.x=x; y0=np.zeros((m.space.nf,6)); q=b.at(b.c+.01,b.R); way=m.blend([(1.,m.space,x,y0)],travel.Told(b,q,g))
    mat=m.fluid(m.space,x); bk=lambda X:travel.back(X,way,g,1,4)
    def src(X):
        Y=bk(X); v=mat.holds["speed"](Y); return v,np.stack([(~mat.where(Y)).astype(float),(v*v).sum(1)],1)
    m.source=src; new=quick.lean.Space(room,q,**m.arg)
    for k in (0,1):
        for c in quick.CLK: quick.CLK[c]=0
        t=time.time(); K,A,r,_,nb,sq=m.assemble(new,m.space,x); print(f,k,"%.1f s"%(time.time()-t),m.info["points"],{a:round(v,1) for a,v in quick.CLK.items() if v>.05},flush=True)
    out.append((r,nb,sq,np.array(m.tally),K.data,K.indices))
for a,c in zip(*out): print("%.1e of %.1e"%(np.abs(np.asarray(a)-c).max(),np.abs(a).max()))
