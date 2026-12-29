"""tiny room, tilted: matrices of the two layouts, same digits not asked; K of a smooth flow compared"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import time, numpy as np, quick, rule, gather, cloud
from lean import Box, Room, lengths, least, rot
room=Room([0,0,0],[4,3,3]); b=Box((2.03,1.52,1.47),(.25,.2,.15),rot((1,2,3),np.radians(20))); M=cloud.fit(gather.fit(rule.March)); g=.1
for n in (2,3):
    m=M(room,b,1.,mu=1.,rho=0.,fields="ap",ntet=2,n=n,reach=1.,gs=2,tensor=2,inward=True,rise=4,ends=True,layers=lengths(1.,1/g,1.,least=.125),workers=1)
    t=time.time(); q=m.step(b,None,V=np.array([1.,0,0,0,0,0])); print(n,m.info["points"],m.info["unknowns"],np.round(np.diag(q["S"]),4),"%.0f s"%(time.time()-t),{k:round(v,1) for k,v in quick.CLK.items() if v>.3},flush=True)

    a=m.step(b,None,V=np.array([1.,0,0,0,0,0])); print("again, kept",m.info["again"],np.abs(np.array(a["S"])-q["S"]).max(),{k:round(v,1) for k,v in quick.CLK.items() if v>.3}); b2=b.at(b.c+[.31,.02,0],b.R); a=m.step(b2,None,V=np.array([1.,0,0,0,0,0])); m.kept={}; m.keep=False; d=m.step(b2,None,V=np.array([1.,0,0,0,0,0])); print("moved, kept against anew",np.abs(np.array(a["S"])-d["S"]).max(),flush=True)
