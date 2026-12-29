import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, scipy.sparse as sp, quick, rule, gather, cloud, travel
from lean import Box, Room, lengths, least, rot
room=Room([0,0,0],[4,3,3]); b=Box((2.03,1.52,1.47),(.25,.2,.15),rot((1,2,3),np.radians(20))); M=cloud.fit(gather.fit(rule.March)); V=np.array([1.,0,0,0,0,.5])
m=M(room,b,1.,mu=1.,rho=10.,fields="ap",ntet=2,n=3,reach=1.,gs=2,tensor=2,inward=True,rise=4,ends=True,layers=lengths(1.,10/.01875,1.,least=.125),workers=1,order=2)
m.rest(b,V); b2=b.at(b.c+[.02,0,0],b.R); x=m.x; S0=m.space
def mk(keep,old):
    m.keep=keep
    if old: m.source=lambda X:(np.zeros(X.shape),np.zeros((len(X),2)))
    K,A=m.assemble(quick.Space(room,b2,**m.arg),S0 if old else None,x if old else None)[:2]; return K,A,m.info["again"]
P=mk(True,False); Q=mk(False,False); R=mk(True,True)
for n,(a,c) in dict(kept=(P,Q),old=(R,Q)).items(): print(n,a[2],[float(abs(a[i]-c[i]).max()) for i in (0,1)])
for i in (0,1): d=Q[i].diagonal(); print("diag",d.min(),d[d>0].min(),d.max())
for n,A in (("K",Q[0]),("M",Q[1]),("Kkept",P[0]),("Mkept",P[1])):
    A=A[:S0.nf][:,:S0.nf]; F=(A+sp.triu(A,1).T); d=F.diagonal(); u=d>1e-14*d.max(); F=F[u][:,u]; s=1/np.sqrt(d[u]); F=(sp.diags(s)@F@sp.diags(s)).toarray(); e=np.linalg.eigvalsh(F); print(n,"least eigenvalues",e[:3])
