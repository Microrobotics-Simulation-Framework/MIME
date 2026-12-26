import json
from runs import *
def qr(r,a=0.,drop=1e-12):   # singular values of the scaled point rows themselves
    A=r.rows(np.concatenate([r.own,r.B],2),a); b=r.rows(r.lift,a); n=np.sqrt((A**2).sum(0)); ok=n>1e-140; A=A[:,ok]/n[ok]
    U,S,_=np.linalg.svd(A,full_matrices=False); m=S>drop*S[0]; q=b-U[:,m]@(U[:,m].T@b); q-=U[:,m]@(U[:,m].T@q); return 2*q.T@q,S[-1]/S[0],int(m.sum()),len(S)
for g in(1e-2,1e-3,1e-4,1e-5):
    r=pose(g,.4); R=r.solve(); A=r.rows(np.concatenate([r.own,r.B],2),0.); n=np.sqrt((A**2).sum(0)); ok=n>1e-140; no=int(ok[:r.own.shape[2]].sum()); A=A[:,ok]/n[ok]; G=A.T@A
    e=lambda M:float(np.linalg.eigvalsh(M)[0]); N=np.linalg.svd(A,full_matrices=False)[2][-1]
    bd=np.array([-1 if l=='c' else l[0] for l in r.lab]); I=lambda m:G[np.ix_(m,m)]; k=np.arange(len(G))
    o1=np.where(bd==0)[0]; o2=np.where(bd==1)[0]; b=k[no:]
    d=np.hypot(*(r.P-(r.c1+np.array([np.cos(.4),np.sin(.4)]))[:,None])); v=A@N; near=np.tile(d<.5,2)
    Q=qr(r); lo=qr(pose(g*(1-1e-7),.4)); 
    print(json.dumps(dict(gap=g,own1=e(I(o1)),own2=e(I(o2)),owns=e(I(k[:no])),latt=e(I(b)),all=e(G),share=[float((N[s]**2).sum()) for s in(o1,o2,b)],near=float((v[near]**2).sum()/(v**2).sum()),svd=[Q[1],Q[2],Q[3]],gram_vs_svd=float(np.abs(err(R,Q[0])).max()),neighbour=float(np.abs(err(lo[0],Q[0])).max()),kept2=lo[2])),flush=True)
