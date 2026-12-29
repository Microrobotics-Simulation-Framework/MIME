from con import *
import mine
t='ring:0.0154:2.5e+04'; r=build(t,1.,{}); A,B=r.films[0](1.4); print(len(A),A[[0,1,-2,-1]],B[[0,1,-2,-1]]); P=r.W[0]
for i,(a,b) in enumerate(zip(P,np.roll(P,-1,0))):
    L=np.hypot(*(b-a)); e=(b-a)/L
    for nm,F in (('A',A),('B',B)):
        X=F-a; d=abs(X[:,0]*e[1]-X[:,1]*e[0]); s=X@e; k=(s>-1e-9)&(s<L+1e-9)&(d<1e-6)
        if k.any(): print(nm,i,'L %.4f'%L,a,b,k.sum(),'max off %.1e'%d[k].max())
