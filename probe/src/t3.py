import numpy as np, sys, time
from fade9 import *
import fade9, scene9
m=scene9.march('glide-disc','FLAGSHIP')
# diagnosis: coefficients, losses, by step
def diag(F,T,dt,rho=100.,wind=1.):
    q=np.asarray(m['pose'](0.),float); x=np.zeros(F.N)
    for i in range(1,int(round(T/dt))+1):
        q1=np.asarray(m['pose'](i*dt),float); w=(q1-q)/dt; Tb,Tt=F.tables(q,w); M,K=F.mats(Tb); M0=rho*M; S=rho*F.skew(Tb,Tt,x*wind); on0=np.flatnonzero(alive(M,K)); xs=np.zeros(F.N)
        if x.any(): xs=solve((M0+dt/2*S).tocsc(),M0@x-dt/2*(S@x),on0,sym=False)
        uy=(Tb[1]@(xs-x),Tb[0]@(xs-x)); s1=np.hypot(*uy); k=s1.argmax(); X=F.X[k]-q[:2]
        Tb,_=F.tables(q1); M,K=F.mats(Tb); M1=rho*M; A=((M0+M1)/(2*dt)+K).tocsc(); on=np.flatnonzero(alive(M,K)); on=on[on>2]; x1=np.zeros(F.N); x1[:3]=m['rate'](i*dt); b=M0@xs/dt; x1+=solve(A,b-A@x1,on); f=A[:3]@x1-b[:3]
        u=np.hypot(Tb[1]@x1,Tb[0]@x1); j=u.argmax(); Y=F.X[j]-q1[:2]
        if i*dt>.14: print('%.3f F %.2f %.2f |room| %.2g |own| %.2g  transport moves speed by %.2f at r %.2f x %.2f y %.2f; q %s; max speed %.2f at r %.2f x %.2f y %.2f'%(i*dt,f[0],f[1],abs(x1[4+F.nb:]).max(),abs(x1[4:4+F.nb]).max(),s1[k],np.hypot(*X),*X,np.round(xs[:3],2),u[j],np.hypot(*Y),*Y),flush=True)
        q=q1; x=x1
if __name__=='__main__':
    for kv in sys.argv[1:]:
        o=dict(v.split('=') for v in kv.split(',')); dt=float(o.pop('dt',.05)); T=float(o.pop('T',.5)); wind=float(o.pop('wind',1)); print(kv,flush=True)
        diag(Form(dict(R=.8),(8.,6.),2000.,**{k:float(v) for k,v in o.items()}),T,dt,wind=wind)
