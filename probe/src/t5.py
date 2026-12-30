import numpy as np, sys, fade9
from fade9 import *
import scene9
m=scene9.march('glide-disc','FLAGSHIP')
def withK(M,K,S,x,on,dt): return x+solve((M+dt*K+dt/2*S).tocsc(),-dt*(S@x),on,sym=False)
for c in (1.,.5):
    fade9.MODE=withK; F=Form(dict(R=.8),(8.,6.),2000.,c=c); keep=[]
    def spy(M,K,S,x,on,dt): keep[:]=[M,K,S,x,on]; return withK(M,K,S,x,on,dt)
    fade9.MODE=spy; L=march(F,m,.05,100.,.45); M,K,S,x,on=keep; q=np.array(m['pose'](.4)); T=F.tables(q); 
    y=solve(M.tocsc(),-.05*(S@x),on); xs=cayley(M,K,S,x,on,.05)
    d=1/np.sqrt(M.diagonal()[on]); D=sp.diags(d); Ms=(D@M[on][:,on]@D).tocsc(); Ss=(D@S[on][:,on]@D).tocsc(); 
    lu=sla.splu(Ms); n=len(d); H=sla.LinearOperator((n,n),matvec=lambda v:lu.solve(Ss@v)); e,V=sla.eigs(H,4,which='LM',tol=1e-3); print('c',c,'rates x dt',abs(e)*.05)
    for i in (0,2):
        z=np.zeros(F.N); z[on]=d*V[:,i].real; g=np.hypot(T[0]@z,T[1]@z)*np.sqrt(F.W); j=np.argsort(-g)[:3]; print('   mode',i,'at r',[(round(float(np.hypot(*(F.X[k]-q[:2]))),3), np.round(F.X[k]-q[:2],2).tolist(), int(k<len(F.Xb)), '%.1e'%F.W[k]) for k in j])
    for n_,v in (('explicit',y),('cayley',xs-x),('withK',withK(M,K,S,x,on,.05)-x)):
        g=np.hypot(T[0]@v,T[1]@v); e=g*np.sqrt(F.W); j=np.argsort(-g*(F.W>0))[:2]; J=np.argsort(-e)[:2]; print('  ',n_,'norm',np.linalg.norm(e),'max speed',[(round(float(g[k]),3),round(float(np.hypot(*(F.X[k]-q[:2]))),3),int(k<len(F.Xb)),'%.1e'%F.W[k]) for k in j],'max energy',[(round(float(g[k]),3),round(float(np.hypot(*(F.X[k]-q[:2]))),3),int(k<len(F.Xb)),'%.1e'%F.W[k]) for k in J])
