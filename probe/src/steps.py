"""rigid (or soft) body carried in dense fluid, time step cut by k: python steps.py SCENE h k steps [mesh of the reference]"""
import sys,json,time,numpy as np,mscene as ms,mref,mform_r6mt3 as F
name,h,k,n=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); q0=float(sys.argv[5]) if len(sys.argv)>5 else .5
def seq(k,n):
    T=ms.PLAIN; u=np.array([1,.35])/np.hypot(1,.35); d=1/24/k; o=[]
    P=dict(box=ms.bar(2,1.6,1.4,.5,.2),plate=ms.bar(2,1.6,1.4,.05,.2),near=ms.bar(2,.35,1.4,.5,0.))[name]; v=u if name!='near' else np.array([1.,0])
    for i in range(1,n+1): o.append(ms.scene(name,T,[(P+v*d*i,ms.mat(None))],fluid=ms.mat(1.,rho=100.),a=1/d,given=[[*(ms.rot([v],.3)[0]),0.]],noload=True))
    return o
Q=seq(k,n); a=b=c=None; R=[]
for i,sc in enumerate(Q):
    t=time.time(); a=F.solve(sc,h=h,old=a); t=time.time()-t; b=mref.solve(sc,q0,b); c=mref.solve(sc,q0*1.6,c); R.append([a.F[0].tolist(),b.F[0].tolist(),c.F[0].tolist()]); print(i,np.round(a.F[0],3).tolist(),np.round(b.F[0],3).tolist(),np.round(c.F[0],3).tolist(),'%.1fs'%t,flush=True)
R=np.array(R); top=abs(R[3:,1]).max(); top0=np.hypot(*R[-1,1,:2]); e=(R[:,0]-R[:,1])/top; r=(R[:,2]-R[:,1])/top
print(json.dumps(dict(scene=name,h=h,k=k,n=n,force=float(abs(e[3:]).max()*100),against_last=float(abs(R[3:,0]-R[3:,1]).max()/top0*100),jump=float(abs(np.diff(e[3:],axis=0)).max()*100),ref=float(abs(r[3:]).max()*100),ref_jump=float(abs(np.diff(r[3:],axis=0)).max()*100),last=float(abs(e[-1]).max()*top/top0*100))))
json.dump(R.tolist(),open('steps_%s_%g_%d.json'%(name,h,k),'w'))
