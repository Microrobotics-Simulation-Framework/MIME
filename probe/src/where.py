"""where is the energy that the form misses? strain of (form - truth) on a fine grid. python where.py SCENE load h"""
import sys,numpy as np,mscene as ms,mref,mform_r6mt3 as F
sc=ms.openset()[sys.argv[1]]; j=int(sys.argv[2]); h=float(sys.argv[3]); o=F.solve(sc,h=h); r=mref.Ref(sc,.4)
th,sh=sc['frame']; lo,hi=(eval(sys.argv[4]) if len(sys.argv)>4 else ((0,0),(6,4.5))); d=float(sys.argv[5]) if len(sys.argv)>5 else .05; gx=np.arange(lo[0]+d/2.1,hi[0],d); gy=np.arange(lo[1]+d/2.3,hi[1],d); g=np.stack(np.meshgrid(gx,gy,indexing='ij'),2).reshape(-1,2); X=ms.rot(g,th)+np.array(sh); e=1e-4
def strain(f): v=np.concatenate([X+[e,0],X-[e,0],X+[0,e],X-[0,e]]); u=f(v).reshape(4,len(X),2); ux=(u[0]-u[1])/(2*e); uy=(u[2]-u[3])/(2*e); return np.stack([ux[:,0],uy[:,1],(ux[:,1]+uy[:,0])/2**.5])
import inspect
ref=[n for n in dir(r) if 'flow' in n or 'at'==n or 'sample' in n]
fr=(lambda Y: r.flow(Y)[j])
A=strain(lambda Y:o.flow(Y)[j]); B=strain(fr); mu=np.ones(len(X))
for b in sc['bodies']: mu[ms.inpoly(X,np.array(b['poly']))]=0 if b['mat']['mu'] is None else b['mat']['mu']
E=(mu*((A-B)**2).sum(0)).reshape(len(gx),len(gy))*d*d; T=(mu*(B**2).sum(0)).sum()*d*d; print('missing share %',100*E.sum()/T); 
k=int(round(max(d*4,(hi[0]-lo[0])/16)/d)); n0,n1=len(gx)//k,len(gy)//k; Z=100*E[:n0*k,:n1*k].reshape(n0,k,n1,k).sum((1,3))/T; np.set_printoptions(precision=2,suppress=True,linewidth=220); print('columns x from',lo[0],'step',k*d,'; top row = highest y'); print(Z.T[::-1])
