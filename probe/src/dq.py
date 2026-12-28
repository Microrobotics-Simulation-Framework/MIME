import numpy as np,mscene as ms,mref,copy,mform_r6mt3 as F
sc=copy.deepcopy(ms.openset()['Q1_slot_p05']); sc['fluid']['n']=1.
o=F.solve(sc); r=mref.Ref(sc,.5); th,sh=sc['frame']; print(o.P,r.Pm)
def en(f,lo,hi,n=(160,160)):
    g=np.stack(np.meshgrid(*[lo[i]+(hi[i]-lo[i])*(np.arange(n[i])+.5)/n[i] for i in (0,1)],indexing='ij'),2).reshape(-1,2); X=ms.rot(g,th)+np.array(sh); e=1e-5; u=f(np.concatenate([X+[e,0],X-[e,0],X+[0,e],X-[0,e]])).reshape(4,-1,2); ux=(u[0]-u[1])/2/e; uy=(u[2]-u[3])/2/e; return 2*(ux[:,0]**2+uy[:,1]**2+.5*(ux[:,1]+uy[:,0])**2).mean()*(hi[0]-lo[0])*(hi[1]-lo[1])
X,W,R=o.form.points(); Y=ms.rot(X-np.array(sh),-th); E=np.zeros(len(X))
for p,ix,v,g in o.form.cells(X,0): z=o.form.Z[ix,0]; a=g@z; E[p]=2*(a[0]**2+a[3]**2+.5*(a[1]+a[2])**2)*W[p]
print('whole',E.sum())
y0=.45*4.5
for lo,hi in (((2.75,y0-.025),(2.85,y0+.025)),((2.85,y0-.025),(3.,y0+.025)),((3.,y0-.025),(3.25,y0+.025)),((2.,1.),(2.7,3.)),((3.3,1.),(4,3.))):
    m=(Y>=lo).all(1)&(Y<=hi).all(1); print(lo,'points',E[m].sum(),'grid',en(lambda q:o.flow(q)[0],lo,hi),'ref',en(lambda q:r.flow(q)[0],lo,hi),m.sum(),W[m].sum())
k=np.floor(Y/.25).astype(int); from collections import defaultdict; d=defaultdict(float)
for a,e in zip(map(tuple,k),E): d[a]+=e
for a,e in sorted(d.items(),key=lambda x:-x[1])[:8]: print(np.array(a)*.25,e)
i=np.argsort(-E)[:6]; print(Y[i],E[i],W[i])
print('flux through open sides', [ (o.flow(np.linspace(.0005,.9995,1000)[:,None]*(b-a)+a)[0]@np.array([b[1]-a[1],a[0]-b[0]])).mean() for a,b in ((np.array(sc['room'][11]),np.array(sc['room'][0])),(np.array(sc['room'][5]),np.array(sc['room'][6])))], 'c',o.form.Z[0,0])
