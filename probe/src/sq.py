import sys,numpy as np,mscene as ms,mref,mform_r6mt3 as F
sc=ms.openset()[sys.argv[1]]; h=float(sys.argv[2]); o=F.solve(sc,h=h); r=mref.sample(sc,mref.Ref(sc,.4)); p=np.array(sc['bodies'][0]['poly']); X,_=ms.within(p); c=ms.cen(p); t=(X-c)@(p[1]-p[0])/np.hypot(*(p[1]-p[0])); n=(X-c)@(p[2]-p[1])/np.hypot(*(p[2]-p[1])); x=ms.divergence(o.flow,p); y=r['div'][0]; u=np.unique(t.round(6)); np.set_printoptions(precision=3,suppress=True,linewidth=220)
print(len(u)); 
for j in range(len(x)-1):
    print('load',j); 
    for a in u[::max(1,len(u)//14)]: m=abs(t-a)<1e-5; print('%.3f'%a,x[j][m].mean(),y[j][m].mean(),'rms err',np.sqrt(((x[j]-y[j])[m]**2).mean()))
