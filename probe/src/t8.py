import numpy as np, sys, time
from fade9b import *
import scene9
P=0
for kv in sys.argv[1:]:
    o=dict(v.split('=') for v in kv.split(',')); dt=float(o.pop('dt',.05)); T=float(o.pop('T',1)); test=o.pop('test','glide-box'); t=time.time(); m=scene9.march(test,'FLAGSHIP')
    F=Form(dict(box=(2.,1.6)) if 'box' in test else dict(R=.8),(8.,6.),2000.,**{k:float(v) for k,v in o.items()}); L=march(F,m,dt,100.,T); s=int(round(.05/dt)); L=L[s-1::s]; g=(6,2) if 'spin' in test else (4,0)
    tr,f=scene9.truth(test,'FLAGSHIP'); f=f[:,0]; t1,f1=scene9.truth(test,'FLAGSHIP',dt=dt,order=1); R=np.interp(L[:,0],tr,f); R1=np.interp(L[:,0],t1,f1[:,0]); k=slice(7,None,2)
    print(kv,L[0,13],round(time.time()-t,1),'s\n  F  ',np.round(L[k,g[0]],2),'\n  true',np.round(R[k],2),'\n  perfect first order',np.round(R1[k],2),'\n  Fy',np.round(L[k,5],2),'worst %.2f / %.2f'%tuple(100*abs(L[9:,g[0]]/z[9:]-1).max() for z in (R,R1)),'handed rise %.1e'%(L[:,10]/L[:,12]-1)[1:].max(),flush=True)
