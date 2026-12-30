import numpy as np, sys, time
from fade9b import *
import scene9
m=scene9.march('glide-disc','FLAGSHIP')
for kv in sys.argv[1:]:
    o=dict(v.split('=') for v in kv.split(',')); dt=float(o.pop('dt',.05)); T=float(o.pop('T',.6)); t=time.time()
    F=Form(dict(R=.8),(8.,6.),2000.,**{k:float(v) for k,v in o.items()}); L=march(F,m,dt,100.,T); k=slice(None,None,max(1,int(round(.05/dt))))
    s=int(round(.05/dt)); L=L[s-1::s]; print(kv,round(time.time()-t,1),'s\n  Fx',np.round(L[4:,4],2),'\n  Fy',np.round(L[4:,5],2),flush=True)
