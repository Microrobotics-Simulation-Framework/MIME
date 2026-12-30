import numpy as np, time, sys, warnings
from fade9 import *
import scene9
warnings.simplefilter('ignore')
for a in (0,2000.,20000.):
  for c in (1.,.5):
    for n in (2,4,6,8):
        if n in (4,) and c==.5: continue
        t=time.time(); F=Form(dict(R=.8),(8.,6.),a,c=c,n=n); P=[]; C=[]
        old=None
        for q in np.arange(17)/64*(1 if c==1 else 1):
            r=one(F,(3.65+q*2,3.05,.0),a,cond=(q*64)%4==0); P.append(np.diag(r['R'])); C.append((r['n'],r['points'],r.get('hi',np.nan)/r.get('lo',np.nan)))
        P=np.array(P); d=np.diff(P,axis=0); j=abs(d[1:-1]-(d[:-2]+d[2:])/2).max(0)/P.mean(0)*100
        C=np.array(C); print('a',a,'c',c,'n',n,'mean',np.round(P.mean(0),4),'jump%',j,'spread%',np.round(100*np.ptp(P,axis=0)/P.mean(0),4),'n',C[:,0].min(),C[:,0].max(),'cond %.1e %.1e'%(np.nanmin(C[:,2]),np.nanmax(C[:,2])),round(time.time()-t,1),flush=True)
