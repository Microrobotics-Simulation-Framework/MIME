import numpy as np, time, sys
from fade9 import *
for c in (1.,.5):
  for body in (dict(R=.8), dict(box=(2.,1.6))):
    for a in (0,2000.):
        t=time.time(); F=Form(body,(8.,6.),a,c=c); r=one(F,(4.15,3.05,.0),a,cond=True); print(c,body,a,'own',F.nb,F.own.u.m,F.own.v.m,'room',F.nr,'pts',r['points'],np.round(np.diag(r['R']),4),'cond %.2g lo %.2g'%(r['hi']/r['lo'],r['lo']),round(time.time()-t,1),'s',flush=True)
