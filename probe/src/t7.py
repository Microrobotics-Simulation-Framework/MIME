import numpy as np
from fade9 import *
import scene9
T=[scene9.truth('sweep-box-x','FLAGSHIP',n) for n in ('x','y','turn')]; tr=np.array([T[0][1][0][0],T[1][1][0][1],T[2][1][0][0]])
for o in (dict(b0=.5),dict(b0=.5,c=.5),dict(b0=.5,n=8),dict(n=12),dict(first=.01,n=12),dict(first=.01,n=12,b0=.5),dict(c=.5,first=.01,n=12,b0=.5)):
    F=Form(dict(box=(2.,1.6)),(8.,6.),2000.,**o); r=one(F,(3.65,3.05,0),2000.,cond=True); print(o,r['n'],np.round(100*(np.diag(r['R'])/tr-1),3),'%.1e'%(r['hi']/r['lo']),flush=True)
