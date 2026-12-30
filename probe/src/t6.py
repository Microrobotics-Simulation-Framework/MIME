import numpy as np, sys, time
from fade9 import *
import scene9
for pt in ('REST','FLAGSHIP'):
    T=[scene9.truth('sweep-box-x',pt,n) for n in ('x','y','turn')]; tr=np.array([T[0][1][0][0],T[1][1][0][1],T[2][1][0][0]]); print(pt,tr)
    for o in (dict(),dict(first=.01),dict(first=.005),dict(grade=.2),dict(c=.5),dict(c=.5,first=.01),dict(c=.5,first=.005)):
        t=time.time(); a=scene9.POINT[pt]/.05; F=Form(dict(box=(2.,1.6)),(8.,6.),a,**o); z=scene9.one('sweep-box-x',0.,pt).bodies[0].pose; r=one(F,(*z.c,z.th),a,cond=True); print('  ',o,'unknowns',r['n'],'err %',np.round(100*(np.diag(r['R'])/tr-1),3),'cond %.1e'%(r['hi']/r['lo']),round(time.time()-t,1),flush=True)
