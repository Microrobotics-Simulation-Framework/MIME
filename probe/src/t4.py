import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, scipy.sparse as sp, quick, rule, gather, cloud
from lean import Box, Room, lengths, least, rot
room=Room([0,0,0],[4,3,3]); M=cloud.fit(gather.fit(rule.March)); V=np.array([1.,0,0,0,0,.5])
for name,R in (("z30",rot((0,0,1),np.radians(30))),):
    b=Box((2.03,1.52,1.47),(.25,.2,.15),R)
    m=M(room,b,1.,mu=1.,rho=10.,fields="ap",ntet=2,n=3,reach=1.,gs=2,tensor=2,inward=True,rise=4,ends=True,layers=lengths(1.,10/.01875,1.,least=.125),workers=1,order=2)
    for keep in (True,):
        m.keep=keep; m.kept={}
        try:
            m.rest(b,V); print(name,keep,"rest ok"); m.go(.05,None,np.zeros(6)); print(name,keep,"step ok",m.info["again"],flush=True)
        except Exception as e: print(name,keep,type(e).__name__,str(e)[:60],flush=True)
