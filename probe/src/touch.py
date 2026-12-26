import json
from runs import *
for h in(1.,.5):
    v=[]
    for g in(1e-1,1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8):
        r=pose(g,.4,h=h); R=r.solve(1e4,bg=1); v.append((g,R[3,3],r.kept,r.nf))
    print(h,[(x[0],float(x[1]/v[-1][1]-1),x[2],x[3]) for x in v],flush=True)
