import json,numpy as np,sys
from bi import *
S=json.load(open('scenes.json'));K=json.load(open('poses.json'))
for nm in list(S)[:48]:
    if nm[1:]!='e0' and int(nm[1:])%2: continue
    o=[]
    for cg in (2,3,4,6,8):
        W=[ball(i,b['c'],b['axes'],np.array(b['R']),1) if b['kind']=='ellipsoid' else box(i,b['c'],b['half'],np.array(b['R']),2) for i,b in enumerate(S[nm]['bodies'])]+[ball(-1,S[nm]['cavity']['c'],4.,np.eye(3),n=1)]
        try: o.append(sum(len(w.kd) for w in near(W,cg)))
        except ValueError: o.append(-1)
    print(nm,K[nm]['kind'],K[nm]['gap'],o)
