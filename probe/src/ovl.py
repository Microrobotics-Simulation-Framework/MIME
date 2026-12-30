"""the room's factor inside joined bodies before it is set to nought: how far it is from nought"""
import sys, numpy as np, form1b3 as F; from scene3 import Scene3
for n in sys.argv[1:]:
    S=Scene3('scenes3/%s.json'%n); f=F.Form(S,1.,most_n=100); r=np.random.default_rng(0)
    for k,b in enumerate(f.b):
        q=r.uniform(-1,1,(400,3))*b.half; x=b.fwd(q); lab=np.full(400,b.i); f0=f.over; H=np.zeros((10,400)); keep=dict(f.over); R,O,_=f.factors(x,lab); T=1-sum(o[0] for o in O if o)[0]; print(n,'body',k,'under',f.over.get(k,[]),'1 - sum of fades inside: largest %.1e; the room factor used: %.1e'%(abs(T).max(),abs(R[0]).max()))
