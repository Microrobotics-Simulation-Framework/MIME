import run, sys, numpy as np, time, cloud, quick
from lean import *
for name in sys.argv[2:]:
    s=run.scene(name); s["soft"]=True; r=s["room"]; room=Room(r["lo"],r["hi"]); b=run.solid(s,.2); g=.375*s["dt"]; L=lengths(1.,s["rho"]/g,1.,least=least(b,1.))
    S=quick.Space(room,b,1.,reach=1.5,gs=2,fields="ap",layers=L); C=cloud.Cloud(room,1.,sorted([2*l for l in L]+[1.5]),L,int(sys.argv[1]))
    t=time.time(); A=C.ride(b); B=C.rest(b,S); v=A[1].sum()+B[1].sum()+sum(np.prod(np.subtract(*S.box(c)[::-1])) for c in B[2]); print(name,"riding",len(A[0]),"room",len(B[0]),"far cells",len(B[2]),"volume off",v+b.vol-np.prod(room.hi-room.lo),"%.1f s"%(time.time()-t),flush=True)
