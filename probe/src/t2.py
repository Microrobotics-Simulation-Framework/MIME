import run,time,sys,numpy as np
nm=sys.argv[1]; g=None if sys.argv[2]=="-" else float(sys.argv[2]); S=float(sys.argv[3])
cv=run.geomcase(nm,g); two=len(cv)==2
for p in (6,8) if two else (6,10):
    t=time.time(); P,m=run.truth(cv,g,[0,S,S],[1,1.,1.],[None,1.,None] if two else None,None if two else run.fB,p); print(nm,g,S,p,len(m.el),repr(P),[h/P-1 for h in m.hist[-3:-1]],m.flux,"%.0fs"%(time.time()-t),flush=True)
    if two: print("   flow resistance", 1/P- S*(1/cv[0].area+1/cv[1].area),flush=True)
