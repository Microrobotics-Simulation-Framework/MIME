from att import *
import time
for t in sys.argv[2:]:
    r=build(t,{}); L=lds(r); M=msh(r,t,{},2.,2)
    for k in [int(z) for z in sys.argv[1]]:
        t0=time.time(); R=Ref(M,[z.mu for z in r.b],L,k); print(t,k,R.nt,'it',R.it,'last %.0e bad %.0e'%(R.last,R.bad),'P0 %.6e press %.6e'%(R.P[0,0],(r.T.T@R.P@r.T)[r.ns,r.ns]),'%.0fs'%(time.time()-t0),flush=True)
