import sys; sys.path.insert(0,'r8tst'); import form3 as f3, numpy as np, resource, time; from scene3 import Scene3
for n in sys.argv[1:]:
    t=time.time(); F=f3.Form(Scene3('r8tst/scenes3/%s.json'%n),1.,gap=0); print(n,[(b.np,b.nf,len(b.lat)) for b in F.b],flush=True)
    for b in F.b: X,N,A,B,Q=F.rays(b); print('  rays',b.i,len(X),flush=True)
    X,W,L,O,_=F.points(); print('  points',len(X),{int(o):int((O==o).sum()) for o in np.unique(O)},round(time.time()-t,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,flush=True)
