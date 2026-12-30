import sys, numpy as np, form3j as f3; from scene3 import Scene3
for n in sys.argv[1:]:
    S=Scene3('scenes3/%s.json'%n); F=f3.Form(S,1.)
    for i,b in enumerate(F.b):
        for j in b.tie:
            c=F.b[j]
            if len(c.tie)<2: continue
            q=np.array([[sx,sy,sz] for sx in(-1,1) for sy in(-1,1) for sz in(-1,1)])*b.half; z=c.inv(b.fwd(q)); print(n,S.bodies[i].name,'corners in the post, |place|-half (joint side):'); 
            for a,v in zip(q,z):
                e=np.abs(v)-c.half
                if abs(e[0])<1e-6: print('   own',a,' off x %.1e y %.1e z %.1e'%tuple(e))
        X,N,A,B,Q=F.rays(b); first,end,cr=F.way(b,X,N); k=np.flatnonzero((first<1e-6)); print(S.bodies[i].name,'rays',len(X),'first<1e-6:',len(k),'with weight',(A[k]+B[k]+Q[k]>0).sum())
        for t in np.unique(np.round(np.log10(first[k]))): print('    first ~1e%d: %d'%(t,(np.round(np.log10(first[k]))==t).sum()),end='')
        print()
        for g in k[:: max(1,len(k)//6)][:6]:
            o=[ (np.round(v[g,0],15),v[g,1]) for v in cr]; print('    X %s N %s first %.2e crossings %s A %.1e B %.1e Q %.1e'%(X[g].round(4),N[g].round(8),first[g],o,A[g],B[g],Q[g]))
