"""joined bodies: every family's factor (value and slope) is the same on both sides of the soft body's faces, and at the joint only the stiffer one's is left"""
import sys; sys.path.insert(0,'r8ref'); import form3j as f3, numpy as np; from scene3 import Scene3
for n in sys.argv[1:]:
    S=Scene3('r8ref/scenes3/%s.json'%n); F=f3.Form(S,1.); T=F.b[1]; hd=F.b[0]; r=np.random.default_rng(1)
    for e in (1e-3,1e-4):
        w=[0,0]
        for a in range(3):
            for sg in (-1,1):
                q=r.uniform(-1,1,(200,3))*T.half; q[:,a]=sg*T.half[a]; m=np.zeros(3); m[a]=sg; i,o=T.fwd(q-e*m),T.fwd(q+e*m); jt=S.where(o)==0
                A=F.factors(i,np.full(200,1)); B=F.factors(o,np.full(200,-1)); fa=[A[0]]+[v for H,P in A[1] for v in [H]+P]; fb=[B[0]]+[v for H,P in B[1] for v in [H]+P]
                k=~jt; 
                if k.any(): w[0]=max(w[0],max(np.abs(u[:4,k]-v[:4,k]).max() for u,v in zip(fa,fb)))
                if jt.any():
                    want=[0*A[0]]+[np.r_[[np.full(200,float(h==0 and p==0))],np.zeros((9,200))] for h in range(2) for p in range(1+len(hd.lays))]; w[1]=max(w[1],max(np.abs(u[:4,jt]-v[:4,jt]).max() for u,v in zip(fa,want)))
        print(n,'step',e,'largest jump over free faces %.1e, at the joint %.1e'%tuple(w),flush=True)
