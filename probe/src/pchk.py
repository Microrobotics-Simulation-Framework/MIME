import numpy as np, kern as kn, form as fo
P4=np.array([[0.,0],[2,0],[2,2],[0,2]]); AB=np.stack([P4,np.roll(P4,-1,0)],1); rng=np.random.default_rng(0); h=1e-5
for m in (1,2,3,4,10,12,13,14):
    S=fo.pack(AB,0,1,4.); S[1:,3,1]=[100+m,.06,.12] if m%10==3 else [100+m,.2,.5]; v=np.array([.7,-.3]); SV=np.zeros_like(S); SV[:,:2]=v; w=0
    def ev(x,y,dt=0,n9=9):
        S1=S.copy(); S1[:,:2]+=v*dt; o,P,t=np.zeros(9),np.zeros(9),np.zeros((2,9)); kn.way(x,y,S1,SV,o,P,t,n9); return P
    for _ in range(300):
        x,y=rng.uniform(-.4,2.4,2)
        if 0<x<2 and 0<y<2 or min(abs(z-a) for z in(x,y) for a in(0,2))<1e-3: continue
        p=ev(x,y); gx=(ev(x+h,y)-ev(x-h,y))/2/h; gy=(ev(x,y+h)-ev(x,y-h))/2/h; gt=(ev(x,y,h)-ev(x,y,-h))/2/h; f=np.r_[gx[0],gy[0],gx[1],gx[2],gy[2],gt[0],gt[1],gt[2]]; w=max(w,abs(p[1:]-f).max()/(1+abs(p).max()))
    print(m,w)
