"""fold.py STEP LEVEL T: soft glide G1000 FLAGSHIP: where (rest places, block's own frame) the area factor is worst, step by step. Diagnosis only"""
import sys; sys.path.insert(0,'.'); import numpy as np, step as st, form as fo, scene as sc
dt,lev,T=map(float,sys.argv[1:4]); s=sc.Scene('soft_scenes.json','glide_soft_G1000_FLAGSHIP','FLAGSHIP'); F=fo.Form(s.room,s.bodies,s.rho,s.mu,.025,lev,s.mass); m=st.March(F,s); M=m.m[1]
print('box',s.bodies[0],'amounts',F.n)
while m.t<T-1e-9:
    try: h=m.advance(dt); X=M.X if 0 else m.X[1]
    except fo.Stop as e: print('STOP',e); break
    D=np.stack([np.linalg.det(np.einsum('tkx,tky->txy',X[M.T],d)) for d in M.Dn],1); k=np.argsort(D.ravel())[:3]; R=M.rest[M.T]; far=np.median(D); bad=(abs(D-1)>.05); a=np.repeat(M.area[:,None]/3,3,1)
    print('t %.3f det %.4f %.4f at'%(m.t,D.min(),D.max()),[np.round(R[i//3].mean(0),4).tolist() for i in k],'area share off by 5%%: %.5f'%(a[bad].sum()/a.sum()),'stored %.3f'%h['stored'],'trials',h['trials'],'%.0f s'%h['wall'],flush=True)
